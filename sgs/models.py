"""
PyTorch Neural Adapter Modules & Joint Training Losses for SGS-GFST:
  1. EpistemicTriggerProbe (Phi_trig): 3-layer hidden state + Top-32 logit summary gated probe.
  2. MultiGranularityEagleDraftHead (Q_draft): 1-layer EAGLE-3.1 style multi-granularity drafter.
  3. EntailmentAndSupportHeads (M_ent & S_supp): Asymmetric bilinear entailment & support heads.
  4. compute_sgs_draft_joint_loss: U-step Training-Time Test (TTT) + Rank-Gated KL/CE Distillation
     + Smooth-L1 latent alignment + Anti-collapse granularity ordering margin.
  5. compute_diagnostic_heads_loss: Focal trigger BCE + directional entailment BCE + monotone support loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormFP32(nn.Module):
    """Numerically stable RMSNorm operating in FP32 to prevent multi-step recurrent drift."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm_x * self.weight.float()).to(x.dtype)


def extract_top32_logit_stats(logits: torch.Tensor) -> torch.Tensor:
    """
    Extract 4-dim epistemic distribution summary from vocabulary logits [..., V] in O(V):
    [log p_(1), margin(log p_(1) - log p_(2)), Top-32 Shannon entropy, Top-32 tail residual mass].
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    top_lp, _ = torch.topk(log_probs, k=min(32, logits.size(-1)), dim=-1)
    top_p = top_lp.exp().clamp_min(1e-12)

    lp1 = top_lp[..., 0:1]
    margin = top_lp[..., 0:1] - top_lp[..., 1:2]
    ent_32 = -(top_p * top_lp).sum(dim=-1, keepdim=True)
    tail_mass = (1.0 - top_p.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    return torch.cat([lp1, margin, ent_32, tail_mass], dim=-1).to(logits.dtype)


class EpistemicTriggerProbe(nn.Module):
    """Phi_trig: Dual-stream bottleneck gated probe over 3 auxiliary layers + Top-32 logit stats."""

    def __init__(self, hidden_dim: int, bottleneck_dim: int = 128, tau_trig: float = 0.45):
        super().__init__()
        self.tau_trig = tau_trig
        self.aux_norms = nn.ModuleList([RMSNormFP32(hidden_dim) for _ in range(3)])
        self.h_proj = nn.Linear(3 * hidden_dim, bottleneck_dim, bias=False)
        self.s_proj = nn.Linear(4, bottleneck_dim)
        self.slot_gate = nn.Linear(3 * hidden_dim, bottleneck_dim)
        self.out_head = nn.Linear(bottleneck_dim, 1)

    def forward_logits(self, aux_h_list: list[torch.Tensor], vocab_logits: torch.Tensor) -> torch.Tensor:
        e_cat = torch.cat([norm(h) for norm, h in zip(self.aux_norms, aux_h_list)], dim=-1)
        s_stat = extract_top32_logit_stats(vocab_logits)
        epistemic_feat = F.silu(self.h_proj(e_cat) + self.s_proj(s_stat))
        gated_feat = epistemic_feat * torch.sigmoid(self.slot_gate(e_cat))
        return self.out_head(gated_feat).squeeze(-1)

    def forward(self, aux_h_list: list[torch.Tensor], vocab_logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(aux_h_list, vocab_logits))


class SingleDraftDecoderLayer(nn.Module):
    """Compact 1-layer Transformer decoder block with pre-norm MHA and SwiGLU MLP."""

    def __init__(self, dim: int, num_heads: int = 32, mlp_hidden: int = 14336):
        super().__init__()
        self.in_norm = RMSNormFP32(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, bias=False)
        self.post_norm = RMSNormFP32(dim)
        self.gate_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.up_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.down_proj = nn.Linear(mlp_hidden, dim, bias=False)

    def forward(
        self, x: torch.Tensor, kv_mem: torch.Tensor | None = None, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.in_norm(x)
        kv_in = h if kv_mem is None else torch.cat([self.in_norm(kv_mem), h], dim=1)
        attn_out, _ = self.attn(h, kv_in, kv_in, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        m = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class MultiGranularityEagleDraftHead(nn.Module):
    """
    Q_draft: 1-Layer EAGLE-3.1 style multi-granularity speculative draft head (k in 0 .. K-1).
    Reuses frozen target embeddings `frozen_embed` and full-vocabulary `frozen_lm_head`.
    """

    def __init__(self, dim: int, num_granularities: int = 4, num_heads: int = 32, mlp_hidden: int = 14336):
        super().__init__()
        self.dim = dim
        self.K = num_granularities

        self.fc_norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(3)])
        self.w_aux = nn.Linear(3 * dim, dim, bias=False)

        self.gran_embed = nn.Embedding(num_granularities, dim)
        self.gran_scale = nn.Parameter(torch.ones(num_granularities, dim) * 0.5)
        self.w_fc = nn.Linear(2 * dim, dim, bias=False)

        self.decoder_layer = SingleDraftDecoderLayer(dim=dim, num_heads=num_heads, mlp_hidden=mlp_hidden)
        self.norm_output = RMSNormFP32(dim)

    def fuse_target_aux(self, aux_h_list: list[torch.Tensor]) -> torch.Tensor:
        normed = [norm(h) for norm, h in zip(self.fc_norms, aux_h_list)]
        return self.w_aux(torch.cat(normed, dim=-1))

    def forward_step(
        self,
        prev_state: torch.Tensor,
        gran_ids: torch.Tensor,
        prev_token_ids: torch.Tensor | None,
        frozen_embed: nn.Embedding,
        frozen_lm_head: nn.Linear,
        prefix_mem: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_g = self.gran_embed(gran_ids).unsqueeze(1)
        if prev_token_ids is None:
            rhs = e_g
        else:
            with torch.no_grad():
                tok_e = frozen_embed(prev_token_ids)
            gamma = self.gran_scale[gran_ids].unsqueeze(1)
            rhs = tok_e + gamma * e_g

        v_in = self.w_fc(torch.cat([prev_state, rhs], dim=-1))
        raw_u = self.decoder_layer(v_in, kv_mem=prefix_mem)
        z_out = self.norm_output(raw_u)
        logits = F.linear(z_out, frozen_lm_head.weight, frozen_lm_head.bias)
        return z_out, logits


class EntailmentAndSupportHeads(nn.Module):
    """M_ent (directional asymmetric bilinear entailment mask) & S_supp (support scorer)."""

    def __init__(self, dim: int, proj_rank: int = 256):
        super().__init__()
        self.attn_pool = nn.Linear(dim, 1)
        self.u_pre = nn.Linear(dim, proj_rank, bias=False)
        self.u_hyp = nn.Linear(dim, proj_rank, bias=False)
        self.u_diff = nn.Linear(dim, proj_rank, bias=False)
        self.ent_out = nn.Linear(proj_rank, 1)

        self.supp_h = nn.Linear(dim, proj_rank)
        self.supp_stat = nn.Linear(5, proj_rank)
        self.supp_out = nn.Linear(proj_rank, 1)

    def pool_span(self, span_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn_pool(span_hidden).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        return (span_hidden * weights).sum(dim=1)

    def score_entailment_logits(self, r_prem: torch.Tensor, r_hyp: torch.Tensor) -> torch.Tensor:
        inter = (self.u_pre(r_prem) * self.u_hyp(r_hyp)) + self.u_diff(r_prem - r_hyp)
        return self.ent_out(F.silu(inter)).squeeze(-1)

    def score_support_logits(self, r_span: torch.Tensor, verif_stats_5d: torch.Tensor) -> torch.Tensor:
        feat = F.silu(self.supp_h(r_span) + self.supp_stat(verif_stats_5d))
        return self.supp_out(feat).squeeze(-1)

    def score_support(self, r_span: torch.Tensor, verif_stats_5d: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.score_support_logits(r_span, verif_stats_5d))


def compute_sgs_draft_joint_loss(
    draft_head: MultiGranularityEagleDraftHead,
    frozen_embed: nn.Embedding,
    frozen_lm_head: nn.Linear,
    g_ckpt: torch.Tensor,
    prefix_ctx: torch.Tensor,
    span_tokens: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_fused_states: torch.Tensor,
    top_rank_gate: int = 8,
    unroll_decay: float = 0.85,
    lambda_feat: float = 0.10,
    lambda_ord: float = 0.25,
    margin_sep: float = 0.50,
) -> torch.Tensor:
    """Joint U-step TTT + Rank-Gated Distillation + Anti-Collapse Granularity Ordering Loss."""
    B, K, U = span_tokens.shape
    device = g_ckpt.device

    if draft_head.training:
        g_ckpt = g_ckpt + torch.empty_like(g_ckpt).uniform_(-0.05, 0.05)

    bk = B * K
    gran_ids = torch.arange(K, device=device).unsqueeze(0).expand(B, K).reshape(bk)
    prev_state = g_ckpt.unsqueeze(1).expand(B, K, 1, -1).reshape(bk, 1, -1)
    run_mem = prefix_ctx.unsqueeze(1).expand(B, K, prefix_ctx.size(1), -1).reshape(bk, prefix_ctx.size(1), -1)

    flat_tokens = span_tokens.reshape(bk, U)
    flat_t_logits = teacher_logits.reshape(bk, U, -1)
    flat_t_states = draft_head.norm_output(teacher_fused_states.reshape(bk, U, -1))

    ttt_loss = torch.tensor(0.0, device=device)
    draft_step_logprobs: list[torch.Tensor] = []

    for u in range(U):
        prev_tok = None if u == 0 else flat_tokens[:, u - 1 : u]
        z_u, d_logits = draft_head.forward_step(
            prev_state=prev_state,
            gran_ids=gran_ids,
            prev_token_ids=prev_tok,
            frozen_embed=frozen_embed,
            frozen_lm_head=frozen_lm_head,
            prefix_mem=run_mem,
        )
        d_logits_1d = d_logits.squeeze(1)
        t_logits_1d = flat_t_logits[:, u, :]
        gold_tok_u = flat_tokens[:, u]

        d_logp = F.log_softmax(d_logits_1d.float(), dim=-1)
        t_logp = F.log_softmax(t_logits_1d.float(), dim=-1)
        draft_step_logprobs.append(d_logp)

        ce_u = F.nll_loss(d_logp, gold_tok_u, reduction="none")

        topk_vals, _ = torch.topk(t_logits_1d, k=min(top_rank_gate, t_logits_1d.size(-1)), dim=-1)
        gold_t_logit = t_logits_1d.gather(dim=-1, index=gold_tok_u.unsqueeze(-1)).squeeze(-1)
        beta_mask = (gold_t_logit >= topk_vals[:, -1]).float()

        kl_u = F.kl_div(d_logp, t_logp.exp(), reduction="none").sum(dim=-1)
        tok_loss_u = (1.0 - beta_mask) * ce_u + beta_mask * kl_u
        feat_loss_u = F.smooth_l1_loss(
            z_u.squeeze(1).float(), flat_t_states[:, u, :].float(), reduction="none"
        ).mean(dim=-1)

        ttt_loss = ttt_loss + (unroll_decay ** u) * (tok_loss_u + lambda_feat * feat_loss_u).mean()
        run_mem = torch.cat([run_mem, prev_state], dim=1)
        prev_state = z_u

    stack_logp = torch.stack(draft_step_logprobs, dim=1).view(B, K, U, -1)
    ord_penalties: list[torch.Tensor] = []
    for k in range(K):
        ll_self = stack_logp[:, k, :, :].gather(-1, span_tokens[:, k, :].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
        for k_adj in (k - 1, k + 1):
            if 0 <= k_adj < K:
                ll_other = (
                    stack_logp[:, k, :, :].gather(-1, span_tokens[:, k_adj, :].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
                )
                ord_penalties.append(F.relu(margin_sep - ll_self + ll_other).mean())

    ord_loss = torch.stack(ord_penalties).mean() if ord_penalties else torch.tensor(0.0, device=device)
    return ttt_loss + lambda_ord * ord_loss


def compute_diagnostic_heads_loss(
    trig_logits: torch.Tensor,
    trig_targets: torch.Tensor,
    ent_pos_logits: torch.Tensor,
    ent_neg_logits: torch.Tensor,
    supp_logits_by_k: torch.Tensor,
    supp_targets_by_k: torch.Tensor,
    pos_weight: float = 4.0,
    focal_gamma: float = 2.0,
    lambda_rank: float = 0.50,
) -> torch.Tensor:
    """Joint training objective L_diag = L_trig + L_ent + L_supp for diagnostic heads."""
    probs = torch.sigmoid(trig_logits)
    pos_term = -pos_weight * trig_targets * ((1.0 - probs) ** focal_gamma) * F.logsigmoid(trig_logits)
    neg_term = -(1.0 - trig_targets) * (probs ** focal_gamma) * F.logsigmoid(-trig_logits)
    loss_trig = (pos_term + neg_term).mean()

    loss_ent = 0.5 * (
        F.binary_cross_entropy_with_logits(ent_pos_logits, torch.ones_like(ent_pos_logits))
        + F.binary_cross_entropy_with_logits(ent_neg_logits, torch.zeros_like(ent_neg_logits))
    )

    loss_supp_bce = F.binary_cross_entropy_with_logits(supp_logits_by_k, supp_targets_by_k)
    supp_probs = torch.sigmoid(supp_logits_by_k)
    rank_terms = []
    num_eval_k = supp_probs.size(-1)
    for k in range(num_eval_k):
        for k_next in range(k + 1, num_eval_k):
            rank_terms.append(F.relu(0.05 + supp_probs[..., k] - supp_probs[..., k_next]).mean())
    loss_rank = torch.stack(rank_terms).mean() if rank_terms else torch.tensor(0.0, device=trig_logits.device)

    return loss_trig + loss_ent + loss_supp_bce + lambda_rank * loss_rank
