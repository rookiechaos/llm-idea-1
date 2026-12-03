"""
Online Clause-Rollback Speculative Granularity Steering (SGS) Reference Decoder.
Implements O(1) clause-checkpoint KV-cache rollback, 0-indexed multi-granularity
speculative branching, single-pass target verification, monotone support envelope,
and Common Random Numbers (CRN) coupling.
"""

from __future__ import annotations

CLAUSE_DELIMS = {",", ".", ";", "\n"}


def speculative_granularity_decode(
    x_tokens: list[int],
    exog_xi: list[float],
    M_base,
    Phi_trig,
    Q_draft,
    S_supp,
    lambda_hat: float | str,
    T_max: int = 512,
    L_sp: int = 24,
    K: int = 4,
    temperature: float = 0.0,
) -> str:
    """
    Execute in-flight Speculative Granularity Steering on frozen backbone `M_base`.
    Granularity levels are strictly 0-indexed: k in {0 (finest), ..., K-1 (stem-entailed safe anchor)}.
    """
    if lambda_hat == "LAMBDA_ABST":
        return M_base.format_structured_abstention(x_tokens)

    kv_cache, logits_t, h_t = M_base.prefill(x_tokens)
    top_hidden_trace = [h_t]
    y_tokens: list[int] = []

    ckpt_token_idx = 0
    ckpt_kv_len = kv_cache.seq_len
    last_steered_ckpt = -1
    step_cursor = 0

    while len(y_tokens) < T_max:
        psi_t = Phi_trig(h_t, logits_t)

        # Fast Path: Low epistemic risk OR current clause boundary has already been steered
        if psi_t <= Phi_trig.tau_trig or ckpt_token_idx <= last_steered_ckpt:
            xi_step = exog_xi[step_cursor % len(exog_xi)]
            step_cursor += 1
            w_next = M_base.crn_decode_token(logits_t, xi_step, temperature=temperature)
            if w_next == M_base.eos_token_id:
                break

            y_tokens.append(w_next)
            kv_cache, logits_t, h_t = M_base.step_one_token(w_next, kv_cache)
            top_hidden_trace.append(h_t)

            if M_base.id_to_piece(w_next) in CLAUSE_DELIMS:
                ckpt_token_idx = len(y_tokens)
                ckpt_kv_len = kv_cache.seq_len
            continue

        # Epistemic Risk Locus Detected: O(1) KV-cache rollback to clean clause boundary
        y_tokens = y_tokens[:ckpt_token_idx]
        kv_cache.truncate_to(ckpt_kv_len)
        top_hidden_trace = top_hidden_trace[: ckpt_token_idx + 1]
        last_steered_ckpt = ckpt_token_idx

        # Step B1: 1-Layer EAGLE-style multi-granularity draft expansion across k = 0 .. K-1
        draft_spans = Q_draft.batched_generate_clauses(
            prefix_top_hidden=top_hidden_trace[-1],
            granularity_tags=[f"<gran_{k}>" for k in range(K)],
            max_span_len=L_sp,
        )

        # Step B2: Single batched forward verification pass on frozen backbone M_base
        target_logprobs, target_hidden, delta_kv_slices = M_base.batched_verify_spans(
            shared_kv=kv_cache,
            candidate_spans=draft_spans,
        )

        # Step B3: Sentence-stem directional entailment filter + Monotone Score Envelope
        sent_stem = M_base.extract_active_sentence_stem(y_tokens)
        valid_chain = M_base.filter_entailment_0based(
            x_tokens, sent_stem, draft_spans, target_hidden, fallback_idx=K - 1
        )

        raw_scores = {
            k: S_supp(x_tokens, sent_stem, draft_spans[k], target_logprobs[k], target_hidden[k])
            for k in valid_chain
            if k < K - 1
        }
        monotone_scores = {
            k: max(raw_scores[j] for j in valid_chain if j <= k and j < K - 1)
            for k in raw_scores
        }

        # Step B4: Conformal Granularity Gate -> commit finest admissible level k*
        admissible = [k for k in valid_chain if k < K - 1 and monotone_scores[k] >= float(lambda_hat)]
        k_star = min(admissible) if len(admissible) > 0 else (K - 1)

        # Step B5: Zero-stitching prefix & pre-computed KV slice commit
        chosen_span = draft_spans[k_star]
        if len(chosen_span) > 0:
            y_tokens.extend(chosen_span)
            kv_cache = kv_cache.commit_branch_slice(delta_kv_slices[k_star])
            top_hidden_trace.extend(target_hidden[k_star])
            logits_t = delta_kv_slices[k_star].last_logits
            h_t = delta_kv_slices[k_star].last_hidden

            # Advance rollback checkpoint ONLY if chosen_span terminates at a clause delimiter
            if M_base.id_to_piece(chosen_span[-1]) in CLAUSE_DELIMS:
                ckpt_token_idx = len(y_tokens)
                ckpt_kv_len = kv_cache.seq_len

    return M_base.detokenize(y_tokens)
