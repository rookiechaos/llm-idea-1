"""
Automated Verification Suite for SGS-GFST Mathematical Invariants, Neural Adapters & Pilot Harness:
  1. IEEE-754 floating-point roundtrip protection in Lemma 1 (n=49, k=1).
  2. Lossless budget confluence & backward delta-recycling rescue in Lemma 2 / Theorem 1.
  3. Outlier resilience & supermartingale validity of PP-GFST in Lemma 3 / Lemma 4.
  4. PyTorch 4-head neural adapter shapes and U-step TTT rank-gated backward gradients.
  5. End-to-end 200-sample Monte Carlo pilot validity and causal gains over Post-Hoc SGS-Twin.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from scipy.stats import binom
from scripts.pilot_longfact_sgs import build_smoke_test_bundles, run_monte_carlo_comparison
from sgs.calibration import (
    calibrate_sgs_gfst_unified,
    certifiable_silver_risk_ceiling,
    compute_min_sample_size,
    hoeffding_bentkus_pvalue,
    prediction_powered_human_pvalue,
)
from sgs.models import (
    EntailmentAndSupportHeads,
    EpistemicTriggerProbe,
    MultiGranularityEagleDraftHead,
    compute_diagnostic_heads_loss,
    compute_sgs_draft_joint_loss,
)


class TestSGSConformalSuite(unittest.TestCase):
    def test_ieee754_exact_integer_sum_protection(self) -> None:
        losses = [1.0] + [0.0] * 48
        alpha = 0.10
        p_val = hoeffding_bentkus_pvalue(losses, alpha=alpha, loss_type="binary_doc")
        exact_binom = float(binom.cdf(1, 49, alpha))
        self.assertGreater(p_val, 0.015)
        self.assertLessEqual(p_val, exact_binom + 1e-12)

    def test_gfst_backward_recycling_and_lossless_confluence(self) -> None:
        Lambda = [0.90, 0.80, 0.70, 0.60]
        p_table = {0.90: 0.001, 0.80: 0.032, 0.70: 0.005, 0.60: 0.042}
        u_table = {0.90: 2.0, 0.80: 3.5, 0.70: 5.0, 0.60: 7.2}

        lam_gfst = calibrate_sgs_gfst_unified(
            Lambda=Lambda,
            alpha=0.10,
            delta=0.05,
            evaluate_threshold_fn=lambda lam: (p_table[lam], u_table[lam]),
            anchor_indices=[0, 2],
            anchor_weights=[0.60, 0.40],
            recycle_rho=0.25,
        )
        self.assertEqual(lam_gfst, 0.60)

        lam_no_recycle = calibrate_sgs_gfst_unified(
            Lambda=Lambda,
            alpha=0.10,
            delta=0.05,
            evaluate_threshold_fn=lambda lam: (p_table[lam], u_table[lam]),
            anchor_indices=[0, 2],
            anchor_weights=[0.60, 0.40],
            recycle_rho=0.0,
        )
        self.assertEqual(lam_no_recycle, 0.70)

    def test_pp_gfst_outlier_resilience_and_null_validity(self) -> None:
        silver = [0.01] * 1000
        gold_hum = [0.01] * 149 + [1.0]
        gold_auto = [0.01] * 149 + [0.0]

        p_clean_with_outlier = prediction_powered_human_pvalue(
            silver_auto_losses=silver,
            gold_hum_losses=gold_hum,
            gold_auto_losses=gold_auto,
            alpha=0.10,
            grid_G=100,
            num_perms_sil=2,
            num_perms_gold=10,
        )
        self.assertLess(p_clean_with_outlier, 0.05)

        p_violated = prediction_powered_human_pvalue(
            silver_auto_losses=[0.06] * 500,
            gold_hum_losses=[0.12] * 80,
            gold_auto_losses=[0.06] * 80,
            alpha=0.10,
            grid_G=100,
        )
        self.assertEqual(p_violated, 1.0)

    def test_pytorch_adapters_and_ttt_losses(self) -> None:
        torch.manual_seed(0)
        B, K, U, d, V = 2, 4, 5, 64, 128
        frozen_emb = nn.Embedding(V, d).requires_grad_(False)
        frozen_head = nn.Linear(d, V, bias=False).requires_grad_(False)

        probe = EpistemicTriggerProbe(hidden_dim=d, bottleneck_dim=16)
        drafter = MultiGranularityEagleDraftHead(dim=d, num_granularities=K, num_heads=4, mlp_hidden=128)
        diag_heads = EntailmentAndSupportHeads(dim=d, proj_rank=16)

        aux_h = [torch.randn(B, d) for _ in range(3)]
        v_logits = torch.randn(B, V)
        psi_out = probe(aux_h, v_logits)
        self.assertEqual(tuple(psi_out.shape), (B,))

        g_ckpt = drafter.fuse_target_aux([h.unsqueeze(1) for h in aux_h])
        prefix_ctx = torch.randn(B, 6, d)
        span_toks = torch.randint(0, V, (B, K, U))
        t_logits = torch.randn(B, K, U, V)
        t_states = torch.randn(B, K, U, d)

        loss_draft = compute_sgs_draft_joint_loss(
            drafter, frozen_emb, frozen_head, g_ckpt, prefix_ctx, span_toks, t_logits, t_states
        )
        loss_draft.backward()
        self.assertTrue(torch.isfinite(loss_draft).item())

        loss_diag = compute_diagnostic_heads_loss(
            trig_logits=probe.forward_logits(aux_h, v_logits),
            trig_targets=torch.tensor([1.0, 0.0]),
            ent_pos_logits=diag_heads.score_entailment_logits(torch.randn(4, d), torch.randn(4, d)),
            ent_neg_logits=diag_heads.score_entailment_logits(torch.randn(4, d), torch.randn(4, d)),
            supp_logits_by_k=torch.randn(B, K - 1),
            supp_targets_by_k=torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        )
        loss_diag.backward()
        self.assertTrue(torch.isfinite(loss_diag).item())

    def test_pilot_monte_carlo_validity_and_causal_gains(self) -> None:
        self.assertEqual(compute_min_sample_size(0.10, 0.05), 29)
        ceil_50 = certifiable_silver_risk_ceiling(0.10, 0.05, n_gold=50)
        self.assertTrue(0.041 < ceil_50 < 0.043)

        Lambda = [round(0.95 - 0.05 * j, 4) for j in range(15)]
        bundles = build_smoke_test_bundles(Lambda, N=200, seed=2026)
        summary = run_monte_carlo_comparison(
            bundles, Lambda, alpha=0.10, delta=0.05, n_cal=120, num_splits=200, verbose=False
        )

        self.assertEqual(summary["In-flight SGS-GFST"]["abst"], 0.0)
        self.assertLessEqual(summary["Post-Hoc SGS-Twin"]["abst"], 0.15)
        self.assertLessEqual(summary["In-flight SGS-GFST"]["viol"], 0.055)
        self.assertLessEqual(summary["Post-Hoc SGS-Twin"]["viol"], 0.055)
        self.assertGreater(summary["In-flight SGS-GFST"]["spec"], summary["Post-Hoc SGS-Twin"]["spec"])
        self.assertLess(summary["In-flight SGS-GFST"]["casc_prop"], summary["Post-Hoc SGS-Twin"]["casc_prop"])
        self.assertLess(summary["In-flight SGS-GFST"]["dppl"], summary["Post-Hoc SGS-Twin"]["dppl"])


if __name__ == "__main__":
    unittest.main()
