"""
Exact-Arithmetic Finite-Sample Risk Control Primitives for SGS-GFST:
  - Lemma 1: Super-uniform Hoeffding-Bentkus p-values (zero float64 truncation bias).
  - Lemma 2 & Theorem 1: Multi-anchor Graphical Fixed-Sequence Testing (GFST) with delta-recycling.
  - Lemma 3, Lemma 4 & Corollary 1.1: Discretization-free multi-cap permutation-averaged
    Prediction-Powered betting e-values (PP-GFST) for biased automatic judges.
"""

from __future__ import annotations

import math
import random
from typing import Callable

from scipy.stats import binom


def kl_bernoulli(a: float, b: float) -> float:
    """Compute Bernoulli relative entropy h_1(a, b) with exact boundary safety."""
    eps = 1e-12
    a = min(max(a, 0.0), 1.0)
    t1 = 0.0 if a <= eps else a * math.log(a / b)
    t2 = 0.0 if (1.0 - a) <= eps else (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return t1 + t2


def hoeffding_bentkus_pvalue(
    losses: list[float], alpha: float, loss_type: str = "bounded_prop"
) -> float:
    """
    Lemma 1: Finite-sample super-uniform p-value under i.i.d. sampling and H_j: R(lambda_j) > alpha.
    Eliminates IEEE-754 `/ n * n` roundtrip floor truncation via direct integer/fsum summation.
    """
    if not losses:
        raise ValueError("Loss sequence must be non-empty.")
    n = len(losses)
    sum_losses = math.fsum(losses)
    r_hat = sum_losses / n
    if r_hat >= alpha:
        return 1.0

    p_hoeff = math.exp(-n * kl_bernoulli(r_hat, alpha))
    if loss_type == "binary_doc":
        k_cnt = sum(int(round(x)) for x in losses)
        p_bent = float(binom.cdf(k_cnt, n, alpha))
    elif loss_type == "bounded_prop":
        k_cnt = math.ceil(sum_losses)
        p_bent = math.e * float(binom.cdf(k_cnt, n, alpha))
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    return min(1.0, p_hoeff, p_bent)


def compute_min_sample_size(alpha: float, local_delta: float) -> int:
    """Analytical minimum zero-loss sample size n_min(alpha, w * delta) to certify a non-empty set."""
    if not (0.0 < alpha < 1.0 and 0.0 < local_delta < 1.0):
        raise ValueError("alpha and local_delta must lie strictly in (0, 1).")
    return math.ceil(math.log(1.0 / local_delta) / (-math.log(1.0 - alpha)))


def certifiable_silver_risk_ceiling(alpha: float, local_delta: float, n_gold: int) -> float:
    """
    Information-theoretic distribution-free ceiling on certifiable silver risk mu_{j,s}^*
    given n_gold human audits without prior single-document error magnitude bounds:
      mu_{j,s}^* < alpha - (1 - (local_delta)^(1 / n_gold)).
    """
    if n_gold <= 0:
        return 0.0
    worst_jump_margin = 1.0 - (local_delta ** (1.0 / n_gold))
    return max(0.0, alpha - worst_jump_margin)


def _logsumexp(log_vals: list[float]) -> float:
    """Numerically stable log-sum-exp preventing float64 overflow/underflow."""
    max_v = max(log_vals)
    if math.isinf(max_v):
        return max_v
    return max_v + math.log(math.fsum(math.exp(v - max_v) for v in log_vals))


def _log_betting_single_pass(
    z_seq: list[float],
    theta_null: float,
    c_max: float,
    tau_0: float = 1.0,
    v_0: float = 0.01,
) -> float:
    """
    Lemma 3 core: Single-trajectory predictable Empirical-Bernstein Kelly log e-value
    for two-sided bounded observations z_t in [-1, 1] under H_0: E[Z] >= theta_null.
    """
    if not (-1.0 <= theta_null < 1.0):
        raise ValueError(f"theta_null={theta_null} must lie in [-1, 1).")
    if not (0.0 < c_max < 1.0):
        raise ValueError(f"c_max={c_max} must lie strictly in (0, 1).")

    nu_cap = c_max / (1.0 - theta_null)
    log_terms: list[float] = []
    sum_z = 0.0
    sum_sq_dev = 0.0

    for t_idx, raw_z in enumerate(z_seq):
        if not (-1.0 - 1e-9 <= raw_z <= 1.0 + 1e-9):
            raise ValueError(f"Observation z_t={raw_z} violates [-1, 1] support.")
        z_t = min(max(raw_z, -1.0), 1.0)

        denom_cnt = t_idx + tau_0
        mu_prev = sum_z / denom_cnt
        v_prev = (v_0 + sum_sq_dev) / denom_cnt

        diff = theta_null - mu_prev
        if diff > 0.0:
            kelly_nu = diff / (v_prev + diff * diff)
            nu_t = min(nu_cap, kelly_nu)
        else:
            nu_t = 0.0

        step_increment = nu_t * (theta_null - z_t)
        log_terms.append(math.log1p(step_increment))

        sum_z += z_t
        dev = z_t - mu_prev
        sum_sq_dev += dev * dev

    return math.fsum(log_terms)


def _precompute_permutations(z_data: list[float], num_perms: int, seed: int) -> list[list[float]]:
    """Generate data-independent deterministic permutations preserving the i.i.d. law."""
    if num_perms <= 1:
        return [list(z_data)]
    rng = random.Random(seed)
    n = len(z_data)
    perms: list[list[float]] = []
    for _ in range(num_perms):
        indices = list(range(n))
        rng.shuffle(indices)
        perms.append([z_data[i] for i in indices])
    return perms


def log_robust_mixture_betting_evalue(
    permuted_streams: list[list[float]],
    theta_null: float,
    caps: tuple[float, ...] = (0.50, 0.75, 0.90),
    cap_weights: tuple[float, ...] = (0.20, 0.30, 0.50),
) -> float:
    """
    Lemma 3: Outlier-resilient & order-stabilized convex mixture log e-value.
    Preserves E[bar_E_n(theta_null)] <= 1 under E[Z] >= theta_null by linearity of expectation.
    """
    if len(caps) != len(cap_weights) or abs(math.fsum(cap_weights) - 1.0) > 1e-9:
        raise ValueError("caps and cap_weights must match and sum to 1.")
    log_b = math.log(len(permuted_streams))
    components = [
        math.log(eta_q) - log_b + _log_betting_single_pass(seq, theta_null, c_q)
        for seq in permuted_streams
        for c_q, eta_q in zip(caps, cap_weights)
    ]
    return _logsumexp(components)


def prediction_powered_human_pvalue(
    silver_auto_losses: list[float],
    gold_hum_losses: list[float],
    gold_auto_losses: list[float],
    alpha: float,
    grid_G: int = 200,
    num_perms_sil: int = 3,
    num_perms_gold: int = 20,
    perm_seed: int = 2026,
    caps: tuple[float, ...] = (0.50, 0.75, 0.90),
    cap_weights: tuple[float, ...] = (0.20, 0.30, 0.50),
) -> float:
    """
    Lemma 4 & Corollary 1.1: Discretization-free conservative interval profile p-value p_j^{PP}(alpha).
    Rigorously tests H_j^{hum}: R_hum(lambda_j) > alpha despite granularity-dependent automatic judge bias.
    """
    if len(gold_hum_losses) != len(gold_auto_losses) or len(gold_hum_losses) == 0:
        raise ValueError("Paired gold human and auto losses must be non-empty and equal length.")
    if len(silver_auto_losses) == 0 or not (0.0 < alpha < 1.0):
        raise ValueError("Silver losses must be non-empty and alpha in (0, 1).")

    gold_deltas = [lh - la for lh, la in zip(gold_hum_losses, gold_auto_losses)]
    sil_perms = _precompute_permutations(silver_auto_losses, num_perms_sil, perm_seed)
    gold_perms = _precompute_permutations(gold_deltas, num_perms_gold, perm_seed + 1)

    theta_grid = [r / grid_G for r in range(grid_G + 1)]
    min_joint_log_e = float("inf")

    for r in range(grid_G):
        theta_left = theta_grid[r]
        theta_right = alpha - theta_grid[r + 1]
        log_e_sil = log_robust_mixture_betting_evalue(sil_perms, theta_left, caps, cap_weights)
        log_e_gold = log_robust_mixture_betting_evalue(gold_perms, theta_right, caps, cap_weights)
        joint_log_e = log_e_sil + log_e_gold
        if joint_log_e < min_joint_log_e:
            min_joint_log_e = joint_log_e

    return 1.0 if min_joint_log_e <= 0.0 else math.exp(-min_joint_log_e)


def build_sgs_recycling_graph(
    M: int,
    anchor_indices: list[int] | None = None,
    anchor_weights: list[float] | None = None,
    recycle_rho: float = 0.20,
    enable_terminal_wrap: bool = True,
) -> tuple[list[float], list[list[float]]]:
    """
    Construct 0-based multi-anchor delta-recycling graph G_SGS = (I, w^(0), G^(0)).
    Default places J=3 anchors at 0%, 20%, 40% quantiles with weights (0.60, 0.25, 0.15).
    """
    if M <= 0:
        raise ValueError("Grid size M must be positive.")
    if M == 1:
        return [1.0], [[0.0]]

    if anchor_indices is None:
        raw = [0, max(1, M // 5), max(2, (2 * M) // 5)]
        anchor_indices = sorted({min(idx, M - 2) for idx in raw})
    if anchor_weights is None:
        base_w = [0.60, 0.25, 0.15][: len(anchor_indices)]
        s_w = math.fsum(base_w)
        anchor_weights = [wt / s_w for wt in base_w]

    if len(anchor_indices) != len(anchor_weights) or not (0.0 <= recycle_rho < 1.0):
        raise ValueError("Invalid anchor configuration or recycle_rho outside [0, 1).")

    w = [0.0] * M
    norm_s = math.fsum(anchor_weights)
    norm_pi = [wt / norm_s for wt in anchor_weights]
    for idx, wt in zip(anchor_indices, norm_pi):
        w[idx] += wt

    G = [[0.0] * M for _ in range(M)]
    sec_map = {anchor_indices[r]: anchor_indices[r - 1] for r in range(1, len(anchor_indices))}
    for j in range(M - 1):
        if j in sec_map and recycle_rho > 0.0:
            G[j][j + 1] = 1.0 - recycle_rho
            G[j][sec_map[j]] = recycle_rho
        else:
            G[j][j + 1] = 1.0

    if enable_terminal_wrap:
        wrap = [(idx, wt) for idx, wt in zip(anchor_indices, norm_pi) if idx != M - 1]
        wrap_s = math.fsum(wt for _, wt in wrap)
        if wrap_s > 0.0:
            for idx, wt in wrap:
                G[M - 1][idx] = wt / wrap_s

    return w, G


def calibrate_sgs_gfst_unified(
    Lambda: list[float],
    alpha: float,
    delta: float,
    evaluate_threshold_fn: Callable[[float], tuple[float, float]],
    anchor_indices: list[int] | None = None,
    anchor_weights: list[float] | None = None,
    recycle_rho: float = 0.20,
) -> float | str:
    """
    Unified Graphical Fixed-Sequence Testing engine (Theorem 1 & Corollary 1.1).
    `evaluate_threshold_fn(lam)` lazily returns `(valid_pvalue, verified_specificity_utility)`.
    Returns optimal certified threshold in `Lambda` or `"LAMBDA_ABST"`.
    """
    M = len(Lambda)
    w, G = build_sgs_recycling_graph(M, anchor_indices, anchor_weights, recycle_rho)
    active = set(range(M))
    rejected: set[int] = set()
    cache: dict[int, tuple[float, float]] = {}

    while True:
        hit_j = None
        for j in sorted(active):
            thresh = w[j] * delta
            if thresh > 0.0:
                if j not in cache:
                    cache[j] = evaluate_threshold_fn(Lambda[j])
                if cache[j][0] <= thresh:
                    hit_j = j
                    break
        if hit_j is None:
            break

        active.remove(hit_j)
        rejected.add(hit_j)
        w_old, G_old = w[:], [row[:] for row in G]

        for l in active:
            w[l] = w_old[l] + w_old[hit_j] * G_old[hit_j][l]
        for l in active:
            denom = 1.0 - G_old[l][hit_j] * G_old[hit_j][l]
            for k in active:
                if l != k and denom > 1e-12:
                    G[l][k] = (G_old[l][k] + G_old[l][hit_j] * G_old[hit_j][k]) / denom
                else:
                    G[l][k] = 0.0

        w[hit_j] = 0.0
        for m in range(M):
            G[hit_j][m] = 0.0
            G[m][hit_j] = 0.0

    if not rejected:
        return "LAMBDA_ABST"

    best_j = max(rejected, key=lambda idx: (cache[idx][1], -Lambda[idx]))
    return Lambda[best_j]
