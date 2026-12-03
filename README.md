# Speculative Granularity Steering (`SGS-GFST`)

> **Anonymous Double-Blind Research Release**  
> *In-Flight Conformal Generation under Autoregressive Prefix Shift and Biased Automatic Judges*

## 1. Motivation & Core Architecture

Prevailing conformal factuality methods operate as **post-hoc wrappers**: an autoregressive large language model (LLM) generates an unconstrained draft, and a secondary pipeline prunes or rewrites uncertain claims afterward. Post-hoc deletion creates dangling coreferences and leaves **cross-sentence hallucination cascades** intact, while full-response resampling incurs prohibitive latency and suffers from **prior support collapse**—instruction-tuned priors place near-zero probability mass on safe, coarser abstractions.

**Speculative Granularity Steering (`SGS-GFST`)** moves conformal factuality *in-flight* inside a frozen-backbone decoding loop and resolves the two fundamental statistical barriers triggered by mid-generation intervention (**autoregressive prefix shift** and **granularity-dependent judge bias**):

1. **Clause-Rollback Speculative Granularity Decoding (`sgs/decoding.py`, `sgs/models.py`):**
   - **Dual-Stream Epistemic Trigger Probe ($\phi_{\text{trig}}$):** Hooks early, middle, and late target hidden layers ($l = 2, \lfloor L/2 \rfloor, L-1$) with independent FP32 `RMSNorm` projections plus Top-32 logit statistics ($\log p_{(1)}$, top-2 margin, truncated entropy, tail mass) to catch both high-entropy guessing and low-entropy overconfident hallucinations ($\approx 0.03\text{ ms/step}$).
   - **$O(1)$ Clause-Checkpoint KV-Cache Rollback:** Because uncertainty spikes immediately prior to an entity slot (after prepositions/verbs are already emitted), `SGS` truncates the active token buffer and KV-cache back to the last clean clause delimiter $t_{\text{ckpt}}$.
   - **1-Layer EAGLE-3.1 Multi-Granularity Draft Head ($Q_{\text{draft}}$):** Trained via $U$-step Training-Time Test (TTT) unrolling ($U=5$) and rank-gated distillation ($R_{\text{top}}=8$) while reusing the frozen full-vocabulary `lm_head`. Expands $0$-indexed directional entailment spans $\bigl(c^{(0)} \implies c^{(1)} \implies \dots \implies c^{(K-1)}\bigr)$ anchored by a stem-entailed syntactic closure $c^{(K-1)}$.
   - **Single-Pass Batched Verification & Prefix-Maxima Gate:** A single batched forward pass on $\mathcal{M}_{\text{base}}$ computes exact target logprobs, hidden states, directional entailment masks ($M_{\text{ent}}$), monotone support scores $\tilde{S}_{\text{supp}}(c^{(k)}) = \max_{j \le k} S_{\text{supp}}(c^{(j)})$, and incremental KV slices $\Delta\mathsf{KV}^{(k)}$, committing the finest admissible span in $\approx 2\text{--}3$ token steps without post-hoc stitching.

2. **Monotonicity-Free Graphical Fixed-Sequence Testing (`GFST` in `sgs/calibration.py`):**
   - Coarsening a clause rewrites the active prefix and alters downstream token distributions, inducing local non-monotone risk bumps $\lambda \mapsto \mathcal{L}(f_\lambda(\bar{X}), Y^*)$ that invalidate standard Split Conformal Prediction and Conformal Risk Control (CRC).
   - `GFST` tests ordered grid hypotheses $\mathcal{H}_j: R_{\text{hum}}(\lambda_j) > \alpha$ ($1 \ge \lambda_1 > \dots > \lambda_M \ge 0$) using exact-arithmetic Hoeffding-Bentkus $p$-values over a multi-anchor $\delta$-recycling directed graph $\mathcal{G}_{\text{SGS}}$ ($J=3$ anchors at $0\%, 20\%, 40\%$ quantiles, weights $(0.60, 0.25, 0.15)$, backward rescue rate $\rho = 0.20$).
   - **Validity–Power Decoupling:** Adapter imperfections or prefix shifts affect statistical power only, never the finite-sample $(1 - \delta)$ PAC risk bound, while achieving $100\%$ lossless budget confluence on smooth curves and zero $1/M$ Bonferroni grid penalty.

3. **Prediction-Powered Dual-Source Human Calibration (`PP-GFST` in `sgs/calibration.py`):**
   - Automatic NLI/LLM judges exhibit granularity-dependent leniency bias $\mu_{j, g}^* = \mathbb{E}[\mathcal{L}_{\text{hum}} - \mathcal{L}_{\text{auto}}]$ toward broader abstractions.
   - `PP-GFST` couples silver evaluations $\mathcal{D}_{\text{sil}}$ ($n_s$) with simple-random-sampled human gold audits $\mathcal{D}_{\text{gold}}$ ($n_g = 50\text{--}200$) via multi-cap, permutation-averaged Empirical-Bernstein Kelly betting $e$-values over an exact interval partition $0 = \theta_0 < \dots < \theta_G = 1$, transferring finite-sample $(\alpha, \delta)$ guarantees directly to human ground truth with zero discretization error.

---

## 2. Repository Structure

```text
sgs-conformal-generation/
├── README.md                       # Architecture, theoretical guarantees & usage guide
├── LICENSE                         # MIT License (Anonymous Authors)
├── requirements.txt                # Minimal Python dependencies
├── sgs/
│   ├── __init__.py                 # Public package API
│   ├── calibration.py              # Exact HB p-values, multi-cap PP betting e-values, GFST & PP-GFST
│   ├── decoding.py                 # Online Clause-Rollback SGS decoder & CRN coupling
│   └── models.py                   # PyTorch 4-head adapter (Phi_trig, Q_draft, M_ent, S_supp) & TTT losses
├── scripts/
│   └── pilot_longfact_sgs.py       # Runnable 200-sample LongFact pilot (In-flight SGS vs. Post-Hoc Twin)
└── tests/
    └── test_sgs_suite.py           # Automated math invariant, PyTorch gradient & Monte Carlo test suite
```

---

## 3. Formal Mathematical Summary

Let $\bar{X} = (X, \xi)$ bind prompt $X$ with exogenous uniform noise $\xi \in [0, 1]^{T_{\max}}$ under $(\bar{X}, \widetilde{Y}, Y^*) \stackrel{\text{i.i.d.}}{\sim} \mathcal{P}$. Over non-trivial claims $\mathcal{A}_{\text{nt}}(Y) = \{a \in \mathcal{A}(Y) : \mathcal{I}(a \mid X) \ge \tau_{\text{triv}}\}$, we bound anti-dilution hallucination loss $\mathcal{L}_{\text{prop}}(Y, Y^*) = \min\bigl(1, \frac{1}{\max(|\mathcal{A}_{\text{nt}}(Y)|, 1)}\sum_{a \in \mathcal{A}(Y)} \mathbb{I}\{Y^* \not\implies a\}\bigr) \in [0, 1]$ and maximize verified specificity $\Phi_{\text{spec}}^*(Y, Y^* \mid X) = \sum_{a \in \mathcal{A}_{\text{nt}}(Y)} \mathbb{I}\{Y^* \implies a\} \cdot \mathcal{I}(a \mid X)$:

- **Theorem 1 (`GFST` Finite-Sample Guarantee):** Under arbitrary non-monotone autoregressive prefix shifts and arbitrary dependence among grid $p$-values, the utility maximizer $\hat{\lambda}_{\text{GFST}} \in \widehat{\Lambda}_{\text{GFST}} \cup \{\lambda_{\text{abst}}\}$ satisfies:
  $$\mathbb{P}_{\mathcal{D}_{\text{cal}} \sim \mathcal{P}^n}\Bigl(R_{\text{hum}}\bigl(\hat{\lambda}_{\text{GFST}}\bigr) \le \alpha\Bigr) \ge 1 - \delta, \qquad n_{\min}(\alpha, \pi_1 \delta) = \left\lceil \frac{\ln(1 / (\pi_1 \delta))}{-\ln(1 - \alpha)} \right\rceil.$$
- **Corollary 1.1 (`PP-GFST` Judge-Debiased Human Guarantee):** For any unknown granularity-dependent judge bias curve $\lambda_j \mapsto \mu_{j, g}^*$, profiling silver losses $L_{1:n_s, j}^{\text{sil}} \in [0, 1]$ and paired signed gold discrepancies $\Delta_{1:n_g, j}^{\text{gold}} \in [-1, 1]$ yields an exact super-uniform $p$-value $p_j^{\text{PP}}(\alpha) = \min\bigl(1, \max_{0 \le r < G}[\bar{E}_{n_s}(\theta_r) \cdot \bar{E}_{n_g}(\alpha - \theta_{r+1})]^{-1}\bigr)$, ensuring $\mathbb{P}_{\mathcal{D}_{\text{sil}}, \mathcal{D}_{\text{gold}}}\bigl(R_{\text{hum}}(\hat{\lambda}_{\text{PP-GFST}}) \le \alpha\bigr) \ge 1 - \delta$ up to the distribution-free silver ceiling $\mu_{j, s}^* < \alpha - \bigl(1 - (w\delta)^{1/n_g}\bigr)$.

---

## 4. Quickstart & Verification

### 4.1 Install Dependencies & Run Unit Tests
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```
The test suite verifies:
1. IEEE-754 exact integer summation protection in Lemma 1 (`n=49, k=1`).
2. `GFST` backward $\delta$-recycling rescue and lossless downstream confluence (`rho=0.25` vs. `rho=0.0`).
3. `PP-GFST` multi-cap single-outlier resilience (`+1.0` jump) and null validity.
4. Forward/backward gradient stability of `MultiGranularityEagleDraftHead` and the $U$-step rank-gated TTT loss.
5. 200-split Monte Carlo validity and causal dominance over `Post-Hoc SGS-Twin`.

### 4.2 Run the 200-Sample `LongFact` Pilot Study
- **2-Second Zero-GPU Smoke Benchmark:**
  ```bash
  python scripts/pilot_longfact_sgs.py --mode smoke_test --alpha 0.10 --delta 0.05 --splits 500
  ```
- **HuggingFace Model Evaluation (with `DynamicCache.crop()` Rollback & Tree Memoization):**
  ```bash
  git clone https://github.com/google-deepmind/long-form-factuality.git
  python scripts/pilot_longfact_sgs.py --mode hf_pilot \
    --model Qwen/Qwen2.5-7B-Instruct \
    --longfact_path ./long-form-factuality/longfact/longfact-objects_gpt4_01-12-2024_noduplicates \
    --cache_path ./pilot_longfact_200_cache.jsonl
  ```
- **Instant CPU Pareto Sweep from Cached Trajectories:**
  ```bash
  python scripts/pilot_longfact_sgs.py --mode replay_cache \
    --cache_path ./pilot_longfact_200_cache.jsonl \
    --alpha 0.08 --delta 0.05 --splits 1000
  ```

### 4.3 Diagnostic Metrics Reported
- `Test Risk` & `Viol(a)%`: Mean population hallucination loss $\mathcal{L}_{\text{prop}}$ and empirical violation rate across splits (bounded by $\delta = 5.0\%$).
- `Phi_spec*`: Deduplicated ground-truth verified conditional specificity utility (in nats).
- `dPPL_seam`: 12-token bi-seam perplexity delta (`[entry 4 + pre-exit 4 + downstream 4 tokens]`) relative to native greedy decoding.
- `Casc_Cond%` & `Casc_Prop%`: Unsupported claim fraction and leaked root-entity snowball propagation in sentences $[m_0 + 1, m_0 + 2]$ following the first native false triggered locus $m_0$.
