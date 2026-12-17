# RAPID v0.2.0 — Latent Class Analysis (LCA) Scientific Validation & Baseline v2

- **Package:** ISARIC RAPID v0.2.0 (`isaric.modeling.clustering.LCA`, `isaric.modelevaluation.gridsearch`)
- **Current Integration Branch:** `integration/lca-logistic-clean`
- **Scientific Baseline v2 Fixtures:** `tests/fixtures/lca_scientific_baseline_v2/`
- **Historical Pre-LCA Reference Commit:** `22b1a6d` (`fix: LCA default interations constant identation.`)

---

## 1. Executive Summary & Methodological Evolution

The LCA module in RAPID v0.2.0 went through two major validated milestones:

1. **Functional & Diagnostic Reporting (`LCA-01` through `LCA-08`, `GEN-03` — merged in `c2b15e1`):**
   - Integrated Nested LRT and BLRT into `grid_results`, fixed `convergence_rate` semantics (`None` when `bootstrap=False`), split `bootstrap_metrics_ic` and `bootstrap_metrics_entropy`, included `k=1` in bootstrap CIs, added 6-section `LCA` summaries, added non-mutating exploratory `summary(k=N)`, and integrated formal `decide(selected=True, k=N)` with `report()` and `save()`.
   - Observed-data StepMix EM point estimates (`LL`, `AIC`, `BIC`, `CAIC`, `SABIC`, `entropy`, `relative_entropy`, `ave_pp_min`, `occ_k_min`, `weights_`, item-response profiles, and asymptotic Nested LRT `lrt_statistic`/`lrt_p_value`) remain **numerically invariant** relative to `22b1a6d` within `1e-6`.
2. **Scientific Statistical Corrections (Phase 3B.1, Phase 3B.2, and Scientific Baseline v2 — commits `1c31e9c`, `31a75c8`, `c7a2ed7`):**
   - **Paired-$H_0$ Parametric BLRT (`1c31e9c`):** Replaced the legacy unpaired BLRT reuse of per-$k$ CI bootstrap draws with a true paired-$H_0$ parametric BLRT (`bootstrap_lrt_stepmix()`). For each consecutive `(k-1, k)` pair, synthetic replicates $X_b^*$ are sampled exclusively under the null model $H_0$ (`k-1`) using an isolated `np.random.SeedSequence` stream (`blrt_stream`, independent of `ci_stream`), and fresh clones of both $H_0$ (`k-1`) and $H_1$ (`k`) are refitted on the exact same $X_b^*$.
   - **Monte Carlo p-Value Formula (`1c31e9c`):** Uses the Davison & Hinkley (1997) / Phipson & Smyth (2010) formula:
     $$p_{\text{BLRT}} = \frac{1 + \sum_{b=1}^{B_{\text{valid}}} \mathbb{I}(LR_b^* \ge LR_{\text{obs}})}{B_{\text{valid}} + 1}$$
     with single retry (`2x` `n_init` and `max_iter`) on non-convergence or $LR_b^* < -10^{-6}$, no silent clamping of negative LRs to zero, and a 70% valid-replicate floor (`max(min(B, 3), ceil(0.70 * B))`) returning `NaN` + warning when insufficient valid replicates succeed.
   - **Type 7 Percentile Bootstrap CIs (`31a75c8`):** Replaced Efron's Bias-Corrected (BC) interval in `bootstrap_ci_stepmix()` with standard **Percentile (Hyndman & Fan Type 7 linear interpolation)** parametric bootstrap intervals (`method="percentile"` only; passing any other method raises `ValueError`). This eliminates BC boundary-clipping collapse under in-sample refitting optimism and guarantees exact affine symmetry between `entropy` and `relative_entropy`.
   - **Replicate Quality Policy (`31a75c8`):** `bootstrap_stepmix()` records `n_requested`, `n_succeeded`, `n_failed`, `n_converged`, and `n_non_converged` in `df.attrs`. `bootstrap_ci_stepmix()` evaluates valid-replicate coverage against `n_requested`, excludes non-converged and non-finite replicates, enforces a minimum 70% valid-replicate gate (`max(2, ceil(0.70 * n_requested))`), and classifies each CI into five quality tiers (`undefined`, `low_b_and_selective_failure`, `low_b_exploratory`, `caution_selective_failure`, `adequate_replication`).
   - **Bootstrap Replication Defaults:** `LCA._DEFAULT_N_ITERATIONS = 100` (with explicit warnings when `n_iterations < 100`; `n_iterations >= 100` recommended for standard inference and `>= 500` for demanding inferential analyses). Explicit overrides (including `n_iterations=1000`) are honored verbatim.

### Data Governance & Privacy Disclosure
- All committed Scientific Baseline v2 fixtures (`tests/fixtures/lca_scientific_baseline_v2/`) and automated tests use **100% deterministic synthetic datasets**.
- No patient-level clinical data or private `.feather` files are required to run or verify the LCA suite.

---

## 2. Scientific Baseline v2 Specification & Legacy Reconciliation

Committed fixtures in `tests/fixtures/lca_scientific_baseline_v2/` lock three verification tiers:
- **Tier A (Fast CI Guard):** Synthetic 3-class data (`N=150, p=13, seed=42`, `k=1..4`) with `bootstrap=False`, `B=6`, and `B=20`.
- **Tier B (Scientific Calibration, `RAPID_RUN_TIER_B_BASELINE=1`):** `B=100` null-model ($k_{\text{true}} = 1$) BLRT calibration and $k_{\text{true}} = 3$ power/recovery benchmarks.
- **Tier C (Historical Coverage):** `k=1..10` (`B=6`), `k=1..15` (`bootstrap=False`), and `k=1..4` class profile recovery JSON.

### Reconciliation of Synthetic `B=6` Benchmark (`N=150, seed=42, k=1..4`)

Observed-data EM metrics (`LL`, `AIC`, `BIC`, `CAIC`, `SABIC`, `entropy`, `relative_entropy`, `ave_pp_min`, `occ_k_min`, Nested LRT) are **unchanged** from `22b1a6d` within `1e-6`. Only the corrected **BLRT p-values** and **Percentile CIs** intentionally changed under Phase 3B.1/3B.2 (full reconciliation table in `tests/fixtures/lca_scientific_baseline_v2/legacy_reconciliation_c2b15e1_to_v2.csv`):

| `k` | `LL` (Invariant) | `BIC` (Invariant) | Nested LRT `p` (Invariant) | Legacy Unpaired BLRT `p` (`22b1a6d` / `c2b15e1`) | Corrected Paired-$H_0$ BLRT `p` (Baseline v2, `B=6`) |
| :-: | :---: | :---: | :---: | :---: | :---: |
| **1** | `-1074.978215` | `2215.094690` | `None` | `None` | `None` |
| **2** | `-993.678813` | `2122.644780` | `2.13e-27` | `0.666667` *(buggy unpaired)* | **`0.142857`** (`1/7`, minimum attainable at `B=6`) |
| **3** | `-958.649763` | `2122.735572` | `1.88e-09` | `0.666667` *(buggy unpaired)* | **`0.142857`** (`1/7`, minimum attainable at `B=6`) |
| **4** | `-949.340247` | `2174.265436` | `0.180023` | `0.500000` *(buggy unpaired)* | **`1.000000`** (`7/7`, correctly retains `k=3`) |

---

## 3. Automated LCA Test Suite & Reproducibility Commands

LCA coverage spans 7 dedicated modules under `tests/lca/`:
- `tests/lca/test_lca_smoke.py` — Core creation, binary validation, enumeration, diagnostics, plots
- `tests/lca/test_lca_bootstrap.py` — `LCA-01/02/04/05`, split IC/entropy plots, `k=1` bootstrap CIs
- `tests/lca/test_lca_summary_report_pending.py` — `GEN-03`, `LCA-03/06/07/08`, `summary(k=N)`, `decide()`, PDF/CSV/PNG/`save()`
- `tests/lca/test_lca_blrt_methodology.py` — Paired-$H_0$ BLRT, Monte Carlo p-value, RNG isolation, retry & replicate accounting, `n_iterations` overrides (including `1000`)
- `tests/lca/test_lca_percentile_ci_methodology.py` — Type 7 percentile CI, replicate quality tiers, entropy/relative-entropy affine symmetry, plot guards
- `tests/lca/test_lca_scientific_baseline_v2.py` — Tiers A, B, and C numerical baseline guards
- `tests/lca/test_lca_notebook_integration.py` — Portable `notebooks/validation/lca_development_local.ipynb` execution via `nbclient` (isolated to `tmp_path`; optional local reference notebook skipped cleanly on clean clones)

### Verification Commands

```bash
# 1. Run default LCA automated suite (Tier A + C)
pytest tests/lca -q

# 2. Run full Scientific Baseline v2 suite including Tier B (B=100)
RAPID_RUN_TIER_B_BASELINE=1 pytest tests/lca/test_lca_scientific_baseline_v2.py -q

# 3. Verify committed Scientific Baseline v2 fixtures directly
python scripts/lca/generate_scientific_baseline_v2.py --verify --include-tier-b
```

---

## 4. Known Limitations & Notes

1. **Legacy `bootstrap_lrt_lca()` Wrapper:** Deprecated in v0.2.0 (StepMix 3.0.0 removed `stepmix.bootstrapped_likelihood_ratio_test`). Now emits `DeprecationWarning` and delegates to paired-$H_0$ `bootstrap_lrt_stepmix()`.
2. **Parametric Bootstrap CI Interpretation:** Because AIC/BIC/CAIC/SABIC are model-fit criteria (not ordinary parameters), refitting synthetic replicates from the fitted model can shift the refit distribution relative to $\hat{\theta}$. Plot titles and subtitles explicitly state that bands summarize the 2.5th–97.5th percentile refit distribution (`Type 7`) and may not enclose $\hat{\theta}$.
3. **Archive Deserialization (`RAPID.load()`):** Not yet implemented in v0.2.0. `.rapid` archives store strict RFC 8259 `metadata.json` and pickled `model.pkl` (the selected `k` `StepMix` estimator when `decide(selected=True, k=N)` was called, or the reference estimator otherwise).
4. **Structural StepMix (`Y != None`):** `RAPID.create(model="lca")` supports measurement-only Bernoulli LCA (`Y=None`). Direct `bootstrap_ci_stepmix()` calls do not yet accept structural `Y`.
