"""
Phase 3B.1 Scientific Regression Tests: Parametric Bootstrap RNG Isolation & LCA BLRT.

Validates the statistically corrected paired-H0 parametric BLRT implementation
(McLachlan 1987; Nylund, Asparouhov & Muthén 2007; Dziak, Lanza & Tan 2014;
Davison & Hinkley 1997; Phipson & Smyth 2010) and NumPy SeedSequence RNG isolation:

- Same-sample H0/H1 pairing invariant (spy verification)
- Independent reference BLRT agreement & finite-bootstrap p-value correction
- Deterministic same-seed reproduction & different-seed variation (Bernoulli & Nested)
- Strict immutability of fitted StepMix estimators and internal RNG state
- Failure injection, non-convergence retry/exclusion, negative-LR retry/exclusion
- Valid-replicate denominator and selective-failure floor/warnings
- Default B=100, explicit low-B (B=6, B=20) override + warnings, bootstrap=False invariance
- Legacy unpaired stats_null/stats_alt rejection with migration guidance
- Non-consecutive class grids & end-to-end LCA integration (grid_results, summary, decide, report, save)
- Synthetic true K=3 and true K=1 null behavior at inferential replication count (B=100)
"""

import copy
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stepmix.stepmix import StepMix

import isaric as isa
from isaric.modelevaluation.gridsearch import (
    _sample_from_stepmix,
    bootstrap_lrt_stepmix,
    bootstrap_stepmix,
)
from isaric.modeling.clustering import LCA
from tests.lca.synthetic_data import LCA_SYMPTOM_VARS, generate_synthetic_lca_data


def _fit_stepmix(X: np.ndarray, k: int, n_init: int = 5, max_iter: int = 500, seed: int = 42) -> StepMix:
    m = StepMix(
        n_components=k,
        measurement="bernoulli",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,
        verbose=0,
        progress_bar=0,
    )
    m.fit(X)
    return m


def _rng_state_signature(rng: np.random.RandomState):
    """Return an immutable snapshot of a numpy RandomState."""
    st = rng.get_state()
    return (st[0], tuple(st[1].tolist()), st[2], st[3], st[4])


def _generate_null_k1_data(n_samples: int = 150, n_vars: int = 13, seed: int = 777) -> pd.DataFrame:
    """Generate a single-class (K=1) binary dataset of independent Bernoulli items."""
    rng = np.random.default_rng(seed)
    probs = np.linspace(0.20, 0.80, n_vars)
    mat = rng.binomial(1, probs, size=(n_samples, n_vars)).astype(int)
    for j in range(n_vars):
        if mat[:, j].sum() == 0:
            mat[0, j] = 1
        elif mat[:, j].sum() == n_samples:
            mat[0, j] = 0
    return pd.DataFrame(mat, columns=LCA_SYMPTOM_VARS[:n_vars])


# ============================================================================
# 1. SAME-SAMPLE H0/H1 PAIRING SPY TEST & INDEPENDENT REFERENCE BLRT
# ============================================================================

def test_blrt_same_sample_h0_h1_pairing_spy(synthetic_df, symptom_vars, monkeypatch):
    """
    White-box spy test verifying that in every BLRT replicate:
    - H0 (k-1) and H1 (k) are fitted to the EXACT SAME bootstrap dataset X_star.
    - alt_model.sample() is NEVER invoked (bootstrap data come exclusively from H0).
    - Distinct replicates receive genuinely different synthetic datasets.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)

    orig_fit = StepMix.fit
    orig_sample = StepMix.sample
    captured_fits = []
    alt_sample_calls = []

    def _spy_fit(self, X_in, Y=None, **kwargs):
        captured_fits.append((int(self.n_components), np.array(X_in, copy=True)))
        return orig_fit(self, X_in, Y=Y, **kwargs)

    def _spy_sample(self, n_samples, labels=None):
        if int(self.n_components) == 2:
            alt_sample_calls.append(n_samples)
        return orig_sample(self, n_samples, labels=labels)

    monkeypatch.setattr(StepMix, "fit", _spy_fit)
    monkeypatch.setattr(StepMix, "sample", _spy_sample)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detail = bootstrap_lrt_stepmix(
            null_model=m1,
            alt_model=m2,
            X=X,
            n_bootstrap=6,
            random_state=42,
            retry_n_init_multiplier=1,  # disable retries so fit sequence is strictly 2*B
            return_details=True,
        )

    # alt_model (k=2) must never be used as the sampling distribution
    assert len(alt_sample_calls) == 0, "BLRT must generate bootstrap samples exclusively under H0"

    # Exactly 2 fits per replicate: (H0, H1) on the identical dataset X_b*
    assert len(captured_fits) == 12
    rep_datasets = []
    for rep in range(6):
        k_first, X_first = captured_fits[2 * rep]
        k_second, X_second = captured_fits[2 * rep + 1]
        assert k_first == 1 and k_second == 2
        assert np.array_equal(X_first, X_second), (
            f"Replicate {rep}: H0 and H1 were NOT fitted on the same bootstrap sample!"
        )
        rep_datasets.append(X_first)

    # Distinct replicates must not reuse identical datasets
    n_distinct_pairs = sum(
        not np.array_equal(rep_datasets[i], rep_datasets[i + 1])
        for i in range(len(rep_datasets) - 1)
    )
    assert n_distinct_pairs == len(rep_datasets) - 1
    assert detail["n_requested"] == 6


def test_blrt_matches_independent_reference_algorithm(synthetic_df, symptom_vars):
    """
    Compare bootstrap_lrt_stepmix() against an independent reference implementation
    of McLachlan (1987) / Nylund et al. (2007) / Phipson & Smyth (2010) on the
    exact same observed models and verify formula consistency.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=5, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=5, seed=42)

    B = 12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detail = bootstrap_lrt_stepmix(
            null_model=m1,
            alt_model=m2,
            X=X,
            n_bootstrap=B,
            random_state=123,
            return_details=True,
        )

    # Exact observed LR check
    expected_lr_obs = 2.0 * (m2.score(X) - m1.score(X)) * X.shape[0]
    assert np.isclose(detail["lr_observed"], expected_lr_obs, rtol=1e-12, atol=1e-12)

    # Exact Phipson & Smyth / Davison & Hinkley finite-bootstrap p-value formula
    lr_stats = detail["bootstrap_lr_stats"]
    n_valid = detail["n_valid"]
    assert len(lr_stats) == n_valid
    assert n_valid >= 10
    expected_ge = int(np.sum(lr_stats >= expected_lr_obs))
    assert detail["n_ge_observed"] == expected_ge
    expected_p = (1 + expected_ge) / (n_valid + 1)
    assert np.isclose(detail["p_value"], expected_p, rtol=1e-12)
    # Finite-bootstrap p-value must never be exact zero
    assert detail["p_value"] >= 1.0 / (n_valid + 1)

    # Independent reference run (different independent RNG stream) must yield
    # a comparable tight H0 null distribution (SD << unpaired O(N) SD ~ 50-90)
    rng_ref = np.random.default_rng(98765)
    probs_h0 = m1._mm.parameters["pis"][0]
    ref_lrs = []
    for b in range(B):
        X_b = rng_ref.binomial(1, probs_h0, size=X.shape)
        r0 = _fit_stepmix(X_b, k=1, n_init=5, seed=500 + b)
        r1 = _fit_stepmix(X_b, k=2, n_init=5, seed=900 + b)
        if r0.converged_ and r1.converged_:
            ref_lrs.append(2.0 * (r1.score(X_b) - r0.score(X_b)) * X.shape[0])
    ref_arr = np.asarray(ref_lrs, dtype=float)
    assert np.std(lr_stats, ddof=1) < 15.0
    assert np.std(ref_arr, ddof=1) < 15.0
    assert abs(np.mean(lr_stats) - np.mean(ref_arr)) < 10.0


# ============================================================================
# 2. DETERMINISTIC RNG ISOLATION & MODEL IMMUTABILITY
# ============================================================================

def test_rng_reproducibility_variation_and_immutability(synthetic_df, symptom_vars):
    """
    Verify deterministic SeedSequence behavior:
    - Same random_state produces bitwise identical BLRT and bootstrap_stepmix outputs.
    - Different random_state values produce genuinely different synthetic samples.
    - Fitted models and their internal _mm.random_state are NEVER mutated.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)

    state_m1_before = _rng_state_signature(m1._mm.random_state)
    state_m2_before = _rng_state_signature(m2._mm.random_state)
    weights_m2_before = m2.weights_.copy()
    pis_m2_before = m2._mm.parameters["pis"].copy()

    # 1. bootstrap_stepmix repeated with same seed -> identical & zero mutation
    bs_a = bootstrap_stepmix(m2, X, n_bootstrap=5, parametric=True, random_state=42)
    bs_b = bootstrap_stepmix(m2, X, n_bootstrap=5, parametric=True, random_state=42)
    bs_c = bootstrap_stepmix(m2, X, n_bootstrap=5, parametric=True, random_state=999)

    pd.testing.assert_frame_equal(bs_a, bs_b)
    assert not np.allclose(bs_a["LL"].values, bs_c["LL"].values), (
        "Different random_state values must produce different parametric bootstrap draws!"
    )

    # 2. bootstrap_lrt_stepmix repeated with same seed -> identical; different seed -> distinct
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blrt_a = bootstrap_lrt_stepmix(m1, m2, X, n_bootstrap=5, random_state=42, return_details=True)
        blrt_b = bootstrap_lrt_stepmix(m1, m2, X, n_bootstrap=5, random_state=42, return_details=True)
        blrt_c = bootstrap_lrt_stepmix(m1, m2, X, n_bootstrap=5, random_state=999, return_details=True)

    assert np.allclose(blrt_a["bootstrap_lr_stats"], blrt_b["bootstrap_lr_stats"], rtol=0.0, atol=0.0)
    assert blrt_a["p_value"] == blrt_b["p_value"]
    assert not np.allclose(blrt_a["bootstrap_lr_stats"], blrt_c["bootstrap_lr_stats"])

    # 3. Verify fitted estimators and their internal RNGs were NOT mutated
    assert _rng_state_signature(m1._mm.random_state) == state_m1_before
    assert _rng_state_signature(m2._mm.random_state) == state_m2_before
    assert np.array_equal(m2.weights_, weights_m2_before)
    assert np.array_equal(m2._mm.parameters["pis"], pis_m2_before)


def test_stepmix_nested_measurement_sampling_rng_isolation(synthetic_df, symptom_vars):
    """
    Verify _sample_from_stepmix recursively controls internal RNGs for multi-block
    Nested measurement models without mutating any sub-model RNG.
    """
    X = synthetic_df[symptom_vars].values
    measurement_spec = {
        "block_a": {"model": "bernoulli", "n_columns": 6},
        "block_b": {"model": "bernoulli", "n_columns": 7},
    }
    m_nested = StepMix(
        n_components=2,
        measurement=measurement_spec,
        n_init=2,
        max_iter=200,
        random_state=42,
        verbose=0,
        progress_bar=0,
    ).fit(X)

    top_state_before = _rng_state_signature(m_nested._mm.random_state)
    sub_states_before = {
        k: _rng_state_signature(sub.random_state)
        for k, sub in m_nested._mm.models.items()
    }

    X_s1, _, _ = _sample_from_stepmix(m_nested, len(X), np.random.SeedSequence(77))
    X_s2, _, _ = _sample_from_stepmix(m_nested, len(X), np.random.SeedSequence(77))
    X_s3, _, _ = _sample_from_stepmix(m_nested, len(X), np.random.SeedSequence(88))

    assert np.array_equal(X_s1, X_s2)
    assert not np.array_equal(X_s1, X_s3)
    assert _rng_state_signature(m_nested._mm.random_state) == top_state_before
    for k, sub in m_nested._mm.models.items():
        assert _rng_state_signature(sub.random_state) == sub_states_before[k]


# ============================================================================
# 3. FAILURE INJECTION, NON-CONVERGENCE, NEGATIVE LR & VALID DENOMINATOR
# ============================================================================

def test_blrt_fit_failure_injection_accounting_and_floor(synthetic_df, symptom_vars, monkeypatch):
    """
    Verify replicate accounting, valid-replicate denominator, selective-failure
    warning, and NaN return when failures push valid replicates below the floor.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    orig_fit = StepMix.fit

    # Case A: 2 of 10 alt fits raise RuntimeError -> 8/10 valid (>= 70% floor)
    alt_calls = {"n": 0}

    def _flaky_alt_2_of_10(self, X_in, Y=None, **kwargs):
        if int(self.n_components) == 2:
            alt_calls["n"] += 1
            if alt_calls["n"] in (2, 7):
                raise RuntimeError("Injected EM numerical crash")
        return orig_fit(self, X_in, Y=Y, **kwargs)

    monkeypatch.setattr(StepMix, "fit", _flaky_alt_2_of_10)

    with pytest.warns(UserWarning, match=r"Excluded 2/10 invalid replicates"):
        det_a = bootstrap_lrt_stepmix(
            m1, m2, X, n_bootstrap=10, random_state=42, return_details=True, _warn_low_b=False
        )

    assert det_a["n_requested"] == 10
    assert det_a["n_valid"] == 8
    assert det_a["n_failed"] == 2
    assert det_a["n_converged_null"] == 10
    assert det_a["n_converged_alt"] == 8
    assert np.isclose(det_a["conv_rate_null"], 1.0)
    assert np.isclose(det_a["conv_rate_alt"], 0.8)
    assert len(det_a["bootstrap_lr_stats"]) == 8
    assert np.isclose(det_a["p_value"], (1 + det_a["n_ge_observed"]) / (8 + 1))

    # Case B: 5 of 10 alt fits crash -> 5/10 valid (< 70% floor=7) -> NaN + warning
    alt_calls["n"] = 0

    def _flaky_alt_5_of_10(self, X_in, Y=None, **kwargs):
        if int(self.n_components) == 2:
            alt_calls["n"] += 1
            if alt_calls["n"] <= 5:
                raise RuntimeError("Injected severe failure")
        return orig_fit(self, X_in, Y=Y, **kwargs)

    monkeypatch.setattr(StepMix, "fit", _flaky_alt_5_of_10)

    with pytest.warns(UserWarning, match=r"Insufficient valid replicates"):
        det_b = bootstrap_lrt_stepmix(
            m1, m2, X, n_bootstrap=10, random_state=42, return_details=True, _warn_low_b=False
        )

    assert det_b["n_requested"] == 10
    assert det_b["n_valid"] == 5
    assert det_b["n_failed"] == 5
    assert np.isnan(det_b["p_value"])


def test_blrt_non_convergence_retry_and_exclusion(synthetic_df, symptom_vars, monkeypatch):
    """
    Verify non-converged replicates trigger a single retry with increased multistart
    and are excluded (not treated as valid) if they remain non-converged.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    orig_fit = StepMix.fit

    # Attempt 1 on rep 0 (n_init==3) fails convergence; retry (n_init>3) succeeds.
    # Attempt 1 & retry on rep 1 both stay non-converged -> must be excluded.
    rep_alt_state = {"attempt1_count": 0, "retry_n_inits": []}

    def _controlled_conv_fit(self, X_in, Y=None, **kwargs):
        res = orig_fit(self, X_in, Y=Y, **kwargs)
        if int(self.n_components) == 2:
            if int(self.n_init) == 3:
                rep_alt_state["attempt1_count"] += 1
                if rep_alt_state["attempt1_count"] in (1, 2):
                    res.converged_ = False
            else:
                rep_alt_state["retry_n_inits"].append(int(self.n_init))
                # First retry (rep 0) recovers; second retry (rep 1) remains non-converged
                if len(rep_alt_state["retry_n_inits"]) == 2:
                    res.converged_ = False
                else:
                    res.converged_ = True
        return res

    monkeypatch.setattr(StepMix, "fit", _controlled_conv_fit)

    with pytest.warns(UserWarning, match=r"Excluded 1/6 invalid replicates.*non_converged=1"):
        det = bootstrap_lrt_stepmix(
            m1,
            m2,
            X,
            n_bootstrap=6,
            random_state=42,
            n_init=3,
            retry_n_init_multiplier=2,
            return_details=True,
            _warn_low_b=False,
        )

    assert det["n_retried"] == 2
    assert all(ni >= 6 for ni in rep_alt_state["retry_n_inits"])
    assert det["n_retry_recovered"] == 1
    assert det["n_valid"] == 5
    assert det["n_failed"] == 1
    assert det["n_converged_alt"] == 5
    assert np.isfinite(det["p_value"])


def test_blrt_negative_lr_retry_and_no_silent_clamping(synthetic_df, symptom_vars, monkeypatch):
    """
    Verify materially negative LR triggers a retry, and if still negative,
    increments n_negative_lr and excludes the replicate instead of silently
    clamping LR to zero.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    orig_score = StepMix.score

    # Force alt_model bootstrap score far below null score on rep 0 (both attempt 1 and retry)
    alt_score_calls = {"n": 0}

    def _neg_lr_score(self, X_in, Y=None, **kwargs):
        val = orig_score(self, X_in, Y=Y, **kwargs)
        if int(self.n_components) == 2 and self is not m2:
            alt_score_calls["n"] += 1
            if alt_score_calls["n"] in (1, 2):  # attempt 1 + retry of rep 0
                return val - 5.0
        return val

    monkeypatch.setattr(StepMix, "score", _neg_lr_score)

    with pytest.warns(UserWarning, match=r"negative_lr=1"):
        det = bootstrap_lrt_stepmix(
            m1,
            m2,
            X,
            n_bootstrap=6,
            random_state=42,
            n_init=3,
            return_details=True,
            _warn_low_b=False,
        )

    assert det["n_negative_lr"] == 1
    assert det["n_retried"] >= 1
    assert det["n_valid"] == 5
    assert det["n_failed"] == 1
    # Verify rep 0 recorded the true negative LR (not silently clamped to 0.0) and valid=False
    rec0 = det["replicate_records"].iloc[0]
    assert rec0["lr_stat"] < -1.0
    assert bool(rec0["negative_lr"]) is True
    assert bool(rec0["valid"]) is False
    assert rec0["failure_reason"] == "negative_lr"


def test_blrt_finite_correction_exact_equality_and_nonzero_floor(synthetic_df, symptom_vars, monkeypatch):
    """
    Verify exact Phipson & Smyth (2010) formula:
    p = (1 + count(LR_boot >= LR_obs)) / (B_valid + 1), including exact ties (==).
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=2, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=2, seed=42)
    orig_score = StepMix.score
    obs_diff = m2.score(X) - m1.score(X)

    # Make exactly 2 of 6 bootstrap replicates have LR_b == LR_obs, and 4 have LR_b < LR_obs
    alt_boot_idx = {"i": 0}

    def _controlled_score(self, X_in, Y=None, **kwargs):
        if self is m1 or self is m2:
            return orig_score(self, X_in, Y=Y, **kwargs)
        if int(self.n_components) == 1:
            return -7.0
        alt_boot_idx["i"] += 1
        if alt_boot_idx["i"] in (1, 4):
            return -7.0 + obs_diff  # exact tie: LR_b == LR_obs
        return -7.0 + 0.1 * obs_diff  # strictly below LR_obs

    monkeypatch.setattr(StepMix, "score", _controlled_score)

    det = bootstrap_lrt_stepmix(
        m1,
        m2,
        X,
        n_bootstrap=6,
        random_state=42,
        n_init=2,
        return_details=True,
        _warn_low_b=False,
    )
    assert det["n_valid"] == 6
    assert det["n_ge_observed"] == 2
    assert np.isclose(det["p_value"], (1 + 2) / (6 + 1), rtol=1e-12)


# ============================================================================
# 4. PUBLIC API COMPATIBILITY, DEFAULTS, LOW-B WARNINGS & NON-CONSECUTIVE K
# ============================================================================

def test_bootstrap_lrt_stepmix_rejects_legacy_unpaired_stats(synthetic_df, symptom_vars):
    """
    Passing legacy unpaired stats_null/stats_alt (keyword or positional) must
    raise ValueError with clear migration guidance rather than silently computing
    statistically invalid p-values.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=2, seed=42)
    m2 = _fit_stepmix(X, k=2, n_init=2, seed=42)
    s1 = bootstrap_stepmix(m1, X, n_bootstrap=3, parametric=True, random_state=42)
    s2 = bootstrap_stepmix(m2, X, n_bootstrap=3, parametric=True, random_state=43)

    # Keyword legacy invocation
    with pytest.raises(ValueError, match="no longer accepts precomputed 'stats_null'"):
        bootstrap_lrt_stepmix(m1, m2, X=X, stats_null=s1, stats_alt=s2, n_bootstrap=3)

    # Positional legacy invocation: (null_model, alt_model, stats_null, stats_alt, X, Y, n_bootstrap)
    with pytest.raises(ValueError, match="no longer accepts precomputed 'stats_null'"):
        bootstrap_lrt_stepmix(m1, m2, s1, s2, X, None, 3)

    # Valid new public API returns float by default
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_float = bootstrap_lrt_stepmix(m1, m2, X, n_bootstrap=4, random_state=42)
    assert isinstance(p_float, float)
    assert 1.0 / 5.0 <= p_float <= 1.0


def test_lca_default_b100_and_low_b_warnings_and_non_consecutive_grid(synthetic_df, symptom_vars):
    """
    Verify:
    - LCA._LCA_DEFAULT_N_ITERATIONS == 100.
    - Explicit low-B overrides (B=6, B=20) are preserved (never auto-bumped to 100)
      and emit UserWarning mentioning < 100 and >= 500 recommendation.
    - Non-consecutive grid k=[1, 2, 4] computes BLRT only for k=2 with full
      diagnostic columns, leaving k=1 and k=4 as NaN.
    - Observed-data metrics and fitted models are identical between bootstrap=False and True.
    """
    assert LCA._LCA_DEFAULT_N_ITERATIONS == 100

    # Baseline bootstrap=False fit
    m_noboot = isa.RAPID.create(
        data=synthetic_df,
        model="lca",
        n_clusters=3,
        measurement_vars=symptom_vars,
        random_seed=42,
    )
    m_noboot.fit(bootstrap=False, param_grid={"n_clusters": [1, 2, 4]})

    # Explicit B=6 on non-consecutive grid
    m_b6 = isa.RAPID.create(
        data=synthetic_df,
        model="lca",
        n_clusters=3,
        measurement_vars=symptom_vars,
        random_seed=42,
    )
    with pytest.warns(UserWarning, match=r"n_iterations=6 is below 100.*500"):
        m_b6.fit(bootstrap=True, n_iterations=6, param_grid={"n_clusters": [1, 2, 4]})

    assert m_b6._effective_n_iterations == 6
    blrt_df = m_b6.lrt_results["blrt"]
    assert list(blrt_df["n_clusters"]) == [2]
    required_cols = {
        "n_clusters",
        "k_null",
        "lr_observed",
        "blrt_p_value",
        "n_bootstraps",
        "n_requested",
        "n_valid",
        "n_failed",
        "n_converged_null",
        "n_converged_alt",
        "n_negative_lr",
        "conv_rate_null",
        "conv_rate_alt",
    }
    assert required_cols.issubset(set(blrt_df.columns))
    assert int(blrt_df.loc[0, "n_requested"]) == 6

    g6 = m_b6.grid_results.set_index("n_clusters")
    gn = m_noboot.grid_results.set_index("n_clusters")
    assert np.isnan(g6.loc[1, "blrt_p_value"])
    assert np.isfinite(g6.loc[2, "blrt_p_value"])
    assert np.isnan(g6.loc[4, "blrt_p_value"])

    # Observed-data metrics must be strictly invariant between bootstrap=False and True
    for col in ("LL", "AIC", "BIC", "CAIC", "SABIC", "entropy", "relative_entropy", "ave_pp_min"):
        s_a = g6[col].dropna()
        s_b = gn[col].dropna()
        assert np.allclose(s_a.values, s_b.values, rtol=1e-12, atol=1e-12)

    # Observed fitted model parameters must be untouched by bootstrap
    for k in (1, 2, 4):
        assert np.allclose(
            m_b6.model_objects[k].weights_,
            m_noboot.model_objects[k].weights_,
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.allclose(
            m_b6.model_objects[k]._mm.parameters["pis"],
            m_noboot.model_objects[k]._mm.parameters["pis"],
            rtol=1e-12,
            atol=1e-12,
        )


def test_lca_b20_warning_and_summary_decide_report_save(
    synthetic_df, symptom_vars, tmp_path: Path, monkeypatch, capsys
):
    """
    Verify explicit B=20 warning, convergence diagnostics in summary(),
    and frozen decide()/report()/save() behavior with corrected BLRT.
    """
    monkeypatch.chdir(tmp_path)
    model = isa.RAPID.create(
        data=synthetic_df,
        model="lca",
        n_clusters=2,
        measurement_vars=symptom_vars,
        outcome="severe",
        random_seed=42,
    )
    with pytest.warns(UserWarning, match=r"n_iterations=20 is below 100"):
        model.fit(bootstrap=True, n_iterations=20, param_grid={"n_clusters": [1, 2, 3]})

    assert model._effective_n_iterations == 20
    blrt_df = model.lrt_results["blrt"].set_index("n_clusters")
    assert list(blrt_df.index) == [2, 3]
    # At B=20 on synthetic 3-class data, both 1->2 and 2->3 should be small (near 1/21=0.0476)
    assert blrt_df.loc[2, "blrt_p_value"] <= 0.10
    assert blrt_df.loc[3, "blrt_p_value"] <= 0.10

    model.summary(plots=[])
    out = capsys.readouterr().out
    assert "blrt_p_value" in out
    assert "BLRT valid replicates" in out

    # Frozen decide() / report() / save() behavior (selected_k=3 vs reference_k=2)
    model.decide(selected=True, k=3, reason="Phase 3B.1 verification")
    sol = model._resolve_report_solution()
    assert sol["k"] == 3
    assert sol["ref_k"] == 2
    assert sol["is_selected"] is True

    model.report(format=["csv", "pdf", "png"])
    model.save()

    grid_csvs = list(tmp_path.glob("*_grid_results.csv"))
    pdfs = list(tmp_path.glob("RAPID_report_*.pdf"))
    saved = list(tmp_path.glob("*.rapid"))
    assert len(grid_csvs) == 1
    assert len(pdfs) == 1 and pdfs[0].stat().st_size > 1000
    assert len(saved) == 1

    exported_grid = pd.read_csv(grid_csvs[0]).set_index("n_clusters")
    assert np.isclose(exported_grid.loc[2, "blrt_p_value"], blrt_df.loc[2, "blrt_p_value"], rtol=1e-10)
    assert np.isclose(exported_grid.loc[3, "blrt_p_value"], blrt_df.loc[3, "blrt_p_value"], rtol=1e-10)


# ============================================================================
# 5. INFERENTIAL B=100 BENCHMARKS (TRUE K=3 AND TRUE K=1 NULL)
# ============================================================================

class TestBLRTInferentialB100:
    """
    Inferential-scale (B=100) BLRT verification on controlled synthetic benchmarks.
    Note: Single synthetic datasets validate directional behavior of the BLRT
    estimator on known structures and do not by themselves establish universal
    Type I error calibration or statistical power across all parameter regimes.
    """

    def test_blrt_b100_synthetic_true_k3_recovers_structure(self, synthetic_df, symptom_vars):
        """On the controlled 3-class synthetic dataset (B=100), BLRT separates K=3 from K=1,2 and retains K=3 over K=4."""
        model = isa.RAPID.create(
            data=synthetic_df,
            model="lca",
            n_clusters=3,
            measurement_vars=symptom_vars,
            random_seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(bootstrap=True, n_iterations=100, param_grid={"n_clusters": [1, 2, 3, 4]})

        blrt_df = model.lrt_results["blrt"].set_index("n_clusters")
        grid = model.grid_results.set_index("n_clusters")

        for k in (2, 3, 4):
            assert int(blrt_df.loc[k, "n_requested"]) == 100
            assert int(blrt_df.loc[k, "n_valid"]) >= 90
            assert np.isclose(grid.loc[k, "blrt_p_value"], blrt_df.loc[k, "blrt_p_value"], rtol=1e-12)

        assert grid.loc[2, "blrt_p_value"] < 0.05
        assert grid.loc[3, "blrt_p_value"] < 0.05
        assert grid.loc[4, "blrt_p_value"] > 0.10

    def test_blrt_b100_synthetic_true_k1_null_retains_h0(self, symptom_vars):
        """On an independent-item true K=1 synthetic dataset (B=100), BLRT retains H0: K=1 over K=2."""
        df_null = _generate_null_k1_data(n_samples=150, n_vars=len(symptom_vars), seed=777)
        model = isa.RAPID.create(
            data=df_null,
            model="lca",
            n_clusters=2,
            measurement_vars=symptom_vars,
            random_seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(bootstrap=True, n_iterations=100, param_grid={"n_clusters": [1, 2]})

        blrt_df = model.lrt_results["blrt"].set_index("n_clusters")
        assert int(blrt_df.loc[2, "n_requested"]) == 100
        assert int(blrt_df.loc[2, "n_valid"]) >= 90
        assert blrt_df.loc[2, "blrt_p_value"] > 0.10


# ============================================================================
# 6. M1 API CONTRACT: n_iterations DEFAULT vs EXPLICIT OVERRIDE (INCL. 1000)
# ============================================================================

def _stub_lca_lrt_result(n_bootstraps: int) -> dict:
    """Minimal valid lrt_results stub for fast M1 dispatch-boundary spying."""
    blrt_df = pd.DataFrame([{
        "n_clusters": 2,
        "k_null": 1,
        "lr_observed": 100.0,
        "blrt_p_value": 1.0 / (n_bootstraps + 1),
        "n_bootstraps": n_bootstraps,
        "n_requested": n_bootstraps,
        "n_valid": n_bootstraps,
        "n_failed": 0,
        "n_converged_null": n_bootstraps,
        "n_converged_alt": n_bootstraps,
        "n_negative_lr": 0,
        "conv_rate_null": 1.0,
        "conv_rate_alt": 1.0,
    }])
    stats_df = pd.DataFrame([
        {"n_clusters": 1, "rep": 0, "converged": True},
        {"n_clusters": 2, "rep": 0, "converged": True},
    ])
    ci_df = pd.DataFrame([
        {"metric": "BIC", "theta_hat": 2200.0, "z0": 0.0, "ci_low": 2150.0, "ci_high": 2250.0, "n_clusters": 1},
        {"metric": "BIC", "theta_hat": 2120.0, "z0": 0.0, "ci_low": 2070.0, "ci_high": 2170.0, "n_clusters": 2},
    ])
    return {
        "nested": None,
        "blrt": blrt_df,
        "ci_bootstrap": ci_df,
        "bootstrap_stats": stats_df,
        "selection_rate": None,
    }


def test_m1_lca_n_iterations_omitted_vs_explicit_including_1000(
    synthetic_df, symptom_vars, monkeypatch
):
    """
    Verify M1 API contract for LCA via dispatch-boundary spying (no full B=1000 EM run):
    - Omitted n_iterations resolves to B=100 with LCA-default warning.
    - Explicit B=20 resolves to B=20 with low-B warning.
    - Explicit B=100, B=500, and B=1000 are preserved verbatim (never reduced to 100).
    - bootstrap=False preserves previous behavior (n_iterations=None in model_info, no bootstrap dispatch).
    """
    lrt_calls = []
    val_boot_calls = []
    orig_val_boot = LCA._validate_bootstrap

    def _spy_run_lrt(self, k_values, n_bootstraps=100):
        lrt_calls.append(n_bootstraps)
        return _stub_lca_lrt_result(n_bootstraps)

    def _spy_val_boot(self, n_iterations=1000):
        val_boot_calls.append(n_iterations)
        return orig_val_boot(self, n_iterations)

    monkeypatch.setattr(LCA, "_run_lrt", _spy_run_lrt)
    monkeypatch.setattr(LCA, "_validate_bootstrap", _spy_val_boot)

    # 1. Omitted n_iterations -> default B=100 + LCA-default warning
    m_def = isa.RAPID.create(
        data=synthetic_df, model="lca", n_clusters=2,
        measurement_vars=symptom_vars, random_seed=42,
    )
    with pytest.warns(UserWarning, match=r"Using n_iterations=100 for bootstrap"):
        m_def.fit(bootstrap=True, param_grid={"n_clusters": [1, 2]})

    assert lrt_calls[-1] == 100
    assert val_boot_calls[-1] == 100
    assert type(lrt_calls[-1]) is int
    assert m_def._n_iterations == 100
    assert m_def._effective_n_iterations == 100
    assert m_def.model_info["parameters"]["n_iterations"] == 100
    assert m_def.bootstrap_results["n_bootstraps"] == 100

    # 2. Explicit B=20 -> B=20 + low-B warning
    m_20 = isa.RAPID.create(
        data=synthetic_df, model="lca", n_clusters=2,
        measurement_vars=symptom_vars, random_seed=42,
    )
    with pytest.warns(UserWarning, match=r"n_iterations=20 is below 100"):
        m_20.fit(bootstrap=True, n_iterations=20, param_grid={"n_clusters": [1, 2]})

    assert lrt_calls[-1] == 20
    assert val_boot_calls[-1] == 20
    assert m_20._n_iterations == 20
    assert m_20._effective_n_iterations == 20
    assert m_20.model_info["parameters"]["n_iterations"] == 20
    assert m_20.bootstrap_results["n_bootstraps"] == 20

    # 3. Explicit B=100, B=500, and B=1000 -> all preserved verbatim without override or low-B warning
    for explicit_b in (100, 500, 1000):
        m_exp = isa.RAPID.create(
            data=synthetic_df, model="lca", n_clusters=2,
            measurement_vars=symptom_vars, random_seed=42,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m_exp.fit(
                bootstrap=True,
                n_iterations=explicit_b,
                param_grid={"n_clusters": [1, 2]},
            )

        warn_msgs = [str(w.message) for w in caught]
        assert not any("Using n_iterations=" in msg for msg in warn_msgs), (
            f"Explicit n_iterations={explicit_b} should not trigger default-override warning"
        )
        assert not any("is below 100" in msg for msg in warn_msgs), (
            f"Explicit n_iterations={explicit_b} should not trigger low-B warning"
        )
        assert lrt_calls[-1] == explicit_b
        assert val_boot_calls[-1] == explicit_b
        assert m_exp._n_iterations == explicit_b
        assert m_exp._effective_n_iterations == explicit_b
        assert m_exp.model_info["parameters"]["n_iterations"] == explicit_b
        assert m_exp.bootstrap_results["n_bootstraps"] == explicit_b

    # 4. bootstrap=False -> previous behavior unchanged, neither bootstrap path invoked
    n_lrt_before = len(lrt_calls)
    n_val_before = len(val_boot_calls)
    m_noboot = isa.RAPID.create(
        data=synthetic_df, model="lca", n_clusters=2,
        measurement_vars=symptom_vars, random_seed=42,
    )
    m_noboot.fit(bootstrap=False, param_grid={"n_clusters": [1, 2]})
    assert len(lrt_calls) == n_lrt_before
    assert len(val_boot_calls) == n_val_before
    assert m_noboot._effective_n_iterations is None
    assert m_noboot.model_info["parameters"]["n_iterations"] is None


def test_m1_lca_fit_positional_n_iterations_and_validation(
    synthetic_df, symptom_vars, monkeypatch
):
    """
    Verify positional argument compatibility for RAPID.fit(..., n_iterations)
    and validation rejecting invalid n_iterations values.
    """
    lrt_calls = []

    def _spy_run_lrt(self, k_values, n_bootstraps=100):
        lrt_calls.append(n_bootstraps)
        return _stub_lca_lrt_result(n_bootstraps)

    monkeypatch.setattr(LCA, "_run_lrt", _spy_run_lrt)

    # Positional call matching RAPID.fit signature up to n_iterations (arg 12):
    # (metrics, cross_validation, k_folds, repetitions, calibration, assumptions,
    #  train_test, test_size, grid_search, param_grid, selection_metric,
    #  bootstrap, bootstrap_type, n_iterations)
    m_pos = isa.RAPID.create(
        data=synthetic_df, model="lca", n_clusters=2,
        measurement_vars=symptom_vars, random_seed=42,
    )
    m_pos.fit(
        None, False, 5, 1, False, None,
        False, None, False, {"n_clusters": [1, 2]}, "auto",
        True, "auto", 1000,
    )
    assert lrt_calls[-1] == 1000
    assert m_pos._n_iterations == 1000
    assert m_pos._effective_n_iterations == 1000
    assert m_pos.bootstrap_results["n_bootstraps"] == 1000

    # Invalid explicit values rejected cleanly
    for bad_n in (0, -10, True, 12.5):
        m_bad = isa.RAPID.create(
            data=synthetic_df, model="lca", n_clusters=2,
            measurement_vars=symptom_vars, random_seed=42,
        )
        with pytest.raises(ValueError, match="n_iterations"):
            m_bad.fit(bootstrap=True, n_iterations=bad_n, param_grid={"n_clusters": [1, 2]})


def test_m1_non_lca_default_n_iterations_remains_1000(monkeypatch):
    """
    Verify non-LCA model families (Logistic and Survival) still default to
    integer n_iterations=1000 when omitted, preserve explicit overrides,
    and never receive None in _validate_bootstrap().
    """
    from isaric.modeling.regression import LogisticRegression
    from isaric.modeling.survival import Survival

    rng = np.random.default_rng(42)
    n = 80
    df_log = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.integers(0, 2, size=n),
    })
    prob = 1.0 / (1.0 + np.exp(-(0.8 * df_log["x1"] - 0.5 * df_log["x2"])))
    df_log["y"] = rng.binomial(1, prob)

    df_surv = pd.DataFrame({
        "time": rng.exponential(scale=10.0, size=n) + 0.5,
        "event": rng.binomial(1, 0.7, size=n),
        "x1": rng.normal(size=n),
        "x2": rng.integers(0, 2, size=n),
    })

    seen_log = []
    seen_surv = []

    def _spy_log_boot(self, n_iterations=1000):
        assert type(n_iterations) is int
        seen_log.append(n_iterations)
        return {"n_iterations": n_iterations}

    def _spy_surv_boot(self, n_iterations=1000):
        assert type(n_iterations) is int
        seen_surv.append(n_iterations)
        return {"n_iterations": n_iterations}

    monkeypatch.setattr(LogisticRegression, "_validate_bootstrap", _spy_log_boot)
    monkeypatch.setattr(Survival, "_validate_bootstrap", _spy_surv_boot)

    # Logistic: omitted -> 1000, explicit -> 25, bootstrap=False -> not called
    m_log_def = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log_def.fit(bootstrap=True)
    assert seen_log == [1000]
    assert m_log_def._n_iterations == 1000

    m_log_exp = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log_exp.fit(bootstrap=True, n_iterations=25)
    assert seen_log == [1000, 25]
    assert m_log_exp._n_iterations == 25

    m_log_nb = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log_nb.fit(bootstrap=False)
    assert seen_log == [1000, 25]
    assert m_log_nb._n_iterations == 1000

    # Survival: omitted -> 1000, explicit -> 30, bootstrap=False -> not called
    m_surv_def = isa.RAPID.create(
        data=df_surv, model="survival", duration_var="time", event_var="event",
        independent_vars=["x1", "x2"], group_var=None,
    )
    m_surv_def.fit(bootstrap=True)
    assert seen_surv == [1000]
    assert m_surv_def._n_iterations == 1000

    m_surv_exp = isa.RAPID.create(
        data=df_surv, model="survival", duration_var="time", event_var="event",
        independent_vars=["x1", "x2"], group_var=None,
    )
    m_surv_exp.fit(bootstrap=True, n_iterations=30)
    assert seen_surv == [1000, 30]
    assert m_surv_exp._n_iterations == 30

    m_surv_nb = isa.RAPID.create(
        data=df_surv, model="survival", duration_var="time", event_var="event",
        independent_vars=["x1", "x2"], group_var=None,
    )
    m_surv_nb.fit(bootstrap=False)
    assert seen_surv == [1000, 30]
    assert m_surv_nb._n_iterations == 1000

