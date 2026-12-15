"""
Phase 3B.2 Scientific Regression Tests: LCA Percentile Bootstrap Confidence Intervals.

Validates the scientifically corrected percentile bootstrap interval methodology
in `bootstrap_ci_stepmix()`, replicate validity & operational-quality safeguards
(H1), clean-clone / CI portability without gitignored artifacts (H2), dynamic
confidence-level & accurate plot terminology (M1), posterior-column permutation
invariance (M2), strict preservation of Phase 3B.1 BLRT, and cross-family
stability (Logistic, Survival, Brier/IPCW).
"""

import copy
import json
import warnings
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from matplotlib.collections import PolyCollection
from stepmix.stepmix import StepMix

import isaric as isa
from isaric.modelevaluation.gridsearch import (
    _clone_stepmix_for_bootstrap,
    _derive_seed_int,
    _make_seed_sequence,
    _sample_from_stepmix,
    bootstrap_ci_stepmix,
    bootstrap_lrt_stepmix,
    bootstrap_stepmix,
)
from isaric.visualization.lineplots import (
    bootstrap_ci_plot,
    bootstrap_metrics_ci_plot,
    bootstrap_metrics_entropy_plot,
    bootstrap_metrics_ic_plot,
)
from tests.lca.synthetic_data import LCA_SYMPTOM_VARS, generate_synthetic_lca_data


# ============================================================================
# COMMITTED DETERMINISTIC SYNTHETIC-ONLY REFERENCE CONSTANTS (H2 PORTABILITY)
# No clinical or row-level data; enables full verification on clean Git clones
# without gitignored artifacts/.
# ============================================================================

# Synthetic N=150, seed=42, k=[1, 2, 3, 4], n_init=5, max_iter=500 (c2b15e1 baseline)
_SYNTHETIC_OBSERVED_REF = {
    1: {
        "LL": -1074.9782154089057,
        "AIC": 2175.9564308178115,
        "BIC": 2215.094689641063,
        "CAIC": 2228.094689641063,
        "SABIC": 2239.090436617541,
        "entropy": 1.498801083243961e-13,
        "relative_entropy": np.nan,
    },
    2: {
        "LL": -993.6788134901514,
        "AIC": 2041.3576269803027,
        "BIC": 2122.644779920902,
        "CAIC": 2149.644779920902,
        "SABIC": 2172.4821005643566,
        "entropy": 23.382242125516193,
        "relative_entropy": 0.7751103682710185,
    },
    3: {
        "LL": -958.6497625578796,
        "AIC": 1999.2995251157593,
        "BIC": 2122.735572173706,
        "CAIC": 2163.735572173706,
        "SABIC": 2198.4144664841374,
        "entropy": 27.211433358632885,
        "relative_entropy": 0.8348739062948686,
    },
    4: {
        "LL": -949.3402471770594,
        "AIC": 2008.6804943541188,
        "BIC": 2174.2654355294126,
        "CAIC": 2229.2654355294126,
        "SABIC": 2275.785903506821,
        "entropy": 40.65366172708484,
        "relative_entropy": 0.8044972127745241,
    },
}

# Committed Phase 3B.1 (HEAD 1c31e9c) deterministic synthetic BLRT reference
_PHASE3B1_SYNTHETIC_BLRT_REF = {
    6: [
        {
            "n_clusters": 2,
            "lr_observed": 162.59880383750874,
            "blrt_p_value": 1.0 / 7.0,
            "n_valid": 6,
            "n_failed": 0,
            "n_converged_null": 6,
            "n_converged_alt": 6,
            "n_negative_lr": 0,
        },
        {
            "n_clusters": 3,
            "lr_observed": 70.05810186454346,
            "blrt_p_value": 1.0 / 7.0,
            "n_valid": 6,
            "n_failed": 0,
            "n_converged_null": 6,
            "n_converged_alt": 6,
            "n_negative_lr": 0,
        },
        {
            "n_clusters": 4,
            "lr_observed": 18.619030761640488,
            "blrt_p_value": 1.0,
            "n_valid": 6,
            "n_failed": 0,
            "n_converged_null": 6,
            "n_converged_alt": 6,
            "n_negative_lr": 0,
        },
    ],
    20: [
        {
            "n_clusters": 2,
            "lr_observed": 162.59880383750874,
            "blrt_p_value": 1.0 / 21.0,
            "n_valid": 20,
            "n_failed": 0,
            "n_converged_null": 20,
            "n_converged_alt": 20,
            "n_negative_lr": 0,
        },
        {
            "n_clusters": 3,
            "lr_observed": 70.05810186454346,
            "blrt_p_value": 1.0 / 21.0,
            "n_valid": 20,
            "n_failed": 0,
            "n_converged_null": 20,
            "n_converged_alt": 20,
            "n_negative_lr": 0,
        },
        {
            "n_clusters": 4,
            "lr_observed": 18.619030761640488,
            "blrt_p_value": 19.0 / 21.0,
            "n_valid": 20,
            "n_failed": 0,
            "n_converged_null": 20,
            "n_converged_alt": 20,
            "n_negative_lr": 0,
        },
    ],
}


def _fit_stepmix(
    X: np.ndarray,
    k: int,
    n_init: int = 5,
    max_iter: int = 500,
    seed: int = 42,
) -> StepMix:
    model = StepMix(
        n_components=k,
        measurement="bernoulli",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,
        verbose=0,
        progress_bar=0,
    )
    model.fit(X)
    return model


def _manual_type7_quantile(values: np.ndarray, q: float) -> float:
    """Independent pure-NumPy Hyndman & Fan Type 7 linear quantile reference."""
    arr = np.sort(np.asarray(values, dtype=float))
    n = len(arr)
    assert n >= 1
    h = q * (n - 1)
    lo = int(np.floor(h))
    hi = int(np.ceil(h))
    frac = h - lo
    return float(arr[lo] + frac * (arr[hi] - arr[lo]))


def _rng_state_signature(rng: np.random.RandomState):
    st = rng.get_state()
    return (st[0], tuple(st[1].tolist()), st[2], st[3], st[4])


def _generate_null_k1_data(
    n_samples: int = 150, n_vars: int = 13, seed: int = 777
) -> pd.DataFrame:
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
# 1 & 2. INDEPENDENT PURE-NUMPY REFERENCE & 95% QUANTILE POSITIONS
# ============================================================================


def test_percentile_ci_matches_independent_pure_numpy_reference(
    synthetic_df, symptom_vars
):
    """
    Verify bootstrap_ci_stepmix matches both np.quantile(..., method='linear')
    and a manual Hyndman & Fan Type 7 implementation across all LCA metrics
    and configurable alpha levels (0.05, 0.10, 0.20).
    """
    X = synthetic_df[symptom_vars].values
    m3 = _fit_stepmix(X, k=3, n_init=5, seed=42)
    stats = bootstrap_stepmix(
        m3, X, n_bootstrap=15, parametric=True, random_state=42
    )

    for alpha in (0.05, 0.10, 0.20):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ci_df = bootstrap_ci_stepmix(m3, stats, X, alpha=alpha)
        assert not ci_df.empty
        assert (ci_df["ci_method"] == "percentile").all()
        assert (ci_df["quantile_method"] == "linear").all()
        assert (ci_df["alpha"] == alpha).all()
        assert ci_df["z0"].isna().all()
        assert ci_df["ci_defined"].all()

        conv_stats = stats[stats["converged"].astype(bool)]
        for _, row in ci_df.iterrows():
            metric = row["metric"]
            vals = conv_stats[metric].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]

            ref_lo = _manual_type7_quantile(vals, alpha / 2.0)
            ref_hi = _manual_type7_quantile(vals, 1.0 - alpha / 2.0)
            np_lo = float(np.quantile(vals, alpha / 2.0, method="linear"))
            np_hi = float(np.quantile(vals, 1.0 - alpha / 2.0, method="linear"))

            assert np.isclose(row["ci_low"], ref_lo, rtol=0.0, atol=1e-12)
            assert np.isclose(row["ci_high"], ref_hi, rtol=0.0, atol=1e-12)
            assert np.isclose(row["ci_low"], np_lo, rtol=0.0, atol=1e-12)
            assert np.isclose(row["ci_high"], np_hi, rtol=0.0, atol=1e-12)


def test_percentile_ci_exact_95_quantile_positions_and_validation(
    synthetic_df, symptom_vars
):
    """
    Verify exact 2.5th and 97.5th quantile positions on controlled bootstrap
    arrays (B=41 exact integer order positions and B=100 interpolated positions),
    plus strict validation of alpha, method, min_valid_rate, and min_valid_replicates.
    """
    X = synthetic_df[symptom_vars].values
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    denom = X.shape[0] * np.log(2)

    # B=41 -> h_low = 0.025 * 40 = 1.0, h_high = 0.975 * 40 = 39.0 (exact order stats)
    bic_41 = np.arange(1000.0, 1041.0, 1.0)
    ent_41 = np.linspace(10.0, 50.0, 41)
    stats_41 = pd.DataFrame({
        "BIC": bic_41,
        "AIC": bic_41 - 20.0,
        "SABIC": bic_41 + 10.0,
        "CAIC": bic_41 + 5.0,
        "entropy": ent_41,
        "relative_entropy": 1.0 - ent_41 / denom,
        "converged": np.ones(41, dtype=bool),
    })

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_41 = bootstrap_ci_stepmix(m2, stats_41, X, alpha=0.05)
    bic_row = ci_41[ci_41["metric"] == "BIC"].iloc[0]
    assert np.isclose(bic_row["ci_low"], 1001.0, atol=1e-12)
    assert np.isclose(bic_row["ci_high"], 1039.0, atol=1e-12)

    # B=100 -> h_low = 0.025 * 99 = 2.475, h_high = 0.975 * 99 = 96.525
    bic_100 = np.arange(0.0, 100.0, 1.0)
    stats_100 = pd.DataFrame({
        "BIC": bic_100,
        "converged": np.ones(100, dtype=bool),
    })
    ci_100 = bootstrap_ci_stepmix(m2, stats_100, X, metrics=["BIC"], alpha=0.05)
    row_100 = ci_100.iloc[0]
    assert np.isclose(row_100["ci_low"], 2.475, atol=1e-12)
    assert np.isclose(row_100["ci_high"], 96.525, atol=1e-12)
    assert row_100["ci_quality"] == "adequate_replication"

    # Input validation guards (including bool rejection and min_valid_rate bounds)
    with pytest.raises(ValueError, match="Unsupported LCA bootstrap CI method"):
        bootstrap_ci_stepmix(m2, stats_100, X, method="bias_corrected")
    for bad_alpha in (0.0, 1.0, -0.1, np.nan, True, False):
        with pytest.raises(ValueError, match="alpha"):
            bootstrap_ci_stepmix(m2, stats_100, X, alpha=bad_alpha)
    for bad_rate in (0.0, -0.5, 1.01, np.nan, np.inf, True, False):
        with pytest.raises(ValueError, match="min_valid_rate"):
            bootstrap_ci_stepmix(m2, stats_100, X, min_valid_rate=bad_rate)
    for bad_min in (0, 1, True, False):
        with pytest.raises(ValueError, match="min_valid_replicates"):
            bootstrap_ci_stepmix(m2, stats_100, X, min_valid_replicates=bad_min)


# ============================================================================
# 3, 4 & 5. NONCONSTANT NONZERO-WIDTH, GENUINE CONSTANT ZERO-WIDTH, EXTREME SKEW
# ============================================================================


def test_nonconstant_samples_never_collapse_and_never_truncate_to_theta_hat(
    synthetic_df, symptom_vars
):
    """
    When theta_hat lies completely outside [min(theta_star), max(theta_star)],
    the percentile interval must preserve nonzero width AND never artificially
    widen or truncate to enclose theta_hat.
    """
    X = synthetic_df[symptom_vars].values
    m3 = _fit_stepmix(X, k=3, n_init=5, seed=42)
    obs_bic = float(m3.bic(X))

    boot_below = np.linspace(obs_bic - 120.0, obs_bic - 20.0, 20)
    stats_below = pd.DataFrame({"BIC": boot_below, "converged": True})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_below = bootstrap_ci_stepmix(m3, stats_below, X, metrics=["BIC"])
    row = ci_below.iloc[0]

    assert np.isclose(row["theta_hat"], obs_bic, atol=1e-12)
    assert row["ci_high"] > row["ci_low"] + 80.0
    assert row["ci_high"] < obs_bic, "Must NOT artificially widen to enclose theta_hat"
    assert np.isclose(row["ci_low"], np.quantile(boot_below, 0.025, method="linear"))
    assert np.isclose(row["ci_high"], np.quantile(boot_below, 0.975, method="linear"))

    boot_above = np.linspace(obs_bic + 15.0, obs_bic + 115.0, 20)
    stats_above = pd.DataFrame({"BIC": boot_above, "converged": True})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_above = bootstrap_ci_stepmix(m3, stats_above, X, metrics=["BIC"])
    row_a = ci_above.iloc[0]

    assert row_a["ci_high"] > row_a["ci_low"] + 80.0
    assert row_a["ci_low"] > obs_bic, "Must NOT artificially truncate to enclose theta_hat"


def test_genuine_constant_distribution_yields_exact_zero_width(
    synthetic_df, symptom_vars
):
    """
    Genuinely degenerate constant bootstrap distributions (both synthetic and
    real k=1 StepMix entropy at its numerical floor) must yield ci_low == ci_high
    with NO artificial epsilon padding.
    """
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    stats_k1 = bootstrap_stepmix(m1, X, n_bootstrap=10, parametric=True, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_k1 = bootstrap_ci_stepmix(m1, stats_k1, X)

    ent_row = ci_k1[ci_k1["metric"] == "entropy"].iloc[0]
    expected_floor = float(m1.entropy(X))
    assert expected_floor > 0.0 and expected_floor < 1e-10
    assert ent_row["ci_low"] == ent_row["ci_high"] == expected_floor
    assert ent_row["ci_defined"]

    const_val = 2150.123456789
    stats_const = pd.DataFrame({"BIC": np.full(12, const_val), "converged": True})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_const = bootstrap_ci_stepmix(m1, stats_const, X, metrics=["BIC"])
    assert ci_const.iloc[0]["ci_low"] == const_val
    assert ci_const.iloc[0]["ci_high"] == const_val


def test_extreme_skew_and_boundary_saturation_stability(synthetic_df, symptom_vars):
    """
    Under extreme skew and boundary saturation, percentile quantiles remain
    finite, monotone, and exact without z0 clipping.
    """
    X = synthetic_df[symptom_vars].values
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    denom = X.shape[0] * np.log(2)

    rng = np.random.default_rng(12345)
    skew_ent = np.clip(rng.lognormal(mean=1.0, sigma=1.5, size=50), 1e-13, denom * 0.99)
    skew_rel = 1.0 - skew_ent / denom

    stats_skew = pd.DataFrame({
        "entropy": skew_ent,
        "relative_entropy": skew_rel,
        "converged": True,
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_skew = bootstrap_ci_stepmix(
            m2, stats_skew, X, metrics=["entropy", "relative_entropy"]
        )
    e_row = ci_skew[ci_skew["metric"] == "entropy"].iloc[0]
    r_row = ci_skew[ci_skew["metric"] == "relative_entropy"].iloc[0]

    assert np.isfinite(e_row["ci_low"]) and np.isfinite(e_row["ci_high"])
    assert e_row["ci_low"] < e_row["ci_high"]
    assert 0.0 <= r_row["ci_low"] < r_row["ci_high"] <= 1.0
    assert np.isnan(e_row["z0"]) and np.isnan(r_row["z0"])
    assert np.isclose(r_row["ci_low"], 1.0 - e_row["ci_high"] / denom, atol=1e-12)
    assert np.isclose(r_row["ci_high"], 1.0 - e_row["ci_low"] / denom, atol=1e-12)


# ============================================================================
# 6, 7 & 8. ENTROPY / RELATIVE-ENTROPY AFFINE SYMMETRY, BOUNDS, AND k=1
# ============================================================================


def test_entropy_relative_entropy_affine_symmetry_and_joint_replicate_consistency(
    synthetic_df, symptom_vars
):
    """
    Verify exact decreasing-affine CI symmetry:
        CI_low(R)  = 1 - CI_high(E) / (N * log(k))
        CI_high(R) = 1 - CI_low(E)  / (N * log(k))
    across k=2, 3, 4 on real StepMix bootstrap outputs AND verify synchronized
    validity masks when one column contains NaN/Inf.
    """
    X = synthetic_df[symptom_vars].values
    N = X.shape[0]

    for k in (2, 3, 4):
        mk = _fit_stepmix(X, k=k, n_init=5, seed=42)
        stats_k = bootstrap_stepmix(mk, X, n_bootstrap=12, parametric=True, random_state=42 + k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ci_k = bootstrap_ci_stepmix(mk, stats_k, X)

        e_row = ci_k[ci_k["metric"] == "entropy"].iloc[0]
        r_row = ci_k[ci_k["metric"] == "relative_entropy"].iloc[0]
        denom = N * np.log(k)

        assert np.isclose(r_row["theta_hat"], 1.0 - e_row["theta_hat"] / denom, atol=1e-12)
        assert np.isclose(r_row["ci_low"], 1.0 - e_row["ci_high"] / denom, atol=1e-12)
        assert np.isclose(r_row["ci_high"], 1.0 - e_row["ci_low"] / denom, atol=1e-12)
        assert 0.0 <= r_row["theta_hat"] <= 1.0
        assert 0.0 <= r_row["ci_low"] <= r_row["ci_high"] <= 1.0
        assert e_row["ci_high"] > e_row["ci_low"]
        assert r_row["ci_high"] > r_row["ci_low"]
        assert e_row["n_valid"] == r_row["n_valid"]
        assert e_row["n_non_finite"] == r_row["n_non_finite"]
        assert np.isclose(e_row["valid_rate"], r_row["valid_rate"])

    # Joint replicate filtering test: inject NaN in entropy[0] and Inf in relative_entropy[1]
    m3 = _fit_stepmix(X, k=3, n_init=3, seed=42)
    denom3 = N * np.log(3)
    e_vals = np.linspace(15.0, 45.0, 10)
    r_vals = 1.0 - e_vals / denom3
    e_vals[0] = np.nan
    r_vals[1] = np.inf
    stats_partial = pd.DataFrame({
        "entropy": e_vals,
        "relative_entropy": r_vals,
        "converged": True,
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci_joint = bootstrap_ci_stepmix(
            m3, stats_partial, X, metrics=["entropy", "relative_entropy"]
        )
    e_j = ci_joint[ci_joint["metric"] == "entropy"].iloc[0]
    r_j = ci_joint[ci_joint["metric"] == "relative_entropy"].iloc[0]
    assert e_j["n_valid"] == 8 and r_j["n_valid"] == 8
    assert e_j["n_non_finite"] == 2 and r_j["n_non_finite"] == 2
    assert np.isclose(e_j["valid_rate"], 0.80) and np.isclose(r_j["valid_rate"], 0.80)
    assert e_j["ci_defined"] and r_j["ci_defined"]
    assert np.isclose(r_j["ci_low"], 1.0 - e_j["ci_high"] / denom3, atol=1e-12)
    assert np.isclose(r_j["ci_high"], 1.0 - e_j["ci_low"] / denom3, atol=1e-12)
    assert any("non-finite" in str(w.message).lower() for w in caught)


def test_k1_relative_entropy_undefined(synthetic_df, symptom_vars):
    """For k=1, relative_entropy is structurally undefined/NaN and omitted from CI table."""
    X = synthetic_df[symptom_vars].values
    m1 = _fit_stepmix(X, k=1, n_init=3, seed=42)
    stats_1 = bootstrap_stepmix(m1, X, n_bootstrap=8, parametric=True, random_state=42)

    assert stats_1["relative_entropy"].isna().all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_1 = bootstrap_ci_stepmix(m1, stats_1, X)
    assert set(ci_1["metric"]) == {"BIC", "AIC", "SABIC", "CAIC", "entropy"}
    assert "relative_entropy" not in set(ci_1["metric"])

    ci_1_rel = bootstrap_ci_stepmix(m1, stats_1, X, metrics=["relative_entropy"])
    assert ci_1_rel.empty


# ============================================================================
# 9 (M2). STRENGTHENED CLASS-LABEL PERMUTATION INVARIANCE
# ============================================================================


def test_class_label_permutation_invariance_posterior_replicates_and_distribution(
    synthetic_df, symptom_vars
):
    """
    Strengthened M2 label-switching invariance test:
    1. Permuting class parameters on a fitted k=3 StepMix model preserves exact
       observed theta_hat for BIC, AIC, CAIC, SABIC, entropy, relative_entropy.
    2. For each real bootstrap replicate refit, independently permuting the
       posterior class-probability columns (simulating arbitrary per-replicate
       EM label switching) and recomputing entropy and relative_entropy from the
       permuted posteriors produces bit-consistent replicate statistics, exact
       percentile quantiles, and identical CI bounds (atol=1e-12).
    3. Running full bootstrap_stepmix() on the permuted model yields a
       statistically compatible distribution (noting that StepMix's ordered
       multinomial draw changes individual replicate RNG realizations while the
       underlying parametric mixture distribution is permutation-invariant).
    """
    X = synthetic_df[symptom_vars].values
    N = X.shape[0]
    k = 3
    denom = N * np.log(k)
    m3 = _fit_stepmix(X, k=k, n_init=5, seed=42)

    # 1. Observed theta_hat invariance under class permutation
    m3_perm = copy.deepcopy(m3)
    perm = np.array([2, 0, 1])
    m3_perm.weights_ = m3.weights_[perm].copy()
    if isinstance(m3_perm._mm.parameters, dict):
        for key, val in m3_perm._mm.parameters.items():
            if isinstance(val, np.ndarray) and val.shape[0] == k:
                m3_perm._mm.parameters[key] = val[perm].copy()
    elif isinstance(m3_perm._mm.parameters, np.ndarray) and m3_perm._mm.parameters.shape[0] == k:
        m3_perm._mm.parameters = m3._mm.parameters[perm].copy()

    assert np.isclose(m3.bic(X), m3_perm.bic(X), atol=1e-10)
    assert np.isclose(m3.aic(X), m3_perm.aic(X), atol=1e-10)
    assert np.isclose(m3.entropy(X), m3_perm.entropy(X), atol=1e-10)
    assert np.isclose(m3.relative_entropy(X), m3_perm.relative_entropy(X), atol=1e-10)

    # 2. Per-replicate posterior-column permutation + independent recomputation
    n_boot = 12
    master_ss = _make_seed_sequence(42)
    rep_seeds = master_ss.spawn(n_boot)
    perm_rng = np.random.default_rng(999)

    ent_orig, rel_orig = [], []
    ent_perm, rel_perm = [], []
    conv_flags = []

    for rep in range(n_boot):
        s_data, s_fit = rep_seeds[rep].spawn(2)
        X_rep, _, _ = _sample_from_stepmix(m3, N, s_data)
        est_rep = _clone_stepmix_for_bootstrap(m3, fit_seed=_derive_seed_int(s_fit))
        est_rep.fit(X_rep)

        resp = est_rep.predict_proba_class(X_rep)
        assert resp.shape == (N, k)
        col_perm = perm_rng.permutation(k)
        resp_perm = resp[:, col_perm]

        e_o = float(est_rep.entropy(X_rep))
        r_o = float(1.0 - e_o / denom)

        resp_clip = np.clip(resp_perm, 1e-15, 1.0 - 1e-15)
        e_p = float(-np.sum(resp_clip * np.log(resp_clip)))
        r_p = float(1.0 - e_p / denom)

        assert np.isclose(e_o, e_p, atol=1e-12)
        assert np.isclose(r_o, r_p, atol=1e-12)

        ent_orig.append(e_o)
        rel_orig.append(r_o)
        ent_perm.append(e_p)
        rel_perm.append(r_p)
        conv_flags.append(bool(getattr(est_rep, "converged_", True)))

    df_orig = pd.DataFrame({
        "entropy": ent_orig,
        "relative_entropy": rel_orig,
        "converged": conv_flags,
    })
    df_perm = pd.DataFrame({
        "entropy": ent_perm,
        "relative_entropy": rel_perm,
        "converged": conv_flags,
    })

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_orig = bootstrap_ci_stepmix(m3, df_orig, X, metrics=["entropy", "relative_entropy"])
        ci_perm = bootstrap_ci_stepmix(m3_perm, df_perm, X, metrics=["entropy", "relative_entropy"])

    for col in ("theta_hat", "ci_low", "ci_high"):
        assert np.allclose(ci_orig[col].values, ci_perm[col].values, rtol=0.0, atol=1e-12)

    # 3. Full permuted-model bootstrap_stepmix distributional compatibility
    #    (different RNG draw ordering -> distributional equivalence, not bitwise identity)
    s_orig_dist = bootstrap_stepmix(m3, X, n_bootstrap=20, parametric=True, random_state=77)
    s_perm_dist = bootstrap_stepmix(m3_perm, X, n_bootstrap=20, parametric=True, random_state=77)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_d_orig = bootstrap_ci_stepmix(m3, s_orig_dist, X, metrics=["BIC", "entropy", "relative_entropy"])
        ci_d_perm = bootstrap_ci_stepmix(m3_perm, s_perm_dist, X, metrics=["BIC", "entropy", "relative_entropy"])

    for metric in ("BIC", "entropy", "relative_entropy"):
        r0 = ci_d_orig[ci_d_orig["metric"] == metric].iloc[0]
        r1 = ci_d_perm[ci_d_perm["metric"] == metric].iloc[0]
        assert r0["ci_defined"] and r1["ci_defined"]
        # Intervals from the same underlying mixture distribution must overlap substantially
        assert max(r0["ci_low"], r1["ci_low"]) < min(r0["ci_high"], r1["ci_high"])


# ============================================================================
# 10 (H1). MANDATORY REPLICATE-VALIDITY & QUALITY BOUNDARY SCENARIOS (1..10)
# ============================================================================


def test_h1_mandatory_replicate_validity_and_quality_scenarios(
    synthetic_df, symptom_vars, monkeypatch
):
    """
    Verify all 10 mandatory H1 boundary scenarios, proportional validity gate
    effective_min_valid = max(2, ceil(min_valid_rate * n_requested)), exact
    per-metric accounting without double-counting, and operational ci_quality labels.
    """
    X = synthetic_df[symptom_vars].values
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    rng = np.random.default_rng(42)

    def _make_stats(n_req, n_valid_bic, n_fail=0, n_nonconv=0, n_nonfin=0):
        n_succ = n_req - n_fail
        assert n_valid_bic + n_nonconv + n_nonfin == n_succ
        bic_vals = np.concatenate([
            rng.normal(2120.0, 20.0, size=n_valid_bic),
            np.full(n_nonfin, np.nan),
            rng.normal(2900.0, 50.0, size=n_nonconv),
        ])
        conv = np.concatenate([
            np.ones(n_valid_bic + n_nonfin, dtype=bool),
            np.zeros(n_nonconv, dtype=bool),
        ])
        st = pd.DataFrame({"BIC": bic_vals, "converged": conv})
        st.attrs["n_requested"] = n_req
        st.attrs["n_succeeded"] = n_succ
        st.attrs["n_failed"] = n_fail
        return st

    # Scenario 1: B=6, 5 valid -> CI defined; retains low-B AND selective-failure meaning
    st1 = _make_stats(6, 5, n_fail=0, n_nonconv=1)
    with warnings.catch_warnings(record=True) as w1:
        warnings.simplefilter("always")
        ci1 = bootstrap_ci_stepmix(m2, st1, X, metrics=["BIC"])
    r1 = ci1.iloc[0]
    assert r1["ci_defined"] and np.isfinite(r1["ci_low"]) and np.isfinite(r1["ci_high"])
    assert r1["n_requested"] == 6 and r1["n_valid"] == 5 and r1["n_non_converged"] == 1
    assert np.isclose(r1["valid_rate"], 5.0 / 6.0)
    assert r1["ci_quality"] == "low_b_and_selective_failure"
    assert any("low-b exploratory" in str(x.message).lower() for x in w1)
    assert any("selective-failure" in str(x.message).lower() for x in w1)

    # Scenario 2: B=20, 18 valid -> CI defined; low_b_exploratory (valid_rate = 0.90)
    st2 = _make_stats(20, 18, n_fail=0, n_nonconv=2)
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        ci2 = bootstrap_ci_stepmix(m2, st2, X, metrics=["BIC"])
    r2 = ci2.iloc[0]
    assert r2["ci_defined"] and np.isclose(r2["valid_rate"], 0.90)
    assert r2["ci_quality"] == "low_b_exploratory"
    assert any("low-b exploratory" in str(x.message).lower() for x in w2)

    # Scenario 3: B=100, 2 valid -> CI UNDEFINED; NaN bounds (never fake 2-point 95% CI)
    st3 = _make_stats(100, 2, n_fail=50, n_nonconv=48)
    with warnings.catch_warnings(record=True) as w3:
        warnings.simplefilter("always")
        ci3 = bootstrap_ci_stepmix(m2, st3, X, metrics=["BIC"])
    r3 = ci3.iloc[0]
    assert not r3["ci_defined"]
    assert np.isnan(r3["ci_low"]) and np.isnan(r3["ci_high"])
    assert r3["n_requested"] == 100 and r3["n_valid"] == 2
    assert r3["n_failed"] == 50 and r3["n_non_converged"] == 48 and r3["n_non_finite"] == 0
    assert np.isclose(r3["valid_rate"], 0.02)
    assert r3["ci_quality"] == "undefined"
    assert any("insufficient valid replicates" in str(x.message).lower() for x in w3)

    # Scenario 4: B=100, 70 valid -> CI defined with selective-failure caution warning
    st4 = _make_stats(100, 70, n_fail=10, n_nonconv=20)
    with warnings.catch_warnings(record=True) as w4:
        warnings.simplefilter("always")
        ci4 = bootstrap_ci_stepmix(m2, st4, X, metrics=["BIC"])
    r4 = ci4.iloc[0]
    assert r4["ci_defined"] and np.isfinite(r4["ci_low"]) and np.isfinite(r4["ci_high"])
    assert np.isclose(r4["valid_rate"], 0.70)
    assert r4["ci_quality"] == "caution_selective_failure"
    assert any("selective-failure" in str(x.message).lower() for x in w4)

    # Scenario 5: B=100, 100 valid -> CI defined; adequate_replication; zero warnings
    st5 = _make_stats(100, 100, n_fail=0, n_nonconv=0)
    with warnings.catch_warnings(record=True) as w5:
        warnings.simplefilter("always")
        ci5 = bootstrap_ci_stepmix(m2, st5, X, metrics=["BIC"])
    r5 = ci5.iloc[0]
    assert r5["ci_defined"] and np.isclose(r5["valid_rate"], 1.0)
    assert r5["ci_quality"] == "adequate_replication"
    assert len(w5) == 0

    # Scenario 6: B=100, 0 valid -> CI undefined
    st6 = _make_stats(100, 0, n_fail=100, n_nonconv=0)
    with warnings.catch_warnings(record=True) as w6:
        warnings.simplefilter("always")
        ci6 = bootstrap_ci_stepmix(m2, st6, X, metrics=["BIC"])
    r6 = ci6.iloc[0]
    assert not r6["ci_defined"] and np.isnan(r6["ci_low"]) and np.isnan(r6["ci_high"])
    assert r6["ci_quality"] == "undefined" and r6["n_valid"] == 0 and r6["valid_rate"] == 0.0
    assert any("insufficient valid replicates" in str(x.message).lower() for x in w6)

    # Scenario 7: B=1, 1 valid -> CI undefined (n_requested < 2)
    st7 = _make_stats(1, 1, n_fail=0, n_nonconv=0)
    with warnings.catch_warnings(record=True) as w7:
        warnings.simplefilter("always")
        ci7 = bootstrap_ci_stepmix(m2, st7, X, metrics=["BIC"])
    r7 = ci7.iloc[0]
    assert not r7["ci_defined"] and np.isnan(r7["ci_low"]) and np.isnan(r7["ci_high"])
    assert r7["ci_quality"] == "undefined" and r7["n_requested"] == 1 and r7["n_valid"] == 1
    assert any("insufficient valid replicates" in str(x.message).lower() for x in w7)

    # Scenario 8: B=6, 3 valid + 3 NaN/Inf (n_failed=0, n_non_converged=0) -> explicit non-finite warning
    st8 = pd.DataFrame({
        "BIC": [2100.0, 2110.0, 2120.0, np.nan, np.inf, -np.inf],
        "converged": [True] * 6,
    })
    with warnings.catch_warnings(record=True) as w8:
        warnings.simplefilter("always")
        ci8 = bootstrap_ci_stepmix(m2, st8, X, metrics=["BIC"])
    r8 = ci8.iloc[0]
    assert not r8["ci_defined"]  # 3/6 = 50% < 70%
    assert r8["n_failed"] == 0 and r8["n_non_converged"] == 0 and r8["n_non_finite"] == 3
    assert r8["n_valid"] == 3 and np.isclose(r8["valid_rate"], 0.5)
    assert any("non-finite" in str(x.message).lower() for x in w8)

    # Also verify non-finite warning fires even when CI IS defined (5/6 valid, 1 NaN)
    st8b = pd.DataFrame({
        "BIC": [2100.0, 2110.0, 2120.0, 2130.0, 2140.0, np.nan],
        "converged": [True] * 6,
    })
    with warnings.catch_warnings(record=True) as w8b:
        warnings.simplefilter("always")
        ci8b = bootstrap_ci_stepmix(m2, st8b, X, metrics=["BIC"])
    assert ci8b.iloc[0]["ci_defined"] and ci8b.iloc[0]["n_non_finite"] == 1
    assert any("non-finite" in str(x.message).lower() for x in w8b)

    # Scenario 9: One metric has NaN while another remains finite; also verify zero double-counting
    st9 = pd.DataFrame({
        "BIC": [2100.0, 2110.0, 2120.0, 2130.0, 2140.0, 2150.0, 2160.0, np.nan, np.nan],
        "AIC": [2020.0, 2030.0, 2040.0, 2050.0, 2060.0, 2070.0, 2080.0, 2090.0, np.nan],
        "converged": [True, True, True, True, True, True, True, True, False],
    })
    st9.attrs["n_requested"] = 10
    st9.attrs["n_failed"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci9 = bootstrap_ci_stepmix(m2, st9, X, metrics=["BIC", "AIC"]).set_index("metric")

    # Row 8 is converged=False AND NaN -> counted ONLY in n_non_converged=1, NOT in n_non_finite
    # BIC: 1 failed + 1 non-converged + 1 non-finite (row 7) + 7 valid == 10 requested
    assert ci9.loc["BIC", "n_failed"] == 1
    assert ci9.loc["BIC", "n_non_converged"] == 1
    assert ci9.loc["BIC", "n_non_finite"] == 1
    assert ci9.loc["BIC", "n_valid"] == 7
    assert np.isclose(ci9.loc["BIC", "valid_rate"], 0.70)
    assert ci9.loc["BIC", "ci_defined"]
    # AIC: 1 failed + 1 non-converged + 0 non-finite + 8 valid == 10 requested
    assert ci9.loc["AIC", "n_non_finite"] == 0
    assert ci9.loc["AIC", "n_valid"] == 8
    assert np.isclose(ci9.loc["AIC", "valid_rate"], 0.80)
    assert ci9.loc["AIC", "ci_defined"]

    # Also verify fit exceptions inside bootstrap_stepmix populate attrs accurately
    orig_fit = StepMix.fit
    call_idx = {"n": 0}

    def _flaky_fit(self, X_in, Y_in=None, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] in (2, 5):
            raise RuntimeError("Injected EM failure")
        return orig_fit(self, X_in, Y_in, **kwargs)

    monkeypatch.setattr(StepMix, "fit", _flaky_fit)
    stats_flaky = bootstrap_stepmix(m2, X, n_bootstrap=8, parametric=True, random_state=42)
    monkeypatch.setattr(StepMix, "fit", orig_fit)
    assert stats_flaky.attrs["n_requested"] == 8
    assert stats_flaky.attrs["n_succeeded"] == 6
    assert stats_flaky.attrs["n_failed"] == 2
    assert stats_flaky.attrs["n_converged"] + stats_flaky.attrs["n_non_converged"] == 6


# ============================================================================
# 11 & 12. MULTIPLE B COUNTS (6, 20, 100) & SEED REPRODUCIBILITY / VARIABILITY
# ============================================================================


@pytest.mark.parametrize("n_boot", [6, 20, 100])
def test_bootstrap_ci_across_b_counts_6_20_100(synthetic_df, symptom_vars, n_boot):
    """Verify percentile CI works consistently at B=6, B=20, and B=100."""
    X = synthetic_df[symptom_vars].values
    m2 = _fit_stepmix(X, k=2, n_init=3, seed=42)
    stats = bootstrap_stepmix(m2, X, n_bootstrap=n_boot, parametric=True, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_df = bootstrap_ci_stepmix(m2, stats, X)

    assert len(ci_df) == 6
    assert (ci_df["n_requested"] == n_boot).all()
    assert (ci_df["n_valid"] <= n_boot).all()
    assert (ci_df["n_valid"] >= 2).all()
    assert ci_df["ci_defined"].all()
    assert (ci_df["ci_low"] <= ci_df["ci_high"]).all()
    if n_boot in (6, 20):
        assert all("low_b" in q for q in ci_df["ci_quality"])

    denom = X.shape[0] * np.log(2)
    e_row = ci_df[ci_df["metric"] == "entropy"].iloc[0]
    r_row = ci_df[ci_df["metric"] == "relative_entropy"].iloc[0]
    assert np.isclose(r_row["ci_low"], 1.0 - e_row["ci_high"] / denom, atol=1e-12)
    assert np.isclose(r_row["ci_high"], 1.0 - e_row["ci_low"] / denom, atol=1e-12)


def test_same_seed_reproducibility_and_different_seed_variability(
    synthetic_df, symptom_vars
):
    """Same seed produces bit-identical percentile CIs; different seeds vary genuinely."""
    X = synthetic_df[symptom_vars].values
    m3 = _fit_stepmix(X, k=3, n_init=3, seed=42)

    s_a = bootstrap_stepmix(m3, X, n_bootstrap=10, parametric=True, random_state=101)
    s_b = bootstrap_stepmix(m3, X, n_bootstrap=10, parametric=True, random_state=101)
    s_c = bootstrap_stepmix(m3, X, n_bootstrap=10, parametric=True, random_state=202)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_a = bootstrap_ci_stepmix(m3, s_a, X)
        ci_b = bootstrap_ci_stepmix(m3, s_b, X)
        ci_c = bootstrap_ci_stepmix(m3, s_c, X)

    pd.testing.assert_frame_equal(s_a, s_b)
    pd.testing.assert_frame_equal(ci_a, ci_b)

    bic_a = ci_a[ci_a["metric"] == "BIC"].iloc[0]
    bic_c = ci_c[ci_c["metric"] == "BIC"].iloc[0]
    assert not (
        np.isclose(bic_a["ci_low"], bic_c["ci_low"], atol=1e-10)
        and np.isclose(bic_a["ci_high"], bic_c["ci_high"], atol=1e-10)
    )


# ============================================================================
# 13, 14 & 15 (H2). CLEAN-CLONE PORTABLE SYNTHETIC K=3, K=1 NULL, OPTIONAL SINAN
# ============================================================================


def test_synthetic_k3_benchmark_observed_invariance_and_percentile_ci(
    synthetic_df, symptom_vars, repo_root
):
    """
    Clean-clone portable (H2) synthetic true K=3 benchmark (seed=42, B=20, k=1..4):
    - Unconditionally asserts observed grid_results against committed synthetic
      reference constants (never fails on clean clones lacking gitignored artifacts/).
    - Optionally cross-checks local historical CSV if present.
    - Verifies percentile CI validity, affine symmetry, and exploratory quality labels.
    """
    model = isa.RAPID.create(
        data=synthetic_df,
        model="lca",
        n_clusters=4,
        measurement_vars=symptom_vars,
        random_seed=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(bootstrap=True, n_iterations=20, param_grid={"n_clusters": [1, 2, 3, 4]})

    grid = model.grid_results.set_index("n_clusters")
    for k, expected in _SYNTHETIC_OBSERVED_REF.items():
        for col, ref_val in expected.items():
            cur_val = grid.loc[k, col]
            if pd.isna(ref_val):
                assert pd.isna(cur_val)
            else:
                assert np.isclose(cur_val, ref_val, rtol=1e-10, atol=1e-10)

    # Optional cross-check against local historical baseline artifact when present
    local_baseline = (
        repo_root / "artifacts" / "lca_baseline" / "synthetic" / "grid_results_no_bootstrap.csv"
    )
    if local_baseline.exists():
        hist_df = pd.read_csv(local_baseline).set_index("n_clusters")
        for k in (1, 2, 3, 4):
            assert np.isclose(grid.loc[k, "BIC"], hist_df.loc[k, "BIC"], rtol=1e-10, atol=1e-10)

    ci_df = model.lrt_results["ci_bootstrap"]
    assert (ci_df["ci_method"] == "percentile").all()
    assert model.bootstrap_results["ci_method"] == "percentile"
    assert all("low_b" in q for q in ci_df["ci_quality"])

    N = len(synthetic_df)
    for k in (2, 3, 4):
        sub_k = ci_df[ci_df["n_clusters"] == k].set_index("metric")
        denom = N * np.log(k)
        assert np.isclose(
            sub_k.loc["relative_entropy", "ci_low"],
            1.0 - sub_k.loc["entropy", "ci_high"] / denom,
            atol=1e-12,
        )
        assert np.isclose(
            sub_k.loc["relative_entropy", "ci_high"],
            1.0 - sub_k.loc["entropy", "ci_low"] / denom,
            atol=1e-12,
        )
        assert sub_k.loc["BIC", "ci_high"] > sub_k.loc["BIC", "ci_low"]
        assert sub_k.loc["entropy", "ci_high"] > sub_k.loc["entropy", "ci_low"]


def test_synthetic_k1_null_benchmark_percentile_ci():
    """On true K=1 null data (k=1..2, B=20), verify percentile CI properties."""
    null_df = _generate_null_k1_data(n_samples=150, seed=777)
    model = isa.RAPID.create(
        data=null_df,
        model="lca",
        n_clusters=2,
        measurement_vars=list(LCA_SYMPTOM_VARS),
        random_seed=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(bootstrap=True, n_iterations=20, param_grid={"n_clusters": [1, 2]})

    ci_df = model.lrt_results["ci_bootstrap"]
    k1_sub = ci_df[ci_df["n_clusters"] == 1].set_index("metric")
    assert "relative_entropy" not in k1_sub.index
    assert k1_sub.loc["entropy", "ci_low"] == k1_sub.loc["entropy", "ci_high"]
    assert k1_sub.loc["BIC", "ci_high"] > k1_sub.loc["BIC", "ci_low"]

    k2_sub = ci_df[ci_df["n_clusters"] == 2].set_index("metric")
    denom = 150 * np.log(2)
    assert np.isclose(
        k2_sub.loc["relative_entropy", "ci_low"],
        1.0 - k2_sub.loc["entropy", "ci_high"] / denom,
        atol=1e-12,
    )
    assert np.isclose(
        k2_sub.loc["relative_entropy", "ci_high"],
        1.0 - k2_sub.loc["entropy", "ci_low"] / denom,
        atol=1e-12,
    )
    assert 0.0 <= k2_sub.loc["relative_entropy", "ci_low"] <= k2_sub.loc["relative_entropy", "ci_high"] <= 1.0


def test_sinan_clinical_sample_aggregate_validation(repo_root, symptom_vars):
    """
    Optional local integration check (H2): skips cleanly on clean clones when
    the private untracked SINAN Feather file or local historical CSV is absent.
    Verifies strictly aggregate metrics only (zero row-level data).
    """
    feather_path = repo_root / "DenguePos_child_Sample150.feather"
    if not feather_path.exists():
        pytest.skip("Local untracked SINAN sample feather file not present")

    clin_df = pd.read_feather(feather_path)
    model = isa.RAPID.create(
        data=clin_df,
        model="lca",
        n_clusters=4,
        measurement_vars=symptom_vars,
        random_seed=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(bootstrap=True, n_iterations=6, param_grid={"n_clusters": [1, 2, 3, 4]})

    grid = model.grid_results.set_index("n_clusters")
    hist_path = (
        repo_root / "artifacts" / "lca_baseline" / "clinical_sample150" / "grid_results_no_bootstrap.csv"
    )
    if hist_path.exists():
        baseline_grid = pd.read_csv(hist_path).set_index("n_clusters")
        for col in ("LL", "AIC", "BIC", "CAIC", "SABIC", "entropy", "relative_entropy"):
            for k in (1, 2, 3, 4):
                ref_val = baseline_grid.loc[k, col]
                cur_val = grid.loc[k, col]
                if pd.isna(ref_val):
                    assert pd.isna(cur_val)
                else:
                    assert np.isclose(cur_val, ref_val, rtol=1e-10, atol=1e-10)

    ci_df = model.lrt_results["ci_bootstrap"]
    N = len(clin_df)
    for k in (2, 3, 4):
        sub_k = ci_df[ci_df["n_clusters"] == k].set_index("metric")
        denom = N * np.log(k)
        assert sub_k.loc["entropy", "ci_high"] > sub_k.loc["entropy", "ci_low"]
        assert np.isclose(
            sub_k.loc["relative_entropy", "ci_low"],
            1.0 - sub_k.loc["entropy", "ci_high"] / denom,
            atol=1e-12,
        )
        assert np.isclose(
            sub_k.loc["relative_entropy", "ci_high"],
            1.0 - sub_k.loc["entropy", "ci_low"] / denom,
            atol=1e-12,
        )


# ============================================================================
# 16 (M1) & 17. DYNAMIC ALPHA, TERMINOLOGY, PLOTLY/MATPLOTLIB PARITY, EXPORTS
# ============================================================================


def test_plotly_matplotlib_parity_percentile_labels_and_undefined_ci_guard(
    model_bootstrap,
):
    """
    Verify:
    - Plotly and Matplotlib render identical theta_hat and [ci_low, ci_high] coordinates.
    - All incorrect 'bias-corrected' / 'BC' default references are removed.
    - IC plots explicitly state AIC/BIC/CAIC/SABIC are model-fit criteria (not model
      parameters) and do not guarantee nominal frequentist coverage under misspecification.
    - Low-B / selective-failure quality notes appear concisely in annotations/footnotes.
    - Undefined (NaN) CI rows do not render misleading bands in either backend.
    """
    ci_df = model_bootstrap.lrt_results["ci_bootstrap"]

    # 1. IC plot (Plotly & Matplotlib)
    fig_ic_pl = model_bootstrap.plots_map["bootstrap_metrics_ic"](backend="plotly")
    fig_ic_mpl = model_bootstrap.plots_map["bootstrap_metrics_ic"](backend="matplotlib")

    ic_title_pl = fig_ic_pl.layout.title.text
    assert "Percentile" in ic_title_pl
    assert "95% Confidence Interval" in ic_title_pl
    assert "2.5th–97.5th" in ic_title_pl
    assert "model-fit criteria" in ic_title_pl.lower()
    assert "misspecification" in ic_title_pl.lower()
    assert "low-b" in ic_title_pl.lower()
    assert "bias-corrected" not in ic_title_pl.lower()
    assert "(bc)" not in ic_title_pl.lower()
    assert "Percentile" in fig_ic_pl.layout.legend.title.text

    ax_ic = fig_ic_mpl.axes[0]
    mpl_ic_text = (
        ax_ic.get_title()
        + " "
        + " ".join(t.get_text() for t in fig_ic_mpl.texts)
    )
    assert "percentile" in mpl_ic_text.lower()
    assert "model-fit criteria" in mpl_ic_text.lower()
    assert "misspecification" in mpl_ic_text.lower()
    assert "low-b" in mpl_ic_text.lower()
    assert "bias-corrected" not in mpl_ic_text.lower()
    assert "(bc)" not in mpl_ic_text.lower()

    # Exact band parity for BIC between Plotly and Matplotlib
    bic_sub = ci_df[ci_df["metric"] == "BIC"].sort_values("n_clusters")
    bic_pl_idx = next(i for i, t in enumerate(fig_ic_pl.data) if t.name == "BIC")
    bic_band_pl = fig_ic_pl.data[bic_pl_idx - 1]
    n_k = len(bic_sub)
    assert np.allclose(bic_band_pl.y[:n_k], bic_sub["ci_high"].values, atol=1e-12)
    assert np.allclose(bic_band_pl.y[n_k:][::-1], bic_sub["ci_low"].values, atol=1e-12)

    bic_lo_mpl = next(ln for ln in ax_ic.get_lines() if ln.get_label() == "_BIC_ci_low")
    bic_hi_mpl = next(ln for ln in ax_ic.get_lines() if ln.get_label() == "_BIC_ci_high")
    assert np.allclose(bic_lo_mpl.get_ydata(), bic_sub["ci_low"].values, atol=1e-12)
    assert np.allclose(bic_hi_mpl.get_ydata(), bic_sub["ci_high"].values, atol=1e-12)
    plt.close(fig_ic_mpl)

    # 2. Entropy two-panel plot (Plotly & Matplotlib)
    fig_ent_pl = model_bootstrap.plots_map["bootstrap_metrics_entropy"](backend="plotly")
    fig_ent_mpl = model_bootstrap.plots_map["bootstrap_metrics_entropy"](backend="matplotlib")

    ent_title_pl = fig_ent_pl.layout.title.text
    assert "Percentile" in ent_title_pl
    assert "misspecification" in ent_title_pl.lower()
    assert "bias-corrected" not in ent_title_pl.lower()
    assert "(bc)" not in ent_title_pl.lower()

    mpl_ent_text = (
        (fig_ent_mpl._suptitle.get_text() if fig_ent_mpl._suptitle else "")
        + " "
        + " ".join(ax.get_title() for ax in fig_ent_mpl.axes)
        + " "
        + " ".join(t.get_text() for t in fig_ent_mpl.texts)
    )
    assert "percentile" in mpl_ent_text.lower()
    assert "misspecification" in mpl_ent_text.lower()
    assert "bias-corrected" not in mpl_ent_text.lower()
    assert "(bc)" not in mpl_ent_text.lower()
    plt.close(fig_ent_mpl)

    # 3. Undefined CI bounds (NaN): no misleading band rendered, point estimates preserved
    undef_df = pd.DataFrame([
        {"n_clusters": 1, "metric": "BIC", "theta_hat": 2200.0, "ci_low": np.nan, "ci_high": np.nan, "alpha": 0.05, "ci_quality": "undefined"},
        {"n_clusters": 2, "metric": "BIC", "theta_hat": 2120.0, "ci_low": np.nan, "ci_high": np.nan, "alpha": 0.05, "ci_quality": "undefined"},
        {"n_clusters": 3, "metric": "BIC", "theta_hat": 2125.0, "ci_low": np.nan, "ci_high": np.nan, "alpha": 0.05, "ci_quality": "undefined"},
    ])
    fig_u_pl = bootstrap_metrics_ic_plot(undef_df, metrics=["BIC"], backend="plotly")
    assert len([t for t in fig_u_pl.data if getattr(t, "fill", None) == "toself"]) == 0
    assert len([t for t in fig_u_pl.data if t.name == "BIC"]) == 1

    fig_u_mpl = bootstrap_metrics_ic_plot(undef_df, metrics=["BIC"], backend="matplotlib")
    assert len([c for c in fig_u_mpl.axes[0].collections if isinstance(c, PolyCollection)]) == 0
    assert len(fig_u_mpl.axes[0].get_lines()) == 1
    plt.close(fig_u_mpl)


@pytest.mark.parametrize(
    "alpha,expected_conf,expected_qrange",
    [
        (0.05, "95%", "2.5th–97.5th"),
        (0.10, "90%", "5th–95th"),
        (0.20, "80%", "10th–90th"),
    ],
)
def test_m1_dynamic_alpha_labeling_and_single_metric_hover_both_backends(
    alpha, expected_conf, expected_qrange
):
    """
    Verify M1 dynamic confidence-level derivation across alpha={0.05, 0.10, 0.20}
    on IC, Entropy, Consolidated, and single-metric bootstrap_ci_plot() in both
    Plotly and Matplotlib, including full single-metric Plotly hover metadata.
    """
    ci_df = pd.DataFrame([
        {"n_clusters": 1, "metric": "BIC", "theta_hat": 2215.0, "ci_low": 2165.0, "ci_high": 2221.0, "alpha": alpha, "ci_method": "percentile", "ci_quality": "adequate_replication"},
        {"n_clusters": 2, "metric": "BIC", "theta_hat": 2122.0, "ci_low": 2050.0, "ci_high": 2150.0, "alpha": alpha, "ci_method": "percentile", "ci_quality": "adequate_replication"},
        {"n_clusters": 3, "metric": "BIC", "theta_hat": 2123.0, "ci_low": np.nan, "ci_high": np.nan, "alpha": alpha, "ci_method": "percentile", "ci_quality": "undefined"},
        {"n_clusters": 1, "metric": "entropy", "theta_hat": 1e-13, "ci_low": 1e-13, "ci_high": 1e-13, "alpha": alpha, "ci_method": "percentile", "ci_quality": "adequate_replication"},
        {"n_clusters": 2, "metric": "entropy", "theta_hat": 23.4, "ci_low": 15.0, "ci_high": 21.0, "alpha": alpha, "ci_method": "percentile", "ci_quality": "adequate_replication"},
        {"n_clusters": 2, "metric": "relative_entropy", "theta_hat": 0.775, "ci_low": 0.798, "ci_high": 0.856, "alpha": alpha, "ci_method": "percentile", "ci_quality": "adequate_replication"},
    ])

    # 1. IC plot (Plotly & Matplotlib)
    fig_ic_pl = bootstrap_metrics_ic_plot(ci_df, metrics=["BIC"], backend="plotly")
    assert f"{expected_conf} Confidence Interval" in fig_ic_pl.layout.title.text
    assert expected_qrange in fig_ic_pl.layout.title.text
    assert f"{expected_conf} Parametric Bootstrap CI (Percentile)" in fig_ic_pl.layout.legend.title.text
    if alpha != 0.05:
        assert "95%" not in fig_ic_pl.layout.title.text

    fig_ic_mpl = bootstrap_metrics_ic_plot(ci_df, metrics=["BIC"], backend="matplotlib")
    mpl_txt = fig_ic_mpl.axes[0].get_title() + " " + " ".join(t.get_text() for t in fig_ic_mpl.texts)
    assert expected_conf in mpl_txt and expected_qrange in mpl_txt
    if alpha != 0.05:
        assert "95%" not in mpl_txt
    plt.close(fig_ic_mpl)

    # 2. Entropy plot (Plotly & Matplotlib)
    fig_ent_pl = bootstrap_metrics_entropy_plot(ci_df, backend="plotly")
    assert f"{expected_conf} Confidence Interval" in fig_ent_pl.layout.title.text
    assert expected_qrange in fig_ent_pl.layout.title.text
    fig_ent_mpl = bootstrap_metrics_entropy_plot(ci_df, backend="matplotlib")
    ent_mpl_txt = (
        fig_ent_mpl._suptitle.get_text()
        + " "
        + " ".join(ax.get_title() for ax in fig_ent_mpl.axes)
        + " "
        + " ".join(t.get_text() for t in fig_ent_mpl.texts)
    )
    assert expected_conf in ent_mpl_txt and expected_qrange in ent_mpl_txt
    if alpha != 0.05:
        assert "95%" not in ent_mpl_txt
    plt.close(fig_ent_mpl)

    # 3. Consolidated plot (Plotly)
    fig_all_pl = bootstrap_metrics_ci_plot(ci_df, metrics=["BIC", "entropy"], backend="plotly")
    assert f"{expected_conf} Confidence Interval" in fig_all_pl.layout.title.text

    # 4. Single-metric bootstrap_ci_plot (Plotly & Matplotlib)
    fig_s_pl = bootstrap_ci_plot(ci_df, metric="BIC", backend="plotly")
    assert expected_conf in fig_s_pl.layout.title.text
    assert "Percentile" in fig_s_pl.layout.title.text
    obs_trace = fig_s_pl.data[-1]
    ht = obs_trace.hovertemplate
    for required_tok in ("BIC", "Observed Estimate", "Lower CI Bound", "Upper CI Bound", "CI Method: Percentile", f"Confidence Level: {expected_conf}"):
        assert required_tok in ht
    assert obs_trace.customdata[0][0] == "2165.0000"
    assert obs_trace.customdata[0][1] == "2221.0000"
    assert "Undefined" in obs_trace.customdata[2][2]

    fig_s_mpl = bootstrap_ci_plot(ci_df, metric="BIC", backend="matplotlib")
    s_leg = [t.get_text() for t in fig_s_mpl.axes[0].get_legend().get_texts()]
    assert f"{expected_conf} Percentile CI" in s_leg
    s_foot = " ".join(t.get_text() for t in fig_s_mpl.texts)
    assert expected_conf in s_foot and "model-fit criteria" in s_foot.lower()
    plt.close(fig_s_mpl)


def test_m1_inconsistent_and_default_alpha_validation():
    """
    Verify:
    - Backward-compatible default alpha=0.05 when 'alpha' column is absent.
    - Conflicting alpha values within the same metric raise ValueError (no mislabeling).
    - Distinct valid alphas across different metrics label plot 'Mixed-Level' and per-metric levels.
    """
    # Legacy DataFrame lacking 'alpha' defaults to 95%
    legacy_df = pd.DataFrame([
        {"n_clusters": 1, "metric": "BIC", "theta_hat": 2200.0, "ci_low": 2150.0, "ci_high": 2250.0},
        {"n_clusters": 2, "metric": "BIC", "theta_hat": 2120.0, "ci_low": 2070.0, "ci_high": 2170.0},
    ])
    fig_leg = bootstrap_metrics_ic_plot(legacy_df, metrics=["BIC"], backend="plotly")
    assert "95% Confidence Interval" in fig_leg.layout.title.text

    # Inconsistent alpha within same metric -> explicit ValueError
    bad_df = pd.DataFrame([
        {"n_clusters": 1, "metric": "BIC", "theta_hat": 2200.0, "ci_low": 2150.0, "ci_high": 2250.0, "alpha": 0.05},
        {"n_clusters": 2, "metric": "BIC", "theta_hat": 2120.0, "ci_low": 2070.0, "ci_high": 2170.0, "alpha": 0.10},
    ])
    with pytest.raises(ValueError, match="Inconsistent alpha values"):
        bootstrap_metrics_ic_plot(bad_df, metrics=["BIC"], backend="plotly")

    # Different valid alphas across different metrics -> Mixed-Level + per-metric labels
    mixed_df = pd.DataFrame([
        {"n_clusters": 1, "metric": "BIC", "theta_hat": 2200.0, "ci_low": 2150.0, "ci_high": 2250.0, "alpha": 0.05},
        {"n_clusters": 2, "metric": "BIC", "theta_hat": 2120.0, "ci_low": 2070.0, "ci_high": 2170.0, "alpha": 0.05},
        {"n_clusters": 1, "metric": "AIC", "theta_hat": 2170.0, "ci_low": 2120.0, "ci_high": 2210.0, "alpha": 0.10},
        {"n_clusters": 2, "metric": "AIC", "theta_hat": 2040.0, "ci_low": 1990.0, "ci_high": 2090.0, "alpha": 0.10},
    ])
    fig_mix_pl = bootstrap_metrics_ic_plot(mixed_df, metrics=["BIC", "AIC"], backend="plotly")
    assert "Mixed-Level" in fig_mix_pl.layout.title.text
    trace_names = [t.name for t in fig_mix_pl.data if t.name]
    assert "BIC (95%)" in trace_names and "AIC (90%)" in trace_names

    fig_mix_mpl = bootstrap_metrics_ic_plot(mixed_df, metrics=["BIC", "AIC"], backend="matplotlib")
    assert "Mixed-Level" in fig_mix_mpl.axes[0].get_title()
    leg_texts = [t.get_text() for t in fig_mix_mpl.axes[0].get_legend().get_texts()]
    assert any("BIC — 95%" in t for t in leg_texts)
    assert any("AIC — 90%" in t for t in leg_texts)
    plt.close(fig_mix_mpl)


def test_pdf_png_csv_report_and_save_compatibility(
    synthetic_df, symptom_vars, tmp_path, monkeypatch
):
    """Verify full report(csv/png/pdf), summary, decide, and save compatibility."""
    from PIL import Image

    model = isa.RAPID.create(
        data=synthetic_df,
        model="lca",
        n_clusters=4,
        measurement_vars=symptom_vars,
        random_seed=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(bootstrap=True, n_iterations=6, param_grid={"n_clusters": [1, 2, 3, 4]})

    model.decide(selected=True, k=3, reason="Phase 3B.2 report verification")
    monkeypatch.chdir(tmp_path)
    model.report(format=["csv", "png", "pdf"])
    model.save()

    pdf_files = list(tmp_path.glob("*.pdf"))
    png_files = list(tmp_path.glob("*.png"))
    csv_files = list(tmp_path.glob("*.csv"))
    assert len(pdf_files) == 1 and pdf_files[0].stat().st_size > 1000
    assert len(csv_files) >= 2
    assert any("bootstrap_metrics_ic" in p.name for p in png_files)
    assert any("bootstrap_metrics_entropy" in p.name for p in png_files)

    ic_png = next(p for p in png_files if "bootstrap_metrics_ic" in p.name)
    ent_png = next(p for p in png_files if "bootstrap_metrics_entropy" in p.name)
    with Image.open(ic_png) as img_ic:
        assert img_ic.size[0] >= 600 and img_ic.size[1] >= 400
    with Image.open(ent_png) as img_ent:
        assert img_ent.size[0] >= 600 and img_ent.size[1] >= 400


# ============================================================================
# 18. STRICT IMMUTABILITY OF FITTED LCA MODELS
# ============================================================================


def test_fitted_stepmix_model_immutable_during_bootstrap_and_ci(
    synthetic_df, symptom_vars
):
    """Neither bootstrap_stepmix nor bootstrap_ci_stepmix may mutate fitted_estimator."""
    X = synthetic_df[symptom_vars].values
    m3 = _fit_stepmix(X, k=3, n_init=5, seed=42)

    weights_before = m3.weights_.copy()
    params_before = copy.deepcopy(m3._mm.parameters)
    rng_before = _rng_state_signature(m3._mm.random_state)
    bic_before = float(m3.bic(X))
    ent_before = float(m3.entropy(X))

    stats = bootstrap_stepmix(m3, X, n_bootstrap=10, parametric=True, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = bootstrap_ci_stepmix(m3, stats, X)

    assert np.array_equal(m3.weights_, weights_before)
    assert _rng_state_signature(m3._mm.random_state) == rng_before
    assert float(m3.bic(X)) == bic_before
    assert float(m3.entropy(X)) == ent_before
    if isinstance(params_before, dict):
        for k, v in params_before.items():
            if isinstance(v, np.ndarray):
                assert np.array_equal(m3._mm.parameters[k], v)
    else:
        assert np.array_equal(m3._mm.parameters, params_before)


# ============================================================================
# 19 (H2). UNCONDITIONAL PHASE 3B.1 BLRT PRESERVATION (CLEAN-CLONE PORTABLE)
# ============================================================================


def test_phase3b1_blrt_outputs_strictly_unchanged(
    synthetic_df, symptom_vars, repo_root
):
    """
    Unconditionally verify Phase 3B.1 paired-H0 BLRT outputs match the committed
    HEAD 1c31e9c synthetic reference constants bit-for-bit at B=6 and B=20,
    even on clean clones where gitignored artifacts/ is absent.
    """
    ref_path = (
        repo_root
        / "artifacts"
        / "lca_baseline_v2_scientific"
        / "phase3b1_blrt_reference_1c31e9c.json"
    )
    local_ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None

    for n_iter, ref_blrt in _PHASE3B1_SYNTHETIC_BLRT_REF.items():
        model = isa.RAPID.create(
            data=synthetic_df,
            model="lca",
            n_clusters=4,
            measurement_vars=symptom_vars,
            random_seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                bootstrap=True,
                n_iterations=n_iter,
                param_grid={"n_clusters": [1, 2, 3, 4]},
            )
        cur_blrt = model.lrt_results["blrt"]
        assert len(cur_blrt) == len(ref_blrt)
        for cur_row, ref_row in zip(cur_blrt.to_dict("records"), ref_blrt):
            assert int(cur_row["n_clusters"]) == int(ref_row["n_clusters"])
            assert int(cur_row["n_valid"]) == int(ref_row["n_valid"])
            assert int(cur_row["n_failed"]) == int(ref_row["n_failed"])
            assert int(cur_row["n_converged_null"]) == int(ref_row["n_converged_null"])
            assert int(cur_row["n_converged_alt"]) == int(ref_row["n_converged_alt"])
            assert int(cur_row["n_negative_lr"]) == int(ref_row["n_negative_lr"])
            assert np.isclose(cur_row["lr_observed"], ref_row["lr_observed"], atol=1e-12)
            assert np.isclose(cur_row["blrt_p_value"], ref_row["blrt_p_value"], atol=1e-12)

        if local_ref is not None:
            file_rows = local_ref["benchmarks"][f"synthetic_k1_4_b{n_iter}"]["blrt"]
            for cur_row, f_row in zip(cur_blrt.to_dict("records"), file_rows):
                assert np.isclose(cur_row["blrt_p_value"], f_row["blrt_p_value"], atol=1e-12)


# ============================================================================
# 20. CROSS-FAMILY PRESERVATION (LOGISTIC & SURVIVAL / BRIER IPCW)
# ============================================================================


def test_cross_family_logistic_and_survival_brier_preserved():
    """Verify Logistic and Survival (including IPCW Brier) pipelines remain intact."""
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = -0.3 + 1.1 * x1 - 0.8 * x2
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
    df_log = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

    m_log = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log.fit(bootstrap=True, n_iterations=10)
    assert m_log._state == "fitted"
    assert m_log.bootstrap_results is not None
    assert np.isfinite(m_log.metrics["auc"])
    assert np.isfinite(m_log.metrics["brier_score"])

    t_event = rng.exponential(scale=np.exp(-0.5 * x1 + 0.3 * x2) * 10.0)
    t_cens = rng.uniform(5.0, 25.0, size=n)
    duration = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(int)
    df_surv = pd.DataFrame({"time": duration, "event": event, "x1": x1, "x2": x2})

    m_surv = isa.RAPID.create(
        data=df_surv,
        model="survival",
        duration_var="time",
        event_var="event",
        independent_vars=["x1", "x2"],
        group_var=None,
    )
    m_surv.fit(bootstrap=False)
    assert m_surv._state == "fitted"
    assert np.isfinite(m_surv.metrics["c_index"])
    assert np.isfinite(m_surv.metrics["brier_score"])
    assert np.isfinite(m_surv.metrics["integrated_brier_score"])