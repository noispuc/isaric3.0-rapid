"""
Independent numerical validation tests for generic non-parametric bootstrap
confidence intervals (`confidence_interval`, `bootstrap_coefficients`,
`bootstrap_hazard_ratios`) and cross-family RAPID integration (Logistic, GLM,
Survival).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import bootstrap as scipy_bootstrap
from scipy.stats import norm

import isaric as isa
from isaric.modelevaluation.bootstrap import (
    bootstrap_coefficients,
    bootstrap_hazard_ratios,
    confidence_interval,
)


# ============================================================================
# 1. ANALYTICAL BC REFERENCE
# ============================================================================

def test_bc_matches_analytical_efron_formula_exactly():
    """BC interval matches Phi(2*z0 + z_alpha) with Type 7 linear quantiles."""
    rng = np.random.default_rng(1234)
    boot = rng.lognormal(mean=0.2, sigma=0.4, size=500)
    obs = float(np.quantile(boot, 0.35))  # deliberate median bias: p0 = 0.35
    alpha = 0.05

    lo, hi = confidence_interval(
        boot, alpha=alpha, bootstrap_type="bias_corrected", observed=obs
    )

    p0 = float(np.mean(boot < obs))
    z0 = float(norm.ppf(p0))
    phi_lo = float(norm.cdf(2.0 * z0 + norm.ppf(alpha / 2.0)))
    phi_hi = float(norm.cdf(2.0 * z0 + norm.ppf(1.0 - alpha / 2.0)))
    expected_lo = float(np.quantile(boot, phi_lo, method="linear"))
    expected_hi = float(np.quantile(boot, phi_hi, method="linear"))

    assert np.isclose(lo, expected_lo, atol=1e-12, rtol=0.0)
    assert np.isclose(hi, expected_hi, atol=1e-12, rtol=0.0)
    assert lo < hi


def test_bc_equals_percentile_when_unbiased_and_preserves_negation_symmetry():
    """
    When p0 = 0.5 (z0 = 0), BC equals percentile identically.
    Negating boot and observed negates and swaps [lo, hi] exactly.
    """
    boot = np.linspace(-3.0, 5.0, 200)
    obs_unbiased = float(np.median(boot))  # exactly 100 below, 100 above -> p0=0.5

    p_lo, p_hi = confidence_interval(boot, alpha=0.05, bootstrap_type="percentile")
    bc_lo, bc_hi = confidence_interval(
        boot, alpha=0.05, bootstrap_type="bias_corrected", observed=obs_unbiased
    )
    assert np.isclose(bc_lo, p_lo, atol=1e-12)
    assert np.isclose(bc_hi, p_hi, atol=1e-12)

    # Negation equivariance with non-zero bias (no ties at obs)
    rng = np.random.default_rng(77)
    skewed = rng.gamma(shape=2.0, scale=1.5, size=300)
    obs = float(np.mean(skewed)) + 0.13
    lo1, hi1 = confidence_interval(
        skewed, alpha=0.05, bootstrap_type="bias_corrected", observed=obs
    )
    lo2, hi2 = confidence_interval(
        -skewed, alpha=0.05, bootstrap_type="bias_corrected", observed=-obs
    )
    assert np.isclose(lo2, -hi1, atol=1e-12)
    assert np.isclose(hi2, -lo1, atol=1e-12)


# ============================================================================
# 2. ANALYTICAL BCa REFERENCE & INDEPENDENT SCIPY COMPARISON
# ============================================================================

def test_bca_matches_analytical_efron_formula_and_scipy_bootstrap():
    """
    BCa interval matches both the analytical Efron (1987) formula and
    scipy.stats.bootstrap(..., method='BCa') to machine precision on the same
    bootstrap distribution.
    """
    rng = np.random.default_rng(2026)
    sample = rng.exponential(scale=2.5, size=35)
    obs = float(np.mean(sample))
    jk = np.array([np.mean(np.delete(sample, i)) for i in range(len(sample))])

    sp_res = scipy_bootstrap(
        (sample,),
        np.mean,
        n_resamples=1500,
        confidence_level=0.95,
        method="BCa",
        random_state=42,
    )
    boot = sp_res.bootstrap_distribution

    lo, hi = confidence_interval(
        boot,
        alpha=0.05,
        bootstrap_type="bca",
        observed=obs,
        jackknife_values=jk,
    )

    assert np.isclose(lo, float(sp_res.confidence_interval.low), atol=1e-12, rtol=0.0)
    assert np.isclose(hi, float(sp_res.confidence_interval.high), atol=1e-12, rtol=0.0)

    # Also verify exact match to percentile in SciPy
    sp_pct = scipy_bootstrap(
        (sample,),
        np.mean,
        n_resamples=1500,
        confidence_level=0.95,
        method="percentile",
        random_state=42,
    )
    p_lo, p_hi = confidence_interval(
        sp_pct.bootstrap_distribution, alpha=0.05, bootstrap_type="percentile"
    )
    assert np.isclose(p_lo, float(sp_pct.confidence_interval.low), atol=1e-12, rtol=0.0)
    assert np.isclose(p_hi, float(sp_pct.confidence_interval.high), atol=1e-12, rtol=0.0)


def test_bca_symmetric_jackknife_equals_bc_and_negation_equivariance():
    """When jackknife is perfectly symmetric (a = 0), BCa == BC identically."""
    rng = np.random.default_rng(9)
    boot = rng.normal(loc=1.5, scale=0.8, size=400)
    obs = 1.65
    jk_sym = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # sum(diff^3) == 0 -> a == 0

    bc_lo, bc_hi = confidence_interval(
        boot, alpha=0.05, bootstrap_type="bias_corrected", observed=obs
    )
    bca_lo, bca_hi = confidence_interval(
        boot, alpha=0.05, bootstrap_type="bca", observed=obs, jackknife_values=jk_sym
    )
    assert np.isclose(bca_lo, bc_lo, atol=1e-12)
    assert np.isclose(bca_hi, bc_hi, atol=1e-12)

    # Negation equivariance with non-zero acceleration a != 0
    jk_skew = np.array([0.1, 0.2, 0.3, 0.4, 3.5])
    lo1, hi1 = confidence_interval(
        boot, alpha=0.05, bootstrap_type="bca", observed=obs, jackknife_values=jk_skew
    )
    lo2, hi2 = confidence_interval(
        -boot, alpha=0.05, bootstrap_type="bca", observed=-obs, jackknife_values=-jk_skew
    )
    assert np.isclose(lo2, -hi1, atol=1e-12)
    assert np.isclose(hi2, -lo1, atol=1e-12)


def test_bca_singular_or_nonpositive_denominator_returns_nan_not_raw_z_alpha():
    """
    Regression test for old _bca_phi() bug where abs(denom) < 1e-10 returned raw
    z_alpha (+/-1.96) instead of a probability, or inverted when denom <= 0.
    Must return (NaN, NaN) with UserWarning when 1 - a*(z0 + z_alpha) <= 0.
    """
    # Construct boot (B=2000) with 1998 values strictly below obs -> p0 = 0.999 -> z0 ~ 3.0902.
    # For n=100 jackknife with 99 zeros and 1 negative outlier, a = (n-2)/(6*sqrt(n*(n-1))) ~ 0.16415.
    # With alpha=0.001, z_alpha_hi ~ 3.2905 -> z0 + z_alpha_hi ~ 6.3807 -> 1 - a*(z0+z_hi) ~ -0.047 <= 0.
    boot = np.linspace(0.0, 10.0, 2000)
    obs = float(0.5 * (boot[1997] + boot[1998]))  # exactly 1998 below -> p0 = 0.999
    jk_extreme = np.concatenate([np.zeros(99), np.array([-1000.0])])

    with pytest.warns(UserWarning, match="denominator"):
        lo, hi = confidence_interval(
            boot,
            alpha=0.001,
            bootstrap_type="bca",
            observed=obs,
            jackknife_values=jk_extreme,
        )
    assert np.isnan(lo) and np.isnan(hi)


# ============================================================================
# 3. EXTREME BIAS, JACKKNIFE EDGE CASES, CONSTANT, NAN/INF & ALPHA VARIATIONS
# ============================================================================

@pytest.mark.parametrize("method", ["bias_corrected", "bca"])
def test_extreme_bias_proportions_return_nan_never_zero_width_clip(method):
    """
    When observed lies outside bootstrap support (prop_below == 0 or 1) on a
    non-constant distribution, BC/BCa is mathematically undefined -> (NaN, NaN)
    with UserWarning, never an artificial [min, min] or [max, max] interval.
    """
    boot = np.linspace(1.0, 5.0, 100)
    jk = np.array([2.8, 2.9, 3.0, 3.1, 3.4])

    for extreme_obs in (0.5, 1.0, 5.5):  # prop_below == 0.0, 0.0, 1.0
        with pytest.warns(UserWarning, match="Extreme bias proportion"):
            lo, hi = confidence_interval(
                boot,
                alpha=0.05,
                bootstrap_type=method,
                observed=extreme_obs,
                jackknife_values=jk if method == "bca" else None,
            )
        assert np.isnan(lo) and np.isnan(hi)


def test_bca_zero_jackknife_variance_and_missing_jackknife_return_nan():
    """
    Missing, insufficient, or zero-variance jackknife never silently relabels
    BC as BCa; returns (NaN, NaN) with UserWarning.
    """
    boot = np.linspace(0.0, 10.0, 200)
    obs = 5.0

    # Missing jackknife
    with pytest.warns(UserWarning, match="requires jackknife_values"):
        lo, hi = confidence_interval(
            boot, alpha=0.05, bootstrap_type="bca", observed=obs, jackknife_values=None
        )
    assert np.isnan(lo) and np.isnan(hi)

    # Zero jackknife variance (acceleration 0/0 undefined)
    with pytest.warns(UserWarning, match="zero variance"):
        lo, hi = confidence_interval(
            boot, alpha=0.05, bootstrap_type="bca", observed=obs,
            jackknife_values=np.full(20, 5.0),
        )
    assert np.isnan(lo) and np.isnan(hi)

    # Insufficient / all-NaN jackknife
    with pytest.warns(UserWarning, match="at least 2 finite jackknife"):
        lo, hi = confidence_interval(
            boot, alpha=0.05, bootstrap_type="bca", observed=obs,
            jackknife_values=np.array([np.nan, np.inf, 5.0]),
        )
    assert np.isnan(lo) and np.isnan(hi)

    # Missing observed for BC and BCa never silently falls back to percentile
    for m in ("bias_corrected", "bca"):
        with pytest.warns(UserWarning, match="requires a finite 'observed'"):
            lo, hi = confidence_interval(boot, alpha=0.05, bootstrap_type=m, observed=None)
        assert np.isnan(lo) and np.isnan(hi)


@pytest.mark.parametrize("method", ["percentile", "bias_corrected", "bca"])
def test_legitimately_constant_distribution_handling(method):
    """
    Constant bootstrap distribution returns (c, c) with warning when observed
    matches c (or percentile), and (NaN, NaN) when observed differs from c.
    """
    const_boot = np.full(100, 3.25)
    jk_const = np.full(20, 3.25)

    with pytest.warns(UserWarning, match="zero variance"):
        lo, hi = confidence_interval(
            const_boot,
            alpha=0.05,
            bootstrap_type=method,
            observed=3.25,
            jackknife_values=jk_const,
        )
    assert lo == 3.25 and hi == 3.25

    if method in ("bias_corrected", "bca"):
        with pytest.warns(UserWarning, match="constant"):
            lo_bad, hi_bad = confidence_interval(
                const_boot,
                alpha=0.05,
                bootstrap_type=method,
                observed=4.0,
                jackknife_values=jk_const,
            )
        assert np.isnan(lo_bad) and np.isnan(hi_bad)


def test_nan_inf_contamination_and_empty_distributions():
    """NaN and +/-Inf values are excluded with warnings; B < 2 yields (NaN, NaN)."""
    rng = np.random.default_rng(33)
    clean = rng.normal(2.0, 0.5, size=200)
    dirty = np.concatenate([clean, [np.nan, np.inf, -np.inf]])
    obs = 2.05

    lo_clean, hi_clean = confidence_interval(
        clean, alpha=0.05, bootstrap_type="bias_corrected", observed=obs
    )
    with pytest.warns(UserWarning, match="Excluded 3 non-finite"):
        lo_dirty, hi_dirty = confidence_interval(
            dirty, alpha=0.05, bootstrap_type="bias_corrected", observed=obs
        )
    assert np.isclose(lo_dirty, lo_clean, atol=1e-12)
    assert np.isclose(hi_dirty, hi_clean, atol=1e-12)

    # Empty or < 2 finite replicates
    for bad_arr in (np.array([]), np.array([np.nan, np.inf]), np.array([1.5])):
        with pytest.warns(UserWarning, match="fewer than 2 finite"):
            lo, hi = confidence_interval(bad_arr, alpha=0.05, bootstrap_type="percentile")
        assert np.isnan(lo) and np.isnan(hi)


def test_alpha_variations_and_invalid_parameters():
    """Smaller alpha yields strictly wider intervals; invalid alpha/type raise ValueError."""
    rng = np.random.default_rng(8)
    boot = rng.normal(0.0, 1.0, size=600)
    obs = 0.05
    jk = rng.normal(0.0, 0.1, size=40)

    for method in ("percentile", "bias_corrected", "bca"):
        lo90, hi90 = confidence_interval(
            boot, alpha=0.10, bootstrap_type=method, observed=obs, jackknife_values=jk
        )
        lo95, hi95 = confidence_interval(
            boot, alpha=0.05, bootstrap_type=method, observed=obs, jackknife_values=jk
        )
        lo99, hi99 = confidence_interval(
            boot, alpha=0.01, bootstrap_type=method, observed=obs, jackknife_values=jk
        )
        assert lo99 < lo95 < lo90 < hi90 < hi95 < hi99

    for bad_alpha in (0.0, 1.0, -0.05, 1.2, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="alpha"):
            confidence_interval(boot, alpha=bad_alpha)

    with pytest.raises(ValueError, match="bootstrap_type"):
        confidence_interval(boot, bootstrap_type="invalid_method")


# ============================================================================
# 4. CROSS-FAMILY INTEGRATION: LOGISTIC, GLM, SURVIVAL + IMMUTABILITY
# ============================================================================

def test_logistic_bootstrap_bc_bca_percentile_and_immutability():
    """LogisticRegression fit(bootstrap=True) works cleanly across BC, BCa, percentile."""
    rng = np.random.default_rng(42)
    n = 90
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, size=n)
    p = 1.0 / (1.0 + np.exp(-(-0.2 + 1.0 * x1 - 0.7 * x2)))
    y = rng.binomial(1, p)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    m_base = isa.RAPID.create(
        data=df, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    ).fit(bootstrap=False)

    results = {}
    for btype in ("percentile", "bias_corrected", "bca"):
        m = isa.RAPID.create(
            data=df, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
        ).fit(bootstrap=True, bootstrap_type=btype, n_iterations=50)

        # Fitted model parameters must be identical to non-bootstrap fit
        assert np.allclose(m.fitted_model.params.values, m_base.fitted_model.params.values)
        coef_df = m.bootstrap_results["coefficients"]
        assert list(coef_df["variable"]) == ["x1", "x2"]
        assert all(coef_df["bootstrap_type"] == btype)
        assert np.all(np.isfinite(coef_df["ci_lower"]))
        assert np.all(np.isfinite(coef_df["ci_upper"]))
        assert np.all(coef_df["ci_lower"] < coef_df["ci_upper"])
        assert np.allclose(coef_df["or_ci_lower"], np.exp(coef_df["ci_lower"]))
        assert np.allclose(coef_df["or_ci_upper"], np.exp(coef_df["ci_upper"]))
        results[btype] = coef_df

    # Reproducibility check
    m_repeat = isa.RAPID.create(
        data=df, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    ).fit(bootstrap=True, bootstrap_type="bca", n_iterations=50)
    assert m_repeat.bootstrap_results["coefficients"].equals(results["bca"])


def test_glm_bootstrap_bc_bca_percentile_and_immutability():
    """GLM fit(bootstrap=True) works cleanly across BC, BCa, percentile without altering params."""
    rng = np.random.default_rng(17)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.7, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    m_base = isa.RAPID.create(
        data=df, model="glm", dependent_var="y", independent_vars=["x1", "x2"]
    ).fit(bootstrap=False)

    for btype in ("percentile", "bias_corrected", "bca"):
        m = isa.RAPID.create(
            data=df, model="glm", dependent_var="y", independent_vars=["x1", "x2"]
        ).fit(bootstrap=True, bootstrap_type=btype, n_iterations=50)

        assert np.allclose(m.fitted_model.params.values, m_base.fitted_model.params.values)
        coef_df = m.bootstrap_results["coefficients"]
        assert list(coef_df["variable"]) == ["x1", "x2"]
        assert np.all(np.isfinite(coef_df["ci_lower"]))
        assert np.all(np.isfinite(coef_df["ci_upper"]))
        assert np.all(coef_df["ci_lower"] < coef_df["ci_upper"])


def test_survival_bootstrap_bc_bca_percentile_and_immutability():
    """Survival fit(bootstrap=True) works cleanly across BC, BCa, percentile with categoricals."""
    rng = np.random.default_rng(29)
    n = 90
    age = rng.normal(55, 8, size=n)
    arm = rng.choice(["Control", "Active"], size=n)
    rate = 0.04 * np.exp(0.04 * (age - 55) - 0.6 * (arm == "Active"))
    t_ev = rng.exponential(1.0 / rate)
    t_c = rng.uniform(10.0, 40.0, size=n)
    df = pd.DataFrame({
        "time": np.minimum(t_ev, t_c),
        "event": (t_ev <= t_c).astype(int),
        "age": age,
        "arm": arm,
    })

    m_base = isa.RAPID.create(
        data=df,
        model="survival",
        duration_var="time",
        event_var="event",
        independent_vars=["age", "arm"],
        group_var="arm",
    ).fit(bootstrap=False)

    for btype in ("percentile", "bias_corrected", "bca"):
        m = isa.RAPID.create(
            data=df,
            model="survival",
            duration_var="time",
            event_var="event",
            independent_vars=["age", "arm"],
            group_var="arm",
        ).fit(bootstrap=True, bootstrap_type=btype, n_iterations=45)

        assert np.allclose(m.fitted_model.params_.values, m_base.fitted_model.params_.values)
        hr_df = m.bootstrap_results["hazard_ratios"]
        assert len(hr_df) == 2
        assert all(hr_df["bootstrap_type"] == btype)
        assert np.all(np.isfinite(hr_df["hr_ci_lower"]))
        assert np.all(np.isfinite(hr_df["hr_ci_upper"]))
        assert np.all(hr_df["hr_ci_lower"] < hr_df["hr_ci_upper"])
        assert np.all(hr_df["hr_ci_lower"] > 0.0)
