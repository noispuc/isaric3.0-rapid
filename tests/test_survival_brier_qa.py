"""
Phase 2C QA regression tests for Survival Brier Score, Graf IPCW, and IBS.

Independently validates RAPID's time-dependent Brier Score & Integrated Brier
Score implementation against:
- Hand-coded Graf et al. (1999) IPCW equations (G(T_i-) for observed events,
  G(t) for event-free survivors).
- scikit-learn's brier_score_loss on uncensored data.
- Monte Carlo ground-truth latent event times (uncensored oracle) under both
  matched and shifted censoring mechanisms.
"""

import json
from pathlib import Path
import warnings
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import brier_score_loss

import isaric as isa
from isaric.modelevaluation.calibration import (
    BrierSupportError,
    survival_brier_score,
)
from isaric.validation.external import validate_survival
from isaric.visualization.survivalcurves import brier_score_plot


# ============================================================================
# INDEPENDENT REFERENCE HELPERS (HAND-CODED GRAF 1999 IPCW & TRAPEZOIDAL IBS)
# ============================================================================

def _independent_reverse_km(T: np.ndarray, E: np.ndarray):
    """
    Pure NumPy Kaplan-Meier estimator for the censoring distribution G(t) = P(C > t)
    from observed times T and event indicator E (1=event, 0=censored).
    """
    T = np.asarray(T, dtype=float)
    C_event = 1 - np.asarray(E, dtype=int)  # 1 = censored, 0 = event
    uniq_t = np.sort(np.unique(T))
    surv = np.empty(len(uniq_t), dtype=float)
    s_curr = 1.0
    for idx, u in enumerate(uniq_t):
        at_risk = np.sum(T >= u)
        d_c = np.sum((T == u) & (C_event == 1))
        if at_risk > 0:
            s_curr *= 1.0 - (d_c / at_risk)
        surv[idx] = s_curr
    return uniq_t, surv


def _independent_graf_ipcw(
    T: np.ndarray,
    E: np.ndarray,
    S_mat: np.ndarray,
    times: np.ndarray,
    T_cens: np.ndarray = None,
    E_cens: np.ndarray = None,
    use_left_limit_for_events: bool = True,
) -> np.ndarray:
    """
    Independent hand-coded Graf et al. (1999) IPCW time-dependent Brier Score.
    """
    if T_cens is None:
        T_cens, E_cens = T, E
    c_times, c_vals = _independent_reverse_km(T_cens, E_cens)

    def _g_right(q):
        q_arr = np.asarray(q, dtype=float).ravel()
        i = np.searchsorted(c_times, q_arr, side="right") - 1
        return np.where(i >= 0, c_vals[np.clip(i, 0, len(c_vals) - 1)], 1.0)

    def _g_left(q):
        q_arr = np.asarray(q, dtype=float).ravel()
        i = np.searchsorted(c_times, q_arr, side="left") - 1
        return np.where(i >= 0, c_vals[np.clip(i, 0, len(c_vals) - 1)], 1.0)

    G_T = _g_left(T) if use_left_limit_for_events else _g_right(T)
    G_t = _g_right(times)

    n = len(T)
    out = np.empty(len(times), dtype=float)
    for j, t in enumerate(times):
        m1 = (T <= t) & (E == 1)
        m2 = T > t
        t1 = np.sum((S_mat[j, m1] ** 2) / G_T[m1]) if np.any(m1) else 0.0
        t2 = np.sum(((1.0 - S_mat[j, m2]) ** 2) / G_t[j]) if np.any(m2) else 0.0
        out[j] = (t1 + t2) / n
    return out


def _make_clinical_survival_cohorts(seed: int = 42, n_train: int = 120, n_ext: int = 90):
    """Deterministic clinical survival cohorts with numerical & categorical predictors."""
    rng = np.random.default_rng(seed)

    def _gen(n, cens_scale):
        trta = rng.choice(["Control", "Active"], size=n, p=[0.5, 0.5])
        age = rng.normal(55.0, 12.0, size=n)
        linpred = 0.035 * (age - 55.0) - 0.65 * (trta == "Active").astype(float)
        t_true = rng.exponential(scale=18.0 * np.exp(-linpred))
        c_time = rng.exponential(scale=cens_scale, size=n)
        t_obs = np.round(np.minimum(t_true, c_time), 3) + 0.25
        event = (t_true <= c_time).astype(int)
        return pd.DataFrame({
            "AVAL": t_obs,
            "EVENT": event,
            "CNSR": 1 - event,
            "TRTA": trta,
            "AGE": np.round(age, 2),
            "AVALU": "Days",
        })

    return _gen(n_train, cens_scale=30.0), _gen(n_ext, cens_scale=28.0)


# ============================================================================
# 1. NO-CENSORING EQUIVALENCE AGAINST SKLEARN BRIER SCORE & LEFT BOUNDARY
# ============================================================================

def test_brier_no_censoring_matches_sklearn_and_handles_before_first_event():
    """No censoring: IPCW Brier equals sklearn brier_score_loss; t < t_first_event has S=1."""
    rng = np.random.default_rng(7)
    n = 60
    x = rng.normal(0.0, 1.0, size=n)
    T = np.round(rng.exponential(scale=12.0 * np.exp(-0.5 * x)), 3) + 2.0
    E = np.ones(n, dtype=int)
    df = pd.DataFrame({"AVAL": T, "EVENT": E, "x": x, "AVALU": "Days"})

    model = isa.RAPID.create(
        data=df,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["x"],
        penalizer=0.1,
    )
    model.fit()

    eval_times = np.array([0.5, 1.5, float(np.quantile(T, 0.25)), float(np.median(T)), float(np.quantile(T, 0.75)), float(T.max())])
    res = survival_brier_score(
        model.fitted_model,
        model.model_data,
        duration_var="AVAL",
        event_var="EVENT",
        target_time=float(np.median(T)),
        times=eval_times,
    )

    assert np.array_equal(res["time_points"], eval_times)
    assert res["brier_score"] == res["brier_at_target"]

    # Before first observed event (T >= 2.0), exact boundary S(t|X) = 1.0 => BS(0.5) = 0.0
    assert np.isclose(res["brier_scores"][0], 0.0, atol=1e-15)
    assert np.isclose(res["brier_scores"][1], 0.0, atol=1e-15)

    # At t >= t_first_event, must match sklearn brier_score_loss identically
    sf_mat = model.fitted_model.predict_survival_function(model.model_data, times=eval_times[2:]).to_numpy(dtype=float)
    for idx_offset, t in enumerate(eval_times[2:]):
        y_surv = (T > t).astype(float)
        sk_surv = brier_score_loss(y_surv, sf_mat[idx_offset])
        sk_evt = brier_score_loss(1.0 - y_surv, 1.0 - sf_mat[idx_offset])
        assert np.isclose(res["brier_scores"][idx_offset + 2], sk_surv, rtol=1e-12, atol=1e-12)
        assert np.isclose(res["brier_scores"][idx_offset + 2], sk_evt, rtol=1e-12, atol=1e-12)


# ============================================================================
# 2 & 3. EXACT GRAF IPCW WITH TIES (G(T_i-)) & NO-TIE INDEPENDENT REFERENCE
# ============================================================================

def test_brier_tied_events_and_censorings_uses_left_limit_G_Ti_minus():
    """Tied event/censoring times match Graf G(T_i-) exactly and avoid G(T_i) bias/div-by-zero."""
    # Ties at t=5, t=10, and t=20 (both event and censoring at identical timestamps)
    T = np.array([2.0, 5.0, 5.0, 8.0, 10.0, 10.0, 12.0, 15.0, 18.0, 20.0, 20.0, 24.0])
    E = np.array([1,   1,   0,   1,   1,    0,    1,    0,    1,    1,    0,    0])
    x = np.linspace(-1.2, 1.2, len(T))
    df = pd.DataFrame({"AVAL": T, "EVENT": E, "x": x})

    cph = CoxPHFitter(penalizer=0.1).fit(df, duration_col="AVAL", event_col="EVENT")
    query_times = np.array([2.0, 5.0, 10.0, 15.0, 20.0])

    res = survival_brier_score(
        cph,
        df,
        duration_var="AVAL",
        event_var="EVENT",
        target_time=10.0,
        times=query_times,
        min_censoring_prob=0.05,
    )

    S_mat = cph.predict_survival_function(df, times=query_times).to_numpy(dtype=float)
    ref_left = _independent_graf_ipcw(T, E, S_mat, query_times, use_left_limit_for_events=True)
    ref_right_biased = _independent_graf_ipcw(T, E, S_mat, query_times, use_left_limit_for_events=False)

    np.testing.assert_allclose(res["brier_scores"], ref_left, rtol=1e-12, atol=1e-12)
    assert np.isclose(res["brier_at_target"], ref_left[2], rtol=1e-12, atol=1e-12)
    # Confirm strict separation from biased right-continuous G(T_i) at tied times
    assert np.abs(res["brier_scores"][4] - ref_right_biased[4]) > 1e-3


def test_brier_no_tie_dataset_matches_independent_reference_and_ibs():
    """Strict no-tie dataset matches independent Graf/sksurv-equivalent reference & trapezoidal IBS."""
    rng = np.random.default_rng(101)
    n = 80
    x = rng.normal(0.0, 1.0, size=n)
    # Strictly unique times (no ties)
    T = np.sort(rng.uniform(1.0, 40.0, size=n))
    T = T + np.arange(n) * 1e-4  # guarantee uniqueness
    rng.shuffle(T)
    E = rng.binomial(1, 0.65, size=n)
    df = pd.DataFrame({"AVAL": T, "EVENT": E, "x": x})

    cph = CoxPHFitter(penalizer=0.1).fit(df, duration_col="AVAL", event_col="EVENT")
    res = survival_brier_score(
        cph,
        df,
        duration_var="AVAL",
        event_var="EVENT",
        target_time=15.0,
        n_points=40,
    )

    t_grid = res["time_points"]
    assert np.all(np.diff(t_grid) > 0.0)
    # Exact target_time knot included & curve spans beyond target_time up to usable support
    assert np.any(np.isclose(t_grid, 15.0, rtol=0.0, atol=1e-12))
    assert t_grid[-1] > 15.0
    assert res["eval_range"] == (float(t_grid[0]), float(t_grid[-1]))

    S_mat = cph.predict_survival_function(df, times=t_grid).to_numpy(dtype=float)
    ref_left = _independent_graf_ipcw(T, E, S_mat, t_grid, use_left_limit_for_events=True)
    ref_right = _independent_graf_ipcw(T, E, S_mat, t_grid, use_left_limit_for_events=False)

    # On strict no-tie data, left-limit Graf and right-continuous sksurv conventions coincide
    np.testing.assert_allclose(ref_left, ref_right, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res["brier_scores"], ref_left, rtol=1e-12, atol=1e-12)

    ref_ibs = float(np.trapezoid(ref_left, t_grid) / (t_grid[-1] - t_grid[0]))
    assert np.isclose(res["integrated_brier_score"], ref_ibs, rtol=1e-12, atol=1e-12)


# ============================================================================
# 5, 6, 7. NUMERICAL & FORMULA/CATEGORICAL COX, EVENT vs CNSR, SHUFFLED INDICES
# ============================================================================

def test_brier_formula_categorical_event_vs_cnsr_and_shuffled_indices():
    """Numerical/formula/categorical models, EVENT vs CNSR polarity, and shuffled indices match identically."""
    df_train, _ = _make_clinical_survival_cohorts(seed=42, n_train=100, n_ext=50)
    orig_snapshot = df_train.copy(deep=True)

    # 1. Explicit event_var with formula/categorical
    m_ev = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        formula="C(TRTA, Treatment(reference='Control')) + AGE",
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    m_ev.fit()

    # 2. Explicit censoring_var='CNSR'
    m_cnsr = isa.RAPID.create(
        data=df_train.drop(columns=["EVENT"]),
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA, Treatment(reference='Control')) + AGE",
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    m_cnsr.fit()

    # 3. Auto-resolved CDISC CNSR
    m_auto = isa.RAPID.create(
        data=df_train.drop(columns=["EVENT"]),
        model="survival",
        duration_var="AVAL",
        formula="C(TRTA, Treatment(reference='Control')) + AGE",
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    m_auto.fit()

    assert np.isclose(m_ev.metrics["brier_score"], m_cnsr.metrics["brier_score"], rtol=1e-12, atol=1e-12)
    assert np.isclose(m_ev.metrics["integrated_brier_score"], m_cnsr.metrics["integrated_brier_score"], rtol=1e-12, atol=1e-12)
    assert np.isclose(m_ev.metrics["brier_score"], m_auto.metrics["brier_score"], rtol=1e-12, atol=1e-12)
    assert np.isclose(m_ev.metrics["integrated_brier_score"], m_auto.metrics["integrated_brier_score"], rtol=1e-12, atol=1e-12)

    # 4. Shuffled non-contiguous indices yield identical Brier & IBS
    df_shuf = df_train.iloc[::-1].copy()
    df_shuf.index = np.arange(1000, 1000 + len(df_shuf) * 7, 7)
    res_orig = survival_brier_score(m_ev.fitted_model, m_ev.model_data, "AVAL", "EVENT", target_time=10.0, n_points=30)
    res_shuf = survival_brier_score(m_ev.fitted_model, df_shuf, "AVAL", "EVENT", target_time=10.0, n_points=30)
    np.testing.assert_allclose(res_orig["brier_scores"], res_shuf["brier_scores"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res_orig["brier_at_target"], res_shuf["brier_at_target"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res_orig["integrated_brier_score"], res_shuf["integrated_brier_score"], rtol=1e-12, atol=1e-12)

    # Caller DataFrame was never mutated
    pd.testing.assert_frame_equal(df_train, orig_snapshot)


# ============================================================================
# 8. MISSING VALUES, NON-FINITE INPUTS, AND ONE-ROW EDGE CASES
# ============================================================================

def test_brier_missing_values_one_row_and_invalid_inputs():
    """Missing values warn and align cleanly; inf/non-binary raise; N=1 never crashes on .values."""
    df_train, _ = _make_clinical_survival_cohorts(seed=11, n_train=60, n_ext=20)
    m = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE", "TRTA"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m.fit()

    # Missing value in covariate -> explicit UserWarning, matches pre-dropped frame identically
    df_na = df_train.copy()
    df_na.loc[0, "AGE"] = np.nan
    df_na.loc[1, "AVAL"] = np.nan
    with pytest.warns(UserWarning, match="Excluding 2 observation"):
        res_na = survival_brier_score(m.fitted_model, df_na, "AVAL", "EVENT", target_time=8.0, n_points=20)
    res_clean = survival_brier_score(m.fitted_model, df_na.dropna(subset=["AVAL", "EVENT", "AGE", "TRTA"]), "AVAL", "EVENT", target_time=8.0, n_points=20)
    np.testing.assert_allclose(res_na["brier_scores"], res_clean["brier_scores"], rtol=1e-12, atol=1e-12)

    # Infinite duration -> ValueError
    df_inf = df_train.copy()
    df_inf.loc[0, "AVAL"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        survival_brier_score(m.fitted_model, df_inf, "AVAL", "EVENT", target_time=8.0)

    # Non-binary event -> ValueError
    df_bad_e = df_train.copy()
    df_bad_e.loc[0, "EVENT"] = 2
    with pytest.raises(ValueError, match="binary"):
        survival_brier_score(m.fitted_model, df_bad_e, "AVAL", "EVENT", target_time=8.0)

    # One-row evaluation (E=1): no scalar .values crash; IBS undefined on single point, defined on 2+ explicit times
    one_row_evt = df_train[df_train["EVENT"] == 1].iloc[[0]].copy()
    t1 = float(one_row_evt["AVAL"].iloc[0])
    with pytest.warns(UserWarning, match="fewer than two distinct"):
        res_one_single = survival_brier_score(m.fitted_model, one_row_evt, "AVAL", "EVENT", target_time=t1)
    assert np.isfinite(res_one_single["brier_at_target"])
    assert np.isnan(res_one_single["integrated_brier_score"])

    res_one_grid = survival_brier_score(
        m.fitted_model,
        one_row_evt,
        "AVAL",
        "EVENT",
        target_time=t1,
        times=np.array([0.5 * t1, t1]),
    )
    assert np.isfinite(res_one_grid["brier_at_target"])
    assert np.isfinite(res_one_grid["integrated_brier_score"])


# ============================================================================
# 9, 10, 11, 12. HEAVY CENSORING, OUT-OF-SUPPORT, DEFAULT FALLBACK, ZERO EVENTS
# ============================================================================

def test_brier_heavy_censoring_threshold_out_of_support_and_default_fallback():
    """G(t) threshold cutoff, explicit out-of-support ValueError, and default target_time fallback."""
    # Construct deterministic heavy early censoring where G(t) drops below 0.05 before median T
    T = np.array([
        1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
        6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0,
        12.0, 14.0, 16.0, 18.0, 20.0,
    ])
    # Heavy censoring in early/mid follow-up: 20 censored before t=11, events at t=1, 3, 5, 16, 20
    E = np.array([
        1, 0, 0, 1, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 1,
    ])
    x = np.linspace(-1.0, 1.0, len(T))
    df = pd.DataFrame({"AVAL": T, "EVENT": E, "x": x})

    cph = CoxPHFitter(penalizer=0.1).fit(df, duration_col="AVAL", event_col="EVENT")
    kmf_c = KaplanMeierFitter().fit(T, 1 - E)
    # Verify G drops below 0.25 well before T_max
    assert float(kmf_c.predict(14.0)) < 0.25

    # Explicit target_time where G(t) < min_censoring_prob -> raises BrierSupportError (ValueError)
    with pytest.raises(BrierSupportError, match="min_censoring_prob"):
        survival_brier_score(cph, df, "AVAL", "EVENT", target_time=14.0, min_censoring_prob=0.25)

    # Explicit target_time exceeding follow-up horizon -> raises ValueError
    with pytest.raises(ValueError, match="horizon"):
        survival_brier_score(cph, df, "AVAL", "EVENT", target_time=50.0)

    # Explicit negative target_time -> raises ValueError
    with pytest.raises(ValueError, match="below minimum"):
        survival_brier_score(cph, df, "AVAL", "EVENT", target_time=-1.0)

    # Configurable min_censoring_prob changes upper eval_range strictly
    res_strict = survival_brier_score(cph, df, "AVAL", "EVENT", target_time=3.0, min_censoring_prob=0.50)
    res_loose = survival_brier_score(cph, df, "AVAL", "EVENT", target_time=3.0, min_censoring_prob=0.10)
    assert res_strict["eval_range"][1] < res_loose["eval_range"][1]

    # Default target_time fallback when median T (7.5) has G(median_t) < min_censoring_prob (0.60)
    median_t = float(np.median(T))
    assert float(kmf_c.predict(median_t)) < 0.60
    with pytest.warns(UserWarning, match="Default target_time.*outside valid IPCW support"):
        res_fb = survival_brier_score(
            cph,
            df,
            "AVAL",
            "EVENT",
            target_time=None,
            min_censoring_prob=0.60,
            target_time_is_explicit=False,
        )
    assert res_fb["target_time"] < median_t
    assert res_fb["eval_range"][0] <= res_fb["target_time"] <= res_fb["eval_range"][1]
    assert np.isfinite(res_fb["brier_at_target"])
    assert np.isfinite(res_fb["integrated_brier_score"])

    # Default min_censoring_prob=0.05 fallback through Survival.create(target_time=None).fit()
    # when >50% administrative censoring at T_max=28 makes median(T)==28 where G(28)==0.0
    T_admin = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0] + [28.0] * 12)
    E_admin = np.array([1,   1,   0,   1,   1,    0,    1,    1]    + [0] * 12)
    df_admin = pd.DataFrame({
        "AVAL": T_admin,
        "EVENT": E_admin,
        "x": np.linspace(-1.0, 1.0, len(T_admin)),
        "AVALU": "Days",
    })
    m_admin = isa.RAPID.create(
        data=df_admin,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["x"],
        penalizer=0.1,
    )
    assert m_admin.target_time == 28.0
    with pytest.warns(UserWarning, match="Default target_time.*outside valid IPCW support"):
        m_admin.fit()
    assert m_admin._effective_target_time < 28.0
    assert m_admin.model_info["parameters"]["effective_target_time"] == m_admin._effective_target_time
    assert np.isfinite(m_admin.metrics["brier_score"])
    assert np.isfinite(m_admin.metrics["integrated_brier_score"])


def test_brier_zero_observed_events_reports_undefined_never_zero():
    """Zero observed events raises in direct API and reports NaN (never 0.0) in Survival & external."""
    df_train, _ = _make_clinical_survival_cohorts(seed=21, n_train=40, n_ext=20)
    df_zero = df_train.copy()
    df_zero["EVENT"] = 0

    m_zero = isa.RAPID.create(
        data=df_zero,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    with pytest.warns(UserWarning, match="zero observed events"):
        m_zero.fit()

    assert np.isnan(m_zero.metrics["brier_score"])
    assert np.isnan(m_zero.metrics["integrated_brier_score"])

    with pytest.raises(BrierSupportError, match="zero observed events"):
        survival_brier_score(m_zero.fitted_model, df_zero, "AVAL", "EVENT", target_time=5.0)

    # Normal trained model validated on zero-event external cohort -> warns & NaN (never 0.0)
    m_ok = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE"],
        target_time=5.0,
        penalizer=0.1,
    )
    m_ok.fit()
    with pytest.warns(UserWarning, match="undefined"):
        ext_res = m_ok.validation(external_data=df_zero)["external"]
    assert np.isnan(ext_res["brier_score_at_target"])
    assert np.isnan(ext_res["integrated_brier_score"])
    assert "brier_note" in ext_res


# ============================================================================
# 13 & 14. EXTERNAL VALIDATION: SHIFTED CENSORING, FORMULA/CNSR, SUPPORT GUARDS
# ============================================================================

def test_external_validation_shifted_censoring_formula_and_support_contract():
    """External validation defaults to G_ext (unbiased under censoring shift), supports G_train, preserves Phase 1."""
    # Large Monte Carlo external validation with 3x heavier censoring in external cohort
    rng_tr = np.random.default_rng(123)
    n_tr = 1500
    x_tr = rng_tr.normal(0.0, 1.0, size=n_tr)
    grp_tr = rng_tr.choice(["A", "B"], size=n_tr)
    lp_tr = 0.55 * x_tr - 0.5 * (grp_tr == "B").astype(float)
    t_true_tr = rng_tr.exponential(scale=20.0 * np.exp(-lp_tr))
    c_tr = rng_tr.exponential(scale=28.0, size=n_tr)
    df_tr = pd.DataFrame({
        "AVAL": np.minimum(t_true_tr, c_tr),
        "CNSR": (t_true_tr > c_tr).astype(int),
        "x": x_tr,
        "grp": grp_tr,
        "AVALU": "Days",
    })

    rng_ex = np.random.default_rng(999)
    n_ex = 1500
    x_ex = rng_ex.normal(0.0, 1.0, size=n_ex)
    grp_ex = rng_ex.choice(["A", "B"], size=n_ex)
    lp_ex = 0.55 * x_ex - 0.5 * (grp_ex == "B").astype(float)
    t_true_ex = rng_ex.exponential(scale=20.0 * np.exp(-lp_ex))
    c_ex = rng_ex.exponential(scale=8.5, size=n_ex)  # much heavier censoring than training
    df_ex = pd.DataFrame({
        "AVAL": np.minimum(t_true_ex, c_ex),
        "CNSR": (t_true_ex > c_ex).astype(int),
        "x": x_ex,
        "grp": grp_ex,
        "AVALU": "Days",
    })
    df_ex_orig = df_ex.copy(deep=True)

    model = isa.RAPID.create(
        data=df_tr,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(grp, Treatment(reference='A')) + x",
        group_var="grp",
        target_time=8.0,
        penalizer=0.0,
    )
    model.fit()
    params_before = model.fitted_model.params_.copy()

    # Latent uncensored oracle BS on external cohort at t=8.0
    S_ex_8 = model.fitted_model.predict_survival_function(df_ex, times=[8.0]).iloc[0].to_numpy(dtype=float)
    oracle_bs_8 = float(np.mean(((t_true_ex > 8.0).astype(float) - S_ex_8) ** 2))

    # Default censoring_source="external"
    val_ext = model.validation(external_data=df_ex)["external"]
    assert val_ext["censoring_source"] == "external"
    assert val_ext["target_time"] == 8.0
    assert np.isfinite(val_ext["brier_score_at_target"])
    assert np.isfinite(val_ext["integrated_brier_score"])
    assert abs(val_ext["brier_score_at_target"] - oracle_bs_8) < 0.02

    # Explicit censoring_source="training" works and exhibits expected censoring-shift bias
    val_tr_cens = validate_survival(
        fitted_model=model.fitted_model,
        external_data=df_ex,
        duration_var="AVAL",
        event_var=model.event_var,
        target_time=8.0,
        required_columns=["grp", "x"],
        censoring_var="CNSR",
        training_categories=model._training_categories,
        censoring_source="training",
        training_data=model.model_data,
    )
    assert val_tr_cens["censoring_source"] == "training"
    assert abs(val_tr_cens["brier_score_at_target"] - oracle_bs_8) > abs(val_ext["brier_score_at_target"] - oracle_bs_8)

    # Cox model was NEVER refitted or mutated, and caller external DataFrame untouched
    pd.testing.assert_series_equal(model.fitted_model.params_, params_before)
    pd.testing.assert_frame_equal(df_ex, df_ex_orig)

    # Shorter external follow-up: warns, returns NaN without altering target_time, sets brier_note
    df_short = df_ex.copy()
    df_short["AVAL"] = np.minimum(df_short["AVAL"], 5.0)
    with pytest.warns(UserWarning, match="Returning NaN without altering target_time"):
        val_short = model.validation(external_data=df_short)["external"]
    assert val_short["target_time"] == 8.0
    assert np.isnan(val_short["brier_score_at_target"])
    assert "brier_note" in val_short and "horizon" in val_short["brier_note"].lower()
    assert np.isfinite(val_short["integrated_brier_score"])

    # Unexpected programming errors must NOT be swallowed silently
    class _BrokenModel:
        params_ = pd.Series([0.1], index=["x"])
        def score(self, df, scoring_method="concordance_index"):
            return 0.5
        def predict_survival_function(self, df, times=None):
            raise RuntimeError("unexpected programming bug")

    with pytest.raises(RuntimeError, match="unexpected programming bug"):
        validate_survival(
            fitted_model=_BrokenModel(),
            external_data=df_ex.assign(EVENT=1 - df_ex["CNSR"]),
            duration_var="AVAL",
            event_var="EVENT",
            target_time=5.0,
            required_columns=["x"],
        )


# ============================================================================
# MONTE CARLO LATENT-TIME ORACLE VALIDATION (NOT JUST FORMULA SELF-CHECK)
# ============================================================================

def test_monte_carlo_ipcw_accuracy_against_latent_uncensored_oracle():
    """Monte Carlo experiment with known latent event times validates IPCW BS & IBS vs oracle."""
    rng = np.random.default_rng(2026)
    n = 2000
    x = rng.normal(0.0, 1.0, size=n)
    rate = 0.05 * np.exp(0.65 * x)
    T_true = rng.exponential(scale=1.0 / rate)
    C_time = rng.exponential(scale=1.0 / 0.04, size=n)  # ~44% censoring
    T_obs = np.minimum(T_true, C_time)
    E_obs = (T_true <= C_time).astype(int)

    df = pd.DataFrame({"AVAL": T_obs, "EVENT": E_obs, "x": x, "AVALU": "Days"})
    model = isa.RAPID.create(
        data=df,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["x"],
        penalizer=0.0,
    )
    model.fit()

    t_grid = np.linspace(1.0, float(np.quantile(T_obs, 0.75)), 30)
    res = survival_brier_score(
        model.fitted_model,
        model.model_data,
        duration_var="AVAL",
        event_var="EVENT",
        target_time=float(t_grid[15]),
        times=t_grid,
    )

    # Latent oracle uncensored BS(t) and IBS
    S_mat = model.fitted_model.predict_survival_function(model.model_data, times=t_grid).to_numpy(dtype=float)
    oracle_bs = np.array([
        np.mean(((T_true > t).astype(float) - S_mat[j]) ** 2)
        for j, t in enumerate(t_grid)
    ])
    oracle_ibs = float(np.trapezoid(oracle_bs, t_grid) / (t_grid[-1] - t_grid[0]))

    # IPCW must closely track latent uncensored truth across the entire curve
    assert np.max(np.abs(res["brier_scores"] - oracle_bs)) < 0.015
    assert abs(res["integrated_brier_score"] - oracle_ibs) < 0.01

    # Informative Cox model must beat null marginal KM IBS on the same latent truth
    kmf_null = KaplanMeierFitter().fit(T_obs, E_obs)
    S_null = np.asarray(kmf_null.predict(t_grid), dtype=float).ravel()
    oracle_null_bs = np.array([
        np.mean(((T_true > t).astype(float) - S_null[j]) ** 2)
        for j, t in enumerate(t_grid)
    ])
    oracle_null_ibs = float(np.trapezoid(oracle_null_bs, t_grid) / (t_grid[-1] - t_grid[0]))
    assert res["integrated_brier_score"] < oracle_null_ibs


# ============================================================================
# 15, 16, 17, 18. PLOTS, PDF/PNG EXPORT, SAVE() JSON, ON-DEMAND, NO MUTATION
# ============================================================================

def test_brier_plot_parity_pdf_png_save_on_demand_and_no_mutation(tmp_path: Path, capsys, monkeypatch):
    """Plotly/Matplotlib parity, time_unit labels, PDF/PNG export, save() JSON, on-demand default, no mutation."""
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate

    df_train, _ = _make_clinical_survival_cohorts(seed=55, n_train=100, n_ext=40)
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: None)

    captured_stories = []
    orig_build = SimpleDocTemplate.build

    def _spy_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return orig_build(self, flowables, *args, **kwargs)

    monkeypatch.setattr(SimpleDocTemplate, "build", _spy_build)

    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    model.fit(calibration=True)

    # Verify fit(calibration=True) now populates brier_score cleanly
    assert "brier_score" in model.calibration
    assert np.isclose(
        model.calibration["brier_score"]["brier_at_target"],
        model.metrics["brier_score"],
        rtol=1e-12,
    )

    # Verify existing Cox coefficients & metrics match lifelines reference unmodified
    df_ref = df_train.copy()
    df_ref["_event_computed"] = 1 - df_ref["CNSR"]
    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_ref,
        duration_col="AVAL",
        event_col="_event_computed",
        formula="TRTA + AGE",
    )
    np.testing.assert_allclose(
        model.result_df["Coefficient"].to_numpy(dtype=float),
        cph_ref.summary["coef"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-12,
    )
    assert np.isclose(model.metrics["c_index"], cph_ref.concordance_index_, rtol=1e-10)
    assert np.isclose(model.metrics["aic"], cph_ref.AIC_partial_, rtol=1e-10)

    # Snapshot before plotting/reporting
    params_before = model.fitted_model.params_.copy()
    metrics_before = dict(model.metrics)

    # Metrics contain ONLY JSON-serializable scalars (no arrays/dicts)
    for k, v in model.metrics.items():
        assert isinstance(v, (int, float)), f"Metric '{k}' is not scalar: {type(v)}"
    json.dumps(model.metrics)

    # Default summary/report MUST NOT invoke on-demand brier_score
    assert "brier_score" not in model._summary_default_plots
    assert "brier_score" not in model._report_default_plots

    # Console summary displays brier_score, integrated_brier_score, and apparent-performance note
    model.summary(plots=[])
    out = capsys.readouterr().out
    assert "FIT METRICS" in out
    assert "brier_score" in out
    assert "integrated_brier_score" in out
    assert "apparent (in-sample)" in out.lower()

    # Plotly vs Matplotlib parity on on-demand brier_score plot
    fig_pl = model.plots_map["brier_score"](backend="plotly")
    fig_mp = model.plots_map["brier_score"](backend="matplotlib")
    try:
        assert isinstance(fig_pl, go.Figure)
        assert isinstance(fig_mp, plt.Figure)
        ax = fig_mp.axes[0]

        pl_x = np.asarray(fig_pl.data[0].x, dtype=float)
        pl_y = np.asarray(fig_pl.data[0].y, dtype=float)
        mp_x = np.asarray(ax.lines[0].get_xdata(), dtype=float)
        mp_y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
        np.testing.assert_allclose(pl_x, mp_x, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pl_y, mp_y, rtol=1e-12, atol=1e-12)

        # Time unit, BS, IBS, and proper constant-50% reference label (never "maximum" or "threshold")
        assert "Days" in fig_pl.layout.xaxis.title.text
        assert "Days" in ax.get_xlabel()
        assert "BS(" in fig_pl.layout.title.text and "IBS[" in fig_pl.layout.title.text
        assert "BS(" in ax.get_title() and "IBS[" in ax.get_title()
        pl_trace_names = [tr.name for tr in fig_pl.data if tr.name]
        mp_legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("Constant 50% probability reference" in s for s in pl_trace_names)
        assert any("Constant 50% probability reference" in s for s in mp_legend_labels)
        assert not any("maximum" in s.lower() or "threshold" in s.lower() for s in pl_trace_names + mp_legend_labels)

        # Unsupported target_time must NOT render a vertical line
        fig_no_vline = brier_score_plot(
            time_points=pl_x,
            brier_scores=pl_y,
            target_time=9999.0,
            time_unit="Days",
            backend="plotly",
        )
        assert len(getattr(fig_no_vline.layout, "shapes", ()) or ()) == 0
    finally:
        plt.close(fig_mp)

    # Explicit on-demand brier_score export to PNG & PDF + save() ZIP JSON round-trip
    monkeypatch.chdir(tmp_path)
    model.summary(plots=["brier_score"])
    capsys.readouterr()
    captured_stories.clear()
    model.report(format=["png", "pdf"])
    capsys.readouterr()

    pngs = list(tmp_path.glob("*brier_score*.png"))
    pdfs = list(tmp_path.glob("*.pdf"))
    assert len(pngs) == 1 and pngs[0].stat().st_size > 1000
    assert len(pdfs) == 1 and pdfs[0].stat().st_size > 2000

    story = captured_stories[0]
    para_texts = [f.text for f in story if isinstance(f, Paragraph)]
    rl_imgs = [f for f in story if isinstance(f, RLImage)]
    assert len(rl_imgs) == 1 and "brier_score" in str(rl_imgs[0].filename)
    assert not any("unavailable" in t.lower() for t in para_texts)
    assert any("apparent (in-sample)" in t.lower() for t in para_texts)

    # save() JSON round-trip
    model.save()
    saved_path = tmp_path / model.saved_filename
    assert saved_path.is_file()
    with zipfile.ZipFile(saved_path, "r") as zf:
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
    assert np.isclose(meta["key_metrics"]["brier_score"], model.metrics["brier_score"], rtol=1e-12)
    assert np.isclose(meta["key_metrics"]["integrated_brier_score"], model.metrics["integrated_brier_score"], rtol=1e-12)

    # No mutation of fitted Cox model or metrics
    pd.testing.assert_series_equal(model.fitted_model.params_, params_before)
    assert model.metrics == metrics_before



# ============================================================================
# F1: STRICT RFC 8259 JSON SERIALIZATION FOR .rapid ARCHIVE METADATA
# ============================================================================

def _parse_strict_json(raw_json: str):
    """Parse JSON strictly per RFC 8259, rejecting NaN / Infinity / -Infinity."""
    def _reject_nonstandard_constant(token: str):
        raise ValueError(f"Non-standard JSON constant found: {token}")

    return json.loads(raw_json, parse_constant=_reject_nonstandard_constant)


def test_f1_strict_rfc8259_json_serialization_survival_logistic_and_lca(tmp_path: Path, monkeypatch):
    """RAPID.save() produces strict RFC 8259 JSON (null for NaN/Inf) across Survival, Logistic, and LCA."""
    from tests.lca.synthetic_data import LCA_SYMPTOM_VARS, generate_synthetic_lca_data

    df_train, df_ext = _make_clinical_survival_cohorts(seed=77, n_train=60, n_ext=40)
    monkeypatch.chdir(tmp_path)

    # 1. Zero-event Survival model (brier_score=NaN, IBS=NaN, c_index=NaN, median_survival=inf)
    df_zero = df_train.copy()
    df_zero["EVENT"] = 0
    m_zero = isa.RAPID.create(
        data=df_zero,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_zero.fit()
    m_zero.save()
    with zipfile.ZipFile(tmp_path / m_zero.saved_filename, "r") as zf:
        raw_zero = zf.read("metadata.json").decode("utf-8")
    meta_zero = _parse_strict_json(raw_zero)
    assert meta_zero["key_metrics"]["brier_score"] is None
    assert meta_zero["key_metrics"]["integrated_brier_score"] is None
    assert meta_zero["key_metrics"]["c_index"] is None
    assert meta_zero["key_metrics"]["median_survival"] is None
    # In-memory Python metrics must NOT be mutated
    assert np.isnan(m_zero.metrics["brier_score"])
    assert np.isnan(m_zero.metrics["integrated_brier_score"])
    assert np.isinf(m_zero.metrics["median_survival"])

    # 2. Heavily censored Survival model with unreached median survival (inf) & finite Brier/IBS
    df_heavy = df_train.copy()
    df_heavy["EVENT"] = 0
    df_heavy.iloc[:6, df_heavy.columns.get_loc("EVENT")] = 1
    m_heavy = isa.RAPID.create(
        data=df_heavy,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_heavy.fit()
    assert np.isinf(m_heavy.metrics["median_survival"])
    m_heavy.save()
    with zipfile.ZipFile(tmp_path / m_heavy.saved_filename, "r") as zf:
        meta_heavy = _parse_strict_json(zf.read("metadata.json").decode("utf-8"))
    assert meta_heavy["key_metrics"]["median_survival"] is None
    assert np.isinf(m_heavy.metrics["median_survival"])

    # 3. Normal finite Survival model + unsupported external target_time (NaN in validation_log)
    m_fin = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    m_fin.fit()
    df_short = df_ext.copy()
    df_short["AVAL"] = np.minimum(df_short["AVAL"], 4.0)
    with pytest.warns(UserWarning, match="Returning NaN without altering target_time"):
        m_fin.validation(external_data=df_short)
    m_fin.save()
    with zipfile.ZipFile(tmp_path / m_fin.saved_filename, "r") as zf:
        meta_fin = _parse_strict_json(zf.read("metadata.json").decode("utf-8"))
    assert np.isclose(meta_fin["key_metrics"]["brier_score"], m_fin.metrics["brier_score"], rtol=1e-12)
    assert np.isclose(
        meta_fin["key_metrics"]["integrated_brier_score"],
        m_fin.metrics["integrated_brier_score"],
        rtol=1e-12,
    )
    ext_logged = meta_fin["validation_log"][0]["results"]["external"]
    assert ext_logged["brier_score_at_target"] is None
    assert ext_logged["target_time"] == 10.0

    # 4. Logistic model archive strict JSON
    df_log = pd.DataFrame({
        "y": df_train["EVENT"].astype(int),
        "x1": df_train["AGE"],
        "x2": (df_train["TRTA"] == "Active").astype(float),
    })
    m_log = isa.RAPID.create(data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"])
    m_log.fit()
    m_log.save()
    with zipfile.ZipFile(tmp_path / m_log.saved_filename, "r") as zf:
        meta_log = _parse_strict_json(zf.read("metadata.json").decode("utf-8"))
    assert meta_log["model_type"] == "logistic"
    assert np.isclose(meta_log["key_metrics"]["brier_score"], m_log.metrics["brier_score"], rtol=1e-12)

    # 5. LCA model archive strict JSON (k=1 has NaN relative_entropy / occ_k_min in metrics if ref_k=1)
    df_lca = generate_synthetic_lca_data(n_samples=80, seed=42)
    m_lca = isa.RAPID.create(
        data=df_lca,
        model="lca",
        measurement_vars=LCA_SYMPTOM_VARS,
        n_init=2,
        max_iter=150,
        random_seed=42,
    )
    m_lca.fit(bootstrap=False, param_grid={"n_clusters": [1, 2]})
    m_lca.save()
    with zipfile.ZipFile(tmp_path / m_lca.saved_filename, "r") as zf:
        meta_lca = _parse_strict_json(zf.read("metadata.json").decode("utf-8"))
    assert meta_lca["model_type"] == "lca"


# ============================================================================
# F2: IBS INTEGRATION INTERVAL VISIBILITY & MATCHED EXTERNAL COMPARISON GRIDS
# ============================================================================

def test_f2_ibs_interval_visibility_and_matched_vs_unmatched_external_grids(
    tmp_path: Path, capsys, monkeypatch
):
    """Training brier_eval_range exposed in model_info/FIT METRICS; external matched/unmatched grids respected."""
    from reportlab.platypus import SimpleDocTemplate, Table

    df_train, df_ext = _make_clinical_survival_cohorts(seed=88, n_train=120, n_ext=100)
    captured_stories = []
    orig_build = SimpleDocTemplate.build

    def _spy_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return orig_build(self, flowables, *args, **kwargs)

    monkeypatch.setattr(SimpleDocTemplate, "build", _spy_build)

    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        target_time=10.0,
        penalizer=0.1,
    )
    model.fit()

    # Training interval recorded in model_info["parameters"], while model.metrics stays scalar-only
    eval_range = model.model_info["parameters"]["brier_eval_range"]
    assert eval_range == model._brier_results["eval_range"]
    assert "brier_eval_range" not in model.metrics

    # Console FIT METRICS & PDF Fit Metrics display integration interval alongside IBS
    model.summary(plots=[])
    out = capsys.readouterr().out
    assert "integrated_brier_score [" in out
    assert "Days]" in out

    monkeypatch.chdir(tmp_path)
    captured_stories.clear()
    model.report(format=["pdf"])
    capsys.readouterr()
    tables = [f for f in captured_stories[0] if isinstance(f, Table)]
    table_cells = [str(cell) for tbl in tables for row in tbl._cellvalues for cell in row]
    assert any("integrated_brier_score [" in c and "Days]" in c for c in table_cells)

    # Matched grid comparison: shared supported grid across training and external cohorts
    train_max = model._brier_results["eval_range"][1]
    shared_grid = np.linspace(2.0, min(14.0, train_max), 25)
    train_on_grid = survival_brier_score(
        model.fitted_model,
        model.model_data,
        duration_var=model.duration_var,
        event_var=model.event_var,
        target_time=10.0,
        times=shared_grid,
    )
    ext_matched = model.validation(external_data=df_ext, times=shared_grid)["external"]
    assert ext_matched["brier_grid_matched"] is True
    assert ext_matched["brier_eval_range"] == (float(shared_grid[0]), float(shared_grid[-1]))
    assert ext_matched["brier_n_points"] == len(shared_grid)
    assert np.isfinite(ext_matched["integrated_brier_score"])

    # Independent hand-coded Graf IPCW IBS check on exact matched grid
    S_ext = model.fitted_model.predict_survival_function(df_ext, times=shared_grid).to_numpy(dtype=float)
    T_ext = df_ext["AVAL"].to_numpy(dtype=float)
    E_ext = (1 - df_ext["CNSR"]).to_numpy(dtype=int)
    ref_bs_ext = _independent_graf_ipcw(T_ext, E_ext, S_ext, shared_grid, use_left_limit_for_events=True)
    ref_ibs_ext = float(np.trapezoid(ref_bs_ext, shared_grid) / (shared_grid[-1] - shared_grid[0]))
    assert np.isclose(ext_matched["integrated_brier_score"], ref_ibs_ext, rtol=1e-12, atol=1e-12)
    assert train_on_grid["eval_range"] == ext_matched["brier_eval_range"]

    # Unsupported requested comparison grid: warns and returns NaN (never silently truncates!)
    df_ext_short = df_ext.copy()
    df_ext_short["AVAL"] = np.minimum(df_ext_short["AVAL"], 6.0)
    with pytest.warns(UserWarning, match="without altering target_time or truncating"):
        ext_unmatched = model.validation(external_data=df_ext_short, times=shared_grid)["external"]
    assert ext_unmatched["brier_grid_matched"] is False
    assert np.isnan(ext_unmatched["integrated_brier_score"])
    assert np.isnan(ext_unmatched["brier_score_at_target"])
    assert "brier_note" in ext_unmatched

    # External follow-up LONGER than training Cox baseline horizon: target_time > t_max_train rejected
    t_max_train = float(model.fitted_model.baseline_survival_.index.max())
    df_ext_long = df_ext.copy()
    df_ext_long["AVAL"] = df_ext_long["AVAL"] * 3.0
    with pytest.warns(UserWarning, match="horizon"):
        val_beyond_cox = validate_survival(
            fitted_model=model.fitted_model,
            external_data=df_ext_long,
            duration_var="AVAL",
            event_var=model.event_var,
            target_time=t_max_train + 5.0,
            required_columns=["TRTA", "AGE"],
            censoring_var="CNSR",
            training_categories=model._training_categories,
        )
    assert val_beyond_cox["target_time"] == t_max_train + 5.0
    assert np.isnan(val_beyond_cox["brier_score_at_target"])
    assert "baseline survival horizon" in val_beyond_cox["brier_note"].lower()


# ============================================================================
# F3: CACHED TRAINING BRIER REUSE & REFIT INVALIDATION
# ============================================================================

def test_f3_brier_plot_and_calibration_reuse_cache_and_refit_invalidates(monkeypatch):
    """Plotting and calibration reuse cached _brier_results; no duplicate calls/warnings; refit refreshes."""
    import isaric.modelevaluation.calibration as cal_mod

    T_admin = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0] + [28.0] * 12)
    E_admin = np.array([1,   1,   0,   1,   1,    0,    1,    1]    + [0] * 12)
    df_admin = pd.DataFrame({
        "AVAL": T_admin,
        "EVENT": E_admin,
        "x": np.linspace(-1.0, 1.0, len(T_admin)),
        "AVALU": "Days",
    })

    m = isa.RAPID.create(
        data=df_admin,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["x"],
        penalizer=0.1,
    )
    with pytest.warns(UserWarning, match="Default target_time.*outside valid IPCW support"):
        m.fit(calibration=True)

    # Spy on survival_brier_score AFTER fit()
    call_count = {"n": 0}
    orig_sbs = cal_mod.survival_brier_score

    def _counting_sbs(*args, **kwargs):
        call_count["n"] += 1
        return orig_sbs(*args, **kwargs)

    monkeypatch.setattr(cal_mod, "survival_brier_score", _counting_sbs)

    # Plotting in both backends & _calibration_curve must NOT recompute or re-warn
    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        fig_pl = m.plots_map["brier_score"](backend="plotly")
        fig_mp = m.plots_map["brier_score"](backend="matplotlib")
        cal_out = m._calibration_curve()
    plt.close(fig_mp)

    assert call_count["n"] == 0, "Expected cached _brier_results reuse without recomputation"
    assert not any("Default target_time" in str(w.message) for w in plot_warnings)
    np.testing.assert_array_equal(np.asarray(fig_pl.data[0].y, dtype=float), m._brier_results["brier_scores"])
    assert cal_out["brier_score"] is m._brier_results

    # External validation must NEVER reuse training cache
    m.validation(external_data=df_admin)
    assert call_count["n"] >= 1

    # Refitting invalidates and refreshes cache cleanly
    calls_before_refit = call_count["n"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit()
    assert call_count["n"] == calls_before_refit + 1


# ============================================================================
# F4 & F5: MISSING REQUIRED PREDICTOR VALIDATION & EXPLICIT TIMES + IMPLICIT TARGET
# ============================================================================

def test_f4_missing_required_predictors_raise_informative_value_error():
    """Dropping required numeric, categorical, interaction, or strata predictor raises clean ValueError."""
    df_train, _ = _make_clinical_survival_cohorts(seed=33, n_train=60, n_ext=20)

    # 1. Formula with Treatment contrast + numeric covariate
    cph_cat = CoxPHFitter(penalizer=0.1).fit(
        df_train,
        duration_col="AVAL",
        event_col="EVENT",
        formula="C(TRTA, Treatment(reference='Control')) + AGE",
    )
    with pytest.raises(ValueError, match="missing required column.*AGE"):
        survival_brier_score(cph_cat, df_train.drop(columns=["AGE"]), "AVAL", "EVENT", target_time=10.0)
    with pytest.raises(ValueError, match="missing required column.*TRTA"):
        survival_brier_score(cph_cat, df_train.drop(columns=["TRTA"]), "AVAL", "EVENT", target_time=10.0)

    # 2. Interaction formula
    cph_inter = CoxPHFitter(penalizer=0.1).fit(
        df_train,
        duration_col="AVAL",
        event_col="EVENT",
        formula="TRTA * AGE",
    )
    with pytest.raises(ValueError, match="missing required column.*AGE"):
        survival_brier_score(cph_inter, df_train.drop(columns=["AGE"]), "AVAL", "EVENT", target_time=10.0)

    # 3. Stratified Cox model
    cph_strat = CoxPHFitter(penalizer=0.1).fit(
        df_train[["AVAL", "EVENT", "AGE", "TRTA"]],
        duration_col="AVAL",
        event_col="EVENT",
        strata=["TRTA"],
    )
    with pytest.raises(ValueError, match="missing required column.*TRTA"):
        survival_brier_score(cph_strat, df_train.drop(columns=["TRTA"]), "AVAL", "EVENT", target_time=10.0)


def test_f5_explicit_times_with_implicit_target_time_stays_inside_eval_range():
    """times=[4.0, 8.0] with median(T) > 8 selects knot inside [4, 8]; median inside range is preferred."""
    df = pd.DataFrame({
        "AVAL": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        "EVENT": [1, 0, 1, 1, 0, 1, 0, 1, 1, 0],
        "AGE": [50.0, 60.0, 55.0, 65.0, 52.0, 62.0, 58.0, 68.0, 51.0, 61.0],
    })
    assert float(df["AVAL"].median()) == 11.0
    cph = CoxPHFitter(penalizer=0.1).fit(df, duration_col="AVAL", event_col="EVENT")

    # Median (11.0) > upper grid bound (8.0) -> selects valid knot inside [4.0, 8.0]
    res_out = survival_brier_score(
        cph, df, "AVAL", "EVENT", target_time=None, times=np.array([4.0, 8.0])
    )
    assert res_out["eval_range"] == (4.0, 8.0)
    assert 4.0 <= res_out["target_time"] <= 8.0
    assert res_out["target_time"] in res_out["time_points"]
    assert np.all(np.diff(res_out["time_points"]) > 0.0)
    assert res_out["brier_score"] == res_out["brier_at_target"]

    # Median (11.0) strictly inside [2.0, 16.0] -> prefers median (11.0) and includes it cleanly
    res_in = survival_brier_score(
        cph, df, "AVAL", "EVENT", target_time=None, times=np.array([2.0, 6.0, 16.0])
    )
    assert res_in["eval_range"] == (2.0, 16.0)
    assert res_in["target_time"] == 11.0
    assert np.any(np.isclose(res_in["time_points"], 11.0, atol=1e-12))
    assert np.all(np.diff(res_in["time_points"]) > 0.0)


# ============================================================================
# F6: ADDITIONAL REGRESSION COVERAGE (MATPLOTLIB NO-VLINE, EXTERNAL NA CNSR, PLOTS=[])
# ============================================================================

def test_f6_matplotlib_no_vline_external_missing_cnsr_and_empty_plots_report(
    tmp_path: Path, capsys, monkeypatch
):
    """Matplotlib suppresses unsupported target vline; external missing CNSR/AGE aligns; plots=[] yields 0 figures."""
    from reportlab.platypus import Image as RLImage, SimpleDocTemplate

    # 1. Matplotlib unsupported target_time suppresses vertical reference line
    fig_mp = brier_score_plot(
        time_points=np.array([2.0, 5.0, 10.0]),
        brier_scores=np.array([0.08, 0.14, 0.19]),
        target_time=9999.0,
        time_unit="Days",
        backend="matplotlib",
    )
    try:
        ax = fig_mp.axes[0]
        labels = [line.get_label() for line in ax.lines]
        assert not any("Target" in lbl for lbl in labels)
    finally:
        plt.close(fig_mp)

    # 2. External validation with missing CNSR and missing required covariate AGE
    df_train, df_ext = _make_clinical_survival_cohorts(seed=66, n_train=80, n_ext=40)
    m = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        target_time=8.0,
        penalizer=0.1,
    )
    m.fit()

    df_ext_na = df_ext.drop(columns=["EVENT"]).copy()
    df_ext_na.iloc[0, df_ext_na.columns.get_loc("CNSR")] = np.nan
    df_ext_na.iloc[1, df_ext_na.columns.get_loc("AGE")] = np.nan
    with pytest.warns(UserWarning, match="Excluding 2 external validation observation"):
        val_na = m.validation(external_data=df_ext_na)["external"]
    df_ext_clean = df_ext_na.dropna(subset=["AVAL", "CNSR", "TRTA", "AGE"])
    val_clean = m.validation(external_data=df_ext_clean)["external"]
    assert val_na["n_samples"] == len(df_ext_clean)
    assert val_na["n_events"] == int((1 - df_ext_clean["CNSR"]).sum())
    assert np.isclose(val_na["c_index"], val_clean["c_index"], rtol=1e-12)
    assert np.isclose(val_na["brier_score_at_target"], val_clean["brier_score_at_target"], rtol=1e-12)

    # 3. summary(plots=[]) -> report(format=["png", "pdf"]) exports ZERO figures
    captured_stories = []
    orig_build = SimpleDocTemplate.build

    def _spy_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return orig_build(self, flowables, *args, **kwargs)

    monkeypatch.setattr(SimpleDocTemplate, "build", _spy_build)
    monkeypatch.chdir(tmp_path)
    m.summary(plots=[])
    capsys.readouterr()
    m.report(format=["png", "pdf"])
    capsys.readouterr()

    assert len(list(tmp_path.glob("*.png"))) == 0
    pdfs = list(tmp_path.glob("*.pdf"))
    assert len(pdfs) == 1
    rl_imgs = [f for f in captured_stories[0] if isinstance(f, RLImage)]
    assert len(rl_imgs) == 0
