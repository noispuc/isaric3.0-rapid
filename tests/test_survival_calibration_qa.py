"""
Independent scientific validation tests for horizon-specific grouped
Kaplan-Meier survival calibration (`survival_calibration`, `calibration_plot`,
and `Survival` pipeline integration).
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter

import isaric as isa
from isaric.modelevaluation.calibration import (
    SurvivalCalibrationError,
    _evaluate_km_survival,
    survival_calibration,
)
from isaric.visualization.survivalcurves import calibration_plot


def _simulate_cox_cohort(
    n: int = 400,
    seed: int = 101,
    beta_x1: float = 0.9,
    beta_x2: float = -0.6,
    base_rate: float = 0.04,
    censor_low: float = 12.0,
    censor_high: float = 45.0,
) -> pd.DataFrame:
    """Simulate a controlled Weibull/Exponential proportional hazards cohort."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.binomial(1, 0.5, size=n).astype(float)
    linpred = beta_x1 * x1 + beta_x2 * x2
    rate = base_rate * np.exp(linpred)
    t_event = rng.exponential(1.0 / rate)
    t_censor = rng.uniform(censor_low, censor_high, size=n)
    duration = np.minimum(t_event, t_censor)
    event = (t_event <= t_censor).astype(int)
    return pd.DataFrame({
        "time": duration,
        "event": event,
        "x1": x1,
        "x2": x2,
    })


class _CustomPredModel:
    """Minimal Cox-compatible wrapper returning arbitrary survival probabilities."""

    def __init__(self, probs_fn):
        self._probs_fn = probs_fn

    def predict_survival_function(self, df: pd.DataFrame, times):
        t_list = list(times)
        probs = np.asarray(self._probs_fn(df), dtype=float)
        data = np.tile(probs, (len(t_list), 1))
        return pd.DataFrame(data, index=t_list, columns=df.index)


# ============================================================================
# 1. CONTROLLED COX SIMULATION & INDEPENDENT KAPLAN-MEIER REFERENCE
# ============================================================================

def test_survival_calibration_grouped_km_matches_independent_reference():
    """
    Verify grouped survival calibration:
    - Predicted survival increases monotonically across groups.
    - Observed survival is genuinely computed per group (NOT a repeated cohort scalar).
    - Every group's observed survival and Greenwood CI matches independent
      lifelines KaplanMeierFitter evaluated on the exact same group members.
    """
    df = _simulate_cox_cohort(n=450, seed=42)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")
    t_star = 15.0

    res = survival_calibration(
        cph,
        df,
        duration_var="time",
        event_var="event",
        target_time=t_star,
        n_groups=5,
        min_group_size=5,
        scale="survival",
        evaluation_type="apparent",
    )

    assert res["n_groups_requested"] == 5
    assert res["n_groups_formed"] == 5
    assert res["n_groups_estimated"] == 5
    assert res["n_groups_dropped"] == 0
    assert int(np.sum(res["group_sizes"])) == len(df)
    assert res["evaluation_type"] == "apparent"
    assert res["scale"] == "survival"

    # Strict ordering of predicted survival across quintiles
    pred = res["predicted_survival"]
    obs = res["observed_survival"]
    assert np.all(np.diff(pred) > 0.0)

    # Observed KM must vary substantially across risk strata (never repeated scalar)
    assert np.ptp(obs) > 0.25
    assert len(np.unique(np.round(obs, 6))) >= 4

    # Independent per-group Kaplan-Meier verification
    ind_pred = cph.predict_survival_function(df, times=[t_star]).iloc[0].to_numpy(dtype=float)
    codes = pd.qcut(ind_pred, q=5, labels=False, duplicates="drop")
    for g_idx, code in enumerate(sorted(np.unique(codes))):
        mask = codes == code
        kmf = KaplanMeierFitter(alpha=0.05)
        kmf.fit(df["time"].to_numpy()[mask], event_observed=df["event"].to_numpy()[mask])
        expected_s = float(_evaluate_km_survival(kmf, np.array([t_star]), side="right")[0])
        ci_df = kmf.confidence_interval_
        ci_idx = int(np.searchsorted(ci_df.index.to_numpy(dtype=float), t_star, side="right")) - 1
        expected_lo = float(ci_df.iloc[ci_idx, 0])
        expected_hi = float(ci_df.iloc[ci_idx, 1])

        assert res["group_sizes"][g_idx] == int(np.sum(mask))
        assert np.isclose(pred[g_idx], float(np.mean(ind_pred[mask])), atol=1e-12)
        assert np.isclose(obs[g_idx], expected_s, atol=1e-12)
        assert np.isclose(res["observed_ci_lower"][g_idx], expected_lo, atol=1e-12)
        assert np.isclose(res["observed_ci_upper"][g_idx], expected_hi, atol=1e-12)


def test_survival_calibration_well_calibrated_and_external_vs_apparent():
    """
    Well-calibrated Cox model evaluated on both training (apparent) and
    independent external data shows small calibration error across groups
    and cleanly preserves apparent vs external metadata.
    """
    train_df = _simulate_cox_cohort(n=900, seed=10)
    ext_df = _simulate_cox_cohort(n=900, seed=20)
    cph = CoxPHFitter(penalizer=0.001)
    cph.fit(train_df, duration_col="time", event_col="event")
    t_star = 15.0

    app = survival_calibration(
        cph, train_df, "time", "event", target_time=t_star,
        n_groups=5, evaluation_type="apparent",
    )
    ext = survival_calibration(
        cph, ext_df, "time", "event", target_time=t_star,
        n_groups=5, evaluation_type="external",
    )

    assert app["evaluation_type"] == "apparent"
    assert ext["evaluation_type"] == "external"
    assert app["mean_abs_calibration_error"] < 0.05
    assert ext["mean_abs_calibration_error"] < 0.06
    # Observed KM values follow the same increasing trend as predicted survival
    assert np.corrcoef(ext["predicted_survival"], ext["observed_survival"])[0, 1] > 0.95


def test_survival_calibration_detects_deliberate_miscalibration():
    """Deliberately miscalibrated (shifted or inverted) predictions show large error."""
    df = _simulate_cox_cohort(n=500, seed=77)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")
    t_star = 15.0

    true_pred = cph.predict_survival_function(df, times=[t_star]).iloc[0].to_numpy(dtype=float)

    # 1. Systematically optimistic predictions (shifted up by +0.30, clipped to [0.05, 0.99])
    shifted_model = _CustomPredModel(lambda d: np.clip(true_pred + 0.30, 0.05, 0.99))
    res_shifted = survival_calibration(
        shifted_model, df, "time", "event", target_time=t_star, n_groups=5,
        evaluation_type="external",
    )
    assert res_shifted["mean_abs_calibration_error"] > 0.18
    assert np.all(res_shifted["predicted_survival"] > res_shifted["observed_survival"])

    # 2. Inverted predictions (1 - true_pred)
    inverted_model = _CustomPredModel(lambda d: 1.0 - true_pred)
    res_inv = survival_calibration(
        inverted_model, df, "time", "event", target_time=t_star, n_groups=5,
        evaluation_type="external",
    )
    assert res_inv["mean_abs_calibration_error"] > 0.20
    assert np.corrcoef(res_inv["predicted_survival"], res_inv["observed_survival"])[0, 1] < -0.80


def test_survival_calibration_risk_scale_consistency():
    """Risk scale converts both axes and CI bounds consistently via 1 - S(t*)."""
    df = _simulate_cox_cohort(n=350, seed=55)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")
    t_star = 15.0

    res_s = survival_calibration(cph, df, "time", "event", target_time=t_star, scale="survival")
    res_r = survival_calibration(cph, df, "time", "event", target_time=t_star, scale="risk")

    assert np.allclose(res_r["predicted"], 1.0 - res_s["predicted_survival"])
    assert np.allclose(res_r["observed"], 1.0 - res_s["observed_survival"])
    assert np.allclose(res_r["ci_lower"], 1.0 - res_s["observed_ci_upper"])
    assert np.allclose(res_r["ci_upper"], 1.0 - res_s["observed_ci_lower"])
    assert np.array_equal(res_r["group_sizes"], res_s["group_sizes"])


# ============================================================================
# 2. STATISTICAL SAFEGUARDS & EDGE CASES
# ============================================================================

def test_survival_calibration_n0_n1_and_very_small_datasets():
    """N=0, N=1, and N < min_group_size raise SurvivalCalibrationError cleanly."""
    df = _simulate_cox_cohort(n=120, seed=12)
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(df, duration_col="time", event_col="event")

    with pytest.raises(SurvivalCalibrationError, match="empty|N=0"):
        survival_calibration(cph, df.iloc[:0], "time", "event", target_time=10.0)

    # N=1 must NOT crash with AttributeError on .squeeze()
    with pytest.raises(SurvivalCalibrationError, match="N=1"):
        survival_calibration(cph, df.iloc[:1], "time", "event", target_time=10.0)

    # Very small N < min_group_size
    with pytest.raises(SurvivalCalibrationError, match="min_group_size"):
        survival_calibration(cph, df.iloc[:4], "time", "event", target_time=10.0, min_group_size=5)

    # Small dataset (N=12) reduces requested n_groups=5 -> 2 cleanly with warning
    small_df = df.iloc[:12].copy()
    small_df.iloc[0, small_df.columns.get_loc("event")] = 1
    small_df["time"] = np.linspace(5.0, 25.0, 12)
    with pytest.warns(UserWarning, match="Reduced survival calibration groups"):
        res_small = survival_calibration(
            cph, small_df, "time", "event", target_time=10.0, n_groups=5, min_group_size=5
        )
    assert res_small["n_groups_formed"] == 2
    assert res_small["n_groups_estimated"] == 2


def test_survival_calibration_duplicate_and_constant_predictions():
    """Handles binary/tied predictions without splitting identical values."""
    df = _simulate_cox_cohort(n=200, seed=31)
    # Binary-only predictor yields exactly 2 unique survival probabilities
    cph_bin = CoxPHFitter(penalizer=0.01)
    cph_bin.fit(df[["time", "event", "x2"]], duration_col="time", event_col="event")

    with pytest.warns(UserWarning, match="unique predicted probability"):
        res_bin = survival_calibration(
            cph_bin, df[["time", "event", "x2"]], "time", "event", target_time=15.0, n_groups=5
        )
    assert res_bin["n_groups_formed"] == 2
    assert res_bin["n_groups_estimated"] == 2
    assert int(np.sum(res_bin["group_sizes"])) == len(df)

    # Constant predictions yield 1 group with calibration-in-the-large warning
    const_model = _CustomPredModel(lambda d: np.full(len(d), 0.7))
    with pytest.warns(UserWarning, match="Only 1 calibration group"):
        res_const = survival_calibration(
            const_model, df, "time", "event", target_time=15.0, n_groups=5
        )
    assert res_const["n_groups_formed"] == 1
    assert res_const["n_groups_estimated"] == 1
    assert len(res_const["predicted_survival"]) == 1


def test_survival_calibration_zero_events_cohort_and_zero_event_group():
    """
    - Cohort with 0 total events raises SurvivalCalibrationError.
    - Individual low-risk group with 0 events by target_time keeps valid KM=1.0
      and leaves degenerate Greenwood CI as NaN (not fabricated).
    """
    df = _simulate_cox_cohort(n=150, seed=44)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")

    # Whole cohort has zero events
    df_zero = df.copy()
    df_zero["event"] = 0
    with pytest.raises(SurvivalCalibrationError, match="zero observed events"):
        survival_calibration(cph, df_zero, "time", "event", target_time=10.0)

    # Low-risk group has 0 events by horizon while high-risk group has events
    df_split = pd.DataFrame({
        "time": np.concatenate([np.full(30, 20.0), np.linspace(2.0, 25.0, 30)]),
        "event": np.concatenate([np.zeros(30, dtype=int), np.ones(30, dtype=int)]),
        "risk": np.concatenate([np.zeros(30), np.ones(30)]),
    })
    split_model = _CustomPredModel(
        lambda d: np.where(d["risk"].to_numpy() == 0, 0.95, 0.40)
    )
    with pytest.warns(UserWarning, match="Reduced survival calibration groups"):
        res = survival_calibration(
            split_model, df_split, "time", "event", target_time=10.0, n_groups=5
        )
    assert res["n_groups_estimated"] == 2
    # High-survival group (index 1, pred=0.95) has 0 events -> KM=1.0, CI is NaN
    assert np.isclose(res["observed_survival"][1], 1.0)
    assert np.isnan(res["observed_ci_lower"][1])
    assert np.isnan(res["observed_ci_upper"][1])
    # Low-survival group (index 0, pred=0.40) has interior KM and finite CI
    assert 0.0 < res["observed_survival"][0] < 1.0
    assert np.isfinite(res["observed_ci_lower"][0])
    assert np.isfinite(res["observed_ci_upper"][0])


def test_survival_calibration_heavy_censoring_and_unsupported_horizons():
    """
    - Horizon beyond max(T) or <= 0 or NaN raises SurvivalCalibrationError.
    - Group whose follow-up ends before target_time with censoring is dropped
      as undefined KM (never flat-extrapolated).
    """
    df = _simulate_cox_cohort(n=120, seed=19)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")

    for bad_t in (0.0, -5.0, np.nan, np.inf, float(df["time"].max()) + 1.0):
        with pytest.raises(SurvivalCalibrationError):
            survival_calibration(cph, df, "time", "event", target_time=bad_t)

    # Construct 2 groups: group A censored early (max T=8 < target_time=15),
    # group B followed past target_time=15.
    df_cens = pd.DataFrame({
        "time": np.concatenate([
            np.linspace(1.0, 8.0, 25),     # group A: all censored or ended by t=8 (last censored)
            np.linspace(2.0, 30.0, 25),    # group B: followed to t=30
        ]),
        "event": np.concatenate([
            np.array([1] * 5 + [0] * 20, dtype=int),
            np.array([1, 0] * 12 + [1], dtype=int),
        ]),
        "grp": np.concatenate([np.zeros(25), np.ones(25)]),
    })
    grp_model = _CustomPredModel(
        lambda d: np.where(d["grp"].to_numpy() == 0, 0.35, 0.75)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = survival_calibration(
            grp_model, df_cens, "time", "event", target_time=15.0, n_groups=2
        )
    assert res["n_groups_formed"] == 2
    assert res["n_groups_estimated"] == 1
    assert res["n_groups_dropped"] == 1
    assert any("Omitting undefined KM point" in str(w.message) for w in caught)
    assert list(res["group_table"]["km_supported"]) == [False, True]
    assert np.isnan(res["group_table"].loc[0, "observed_survival"])


def test_survival_calibration_invalid_probabilities_rejected():
    """Non-finite or out-of-[0, 1] predicted survival probabilities raise error."""
    df = _simulate_cox_cohort(n=60, seed=99)

    nan_model = _CustomPredModel(lambda d: np.where(np.arange(len(d)) == 0, np.nan, 0.5))
    with pytest.raises(SurvivalCalibrationError, match="non-finite"):
        survival_calibration(nan_model, df, "time", "event", target_time=10.0)

    oob_model = _CustomPredModel(lambda d: np.full(len(d), 1.25))
    with pytest.raises(SurvivalCalibrationError, match=r"\[0, 1\]"):
        survival_calibration(oob_model, df, "time", "event", target_time=10.0)


@pytest.mark.parametrize("n_groups", [3, 5, 10])
def test_survival_calibration_multiple_group_counts(n_groups):
    """Calibration cleanly supports multiple group counts (3, 5, 10)."""
    df = _simulate_cox_cohort(n=500, seed=61)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")

    res = survival_calibration(
        cph, df, "time", "event", target_time=15.0, n_groups=n_groups
    )
    assert res["n_groups_requested"] == n_groups
    assert res["n_groups_estimated"] == n_groups
    assert len(res["predicted_survival"]) == n_groups
    assert len(res["observed_survival"]) == n_groups
    assert int(np.sum(res["group_sizes"])) == len(df)


# ============================================================================
# 3. VISUALIZATION PARITY & PIPELINE IMMUTABILITY
# ============================================================================

def test_calibration_plot_plotly_and_matplotlib_parity():
    """Both backends render grouped KM points, 45-degree diagonal, and honest titles."""
    df = _simulate_cox_cohort(n=300, seed=23)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, duration_col="time", event_col="event")

    res = survival_calibration(
        cph, df, "time", "event", target_time=15.0, n_groups=5, evaluation_type="external"
    )

    fig_p = calibration_plot(
        predicted_survival=res["predicted"],
        observed_survival=res["observed"],
        target_time=res["target_time"],
        observed_ci_lower=res["ci_lower"],
        observed_ci_upper=res["ci_upper"],
        group_sizes=res["group_sizes"],
        scale=res["scale"],
        evaluation_type="external",
        n_groups_requested=5,
        time_unit="days",
        backend="plotly",
    )
    assert isinstance(fig_p, go.Figure)
    assert "External Validation" in (fig_p.layout.title.text or "")
    assert "5 Groups" in (fig_p.layout.title.text or "")
    trace_names = [t.name for t in fig_p.data]
    assert "Patients" not in trace_names
    assert any("Perfect calibration" in (n or "") for n in trace_names)
    assert any("Grouped KM" in (n or "") for n in trace_names)
    grp_trace = [t for t in fig_p.data if "Grouped KM" in (t.name or "")][0]
    assert len(grp_trace.x) == 5

    fig_m = calibration_plot(
        predicted_survival=res["predicted"],
        observed_survival=res["observed"],
        target_time=res["target_time"],
        observed_ci_lower=res["ci_lower"],
        observed_ci_upper=res["ci_upper"],
        group_sizes=res["group_sizes"],
        scale=res["scale"],
        evaluation_type="external",
        n_groups_requested=5,
        time_unit="days",
        backend="matplotlib",
    )
    try:
        assert isinstance(fig_m, plt.Figure)
        ax = fig_m.axes[0]
        assert "External Validation" in ax.get_title()
        legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Patients" not in legend_labels
        assert any("Grouped KM" in lbl for lbl in legend_labels)
        assert any("Perfect calibration" in lbl for lbl in legend_labels)
    finally:
        plt.close(fig_m)


def test_rapid_survival_calibration_pipeline_and_immutability(monkeypatch):
    """
    End-to-end Survival.fit(calibration=True) and summary(plots=['calibration_plot'])
    produce grouped KM calibration and NEVER mutate or refit fitted_model.
    """
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: shown.append(self))

    df = _simulate_cox_cohort(n=250, seed=88)
    model = isa.RAPID.create(
        data=df,
        model="survival",
        duration_var="time",
        event_var="event",
        independent_vars=["x1", "x2"],
        target_time=15.0,
    )
    model.fit(calibration=True)

    params_before = model.fitted_model.params_.copy()
    bch_before = model.fitted_model.baseline_cumulative_hazard_.copy()
    c_idx_before = float(model.fitted_model.concordance_index_)

    assert "calibration" in model.calibration
    cal = model.calibration["calibration"]
    assert cal["evaluation_type"] == "apparent"
    assert cal["n_groups_estimated"] == 5
    assert np.ptp(cal["observed_survival"]) > 0.1

    model.summary(plots=["calibration_plot"])
    assert len(shown) == 1
    assert "Apparent" in (shown[0].layout.title.text or "")

    # Also verify matplotlib backend rendering
    fig_mpl = model._calibration_plot(backend="matplotlib")
    plt.close(fig_mpl)

    # Strict fitted-model immutability check
    assert model.fitted_model.params_.equals(params_before)
    assert model.fitted_model.baseline_cumulative_hazard_.equals(bch_before)
    assert float(model.fitted_model.concordance_index_) == c_idx_before
