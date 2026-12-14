"""Phase 1 QA regression tests for Survival Analysis (SURV-P1, SURV-P3, SURV-P4)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

import isaric as isa
from isaric.visualization.survivalcurves import compare_survival_curves


def _make_survival_dataset(seed: int = 123, n_per_arm: int = 180):
    rng = np.random.default_rng(seed)
    trta = np.array(["Treatment 1"] * n_per_arm + ["Treatment 2"] * n_per_arm)
    age = rng.normal(60.0, 10.0, size=2 * n_per_arm)
    t1 = rng.exponential(scale=75.0, size=n_per_arm)
    t2 = rng.exponential(scale=250.0, size=n_per_arm)
    true_time = np.concatenate([t1, t2])
    censor_time = rng.uniform(50.0, 340.0, size=2 * n_per_arm)
    aval = np.minimum(true_time, censor_time)
    event = (true_time <= censor_time).astype(int)
    cnsr = 1 - event  # CDISC ADTTE convention: 1=censored, 0=event

    df = pd.DataFrame({
        "AVAL": aval,
        "CNSR": cnsr,
        "EVENT": event,
        "TRTA": trta,
        "AGE": age,
        "AVALU": "DAYS",
    })
    return df.iloc[::2].reset_index(drop=True), df.iloc[1::2].reset_index(drop=True)


def test_survival_stratified_km_curves_distinct_and_match_lifelines(tmp_path: Path, monkeypatch):
    """SURV-P3: compare_survival_curves renders distinct step curves matching lifelines exactly."""
    df_train, _ = _make_survival_dataset()

    # Independent lifelines reference per arm
    km_ref = {}
    for arm in ["Treatment 1", "Treatment 2"]:
        sub = df_train[df_train["TRTA"] == arm]
        km_ref[arm] = KaplanMeierFitter().fit(
            sub["AVAL"],
            event_observed=1 - sub["CNSR"],
            label=arm,
        )
    lr_ref = logrank_test(
        df_train.loc[df_train["TRTA"] == "Treatment 1", "AVAL"],
        df_train.loc[df_train["TRTA"] == "Treatment 2", "AVAL"],
        event_observed_A=1 - df_train.loc[df_train["TRTA"] == "Treatment 1", "CNSR"],
        event_observed_B=1 - df_train.loc[df_train["TRTA"] == "Treatment 2", "CNSR"],
    )

    # 1. Fit RAPID Survival with censoring_var='CNSR'
    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA"],
        group_var="TRTA",
    )
    ret = model.fit()
    assert ret is model

    # Log-rank statistic & p-value match independent lifelines
    assert np.isclose(model.logrank_results["test_statistic"], lr_ref.test_statistic, rtol=1e-10)
    assert np.isclose(model.logrank_results["p_value"], lr_ref.p_value, rtol=1e-10)
    assert model.logrank_results["p_value"] < 1e-6

    # Per-group medians and survival functions match independent lifelines
    for arm in ["Treatment 1", "Treatment 2"]:
        assert np.isclose(
            model.km_by_group[arm].median_survival_time_,
            km_ref[arm].median_survival_time_,
            rtol=1e-12,
        )

    # 2. Plotly compare_survival_curves via model.plots_map (must NOT be aliased/identical!)
    fig_pl = model.plots_map["compare_survival_curves"](backend="plotly")
    assert len(fig_pl.data) == 2
    by_name = {tr.name: tr for tr in fig_pl.data}
    assert set(by_name.keys()) == {"Treatment 1", "Treatment 2"}
    assert not np.array_equal(by_name["Treatment 1"].y, by_name["Treatment 2"].y)
    for arm in ["Treatment 1", "Treatment 2"]:
        assert by_name[arm].line.shape == "hv"
        np.testing.assert_allclose(
            np.asarray(by_name[arm].x, dtype=float),
            km_ref[arm].survival_function_.index.values,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(by_name[arm].y, dtype=float),
            km_ref[arm].survival_function_.iloc[:, 0].values,
            rtol=1e-12,
        )

    # 3. Direct call to compare_survival_curves(data=...) without pre-fitted kmf_dict
    fig_direct_pl = compare_survival_curves(
        data=df_train,
        duration_var="AVAL",
        event_var="EVENT",
        group_col="TRTA",
        backend="plotly",
    )
    direct_by_name = {tr.name: tr for tr in fig_direct_pl.data}
    assert not np.array_equal(direct_by_name["Treatment 1"].y, direct_by_name["Treatment 2"].y)
    for arm in ["Treatment 1", "Treatment 2"]:
        np.testing.assert_allclose(
            np.asarray(direct_by_name[arm].y, dtype=float),
            km_ref[arm].survival_function_.iloc[:, 0].values,
            rtol=1e-12,
        )

    # 4. Matplotlib backend uses step-function rendering and distinct curves
    fig_mp = model.plots_map["compare_survival_curves"](backend="matplotlib")
    lines = {line.get_label(): line for line in fig_mp.axes[0].get_lines()}
    assert set(lines.keys()) == {"Treatment 1", "Treatment 2"}
    for arm in ["Treatment 1", "Treatment 2"]:
        assert lines[arm].get_drawstyle() == "steps-post"
        np.testing.assert_allclose(
            lines[arm].get_ydata(),
            km_ref[arm].survival_function_.iloc[:, 0].values,
            rtol=1e-12,
        )
    plt.close(fig_mp)

    # 5. Export PNG & PDF report containing compare_survival_curves cleanly
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: None)
    monkeypatch.chdir(tmp_path)
    model.summary(plots=["compare_survival_curves", "survival_curve"])
    model.report(format=["png", "pdf"])
    assert len(list(tmp_path.glob("*compare_survival_curves*.png"))) == 1
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_survival_external_validation_categorical_event_and_censoring_matches_lifelines():
    """SURV-P4: Survival external validation supports categorical covariates, event_var & censoring_var."""
    df_train, df_ext = _make_survival_dataset()

    # Independent lifelines CoxPH reference
    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_train,
        duration_col="AVAL",
        event_col="EVENT",
        formula="TRTA + AGE",
    )
    ref_c_index = float(cph_ref.score(df_ext, scoring_method="concordance_index"))

    # 1. Survival model with event_var + categorical independent_vars
    m_ev = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["TRTA", "AGE"],
        penalizer=0.1,
    )
    m_ev.fit()
    ev_res = m_ev.validation(external_data=df_ext)["external"]
    assert ev_res["n_samples"] == len(df_ext)
    assert ev_res["n_events"] == int(df_ext["EVENT"].sum())
    assert np.isclose(ev_res["c_index"], ref_c_index, rtol=1e-10, atol=1e-12)

    # 2. Survival model with censoring_var='CNSR' (derives _event_computed internally without mutating df_ext)
    df_ext_cnsr = df_ext[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    orig_cols = list(df_ext_cnsr.columns)
    m_cnsr = isa.RAPID.create(
        data=df_train[["AVAL", "CNSR", "TRTA", "AGE"]],
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        penalizer=0.1,
    )
    m_cnsr.fit()
    cnsr_res = m_cnsr.validation(external_data=df_ext_cnsr)["external"]
    assert list(df_ext_cnsr.columns) == orig_cols  # caller's DataFrame not mutated
    assert cnsr_res["n_events"] == int((1 - df_ext_cnsr["CNSR"]).sum())
    assert np.isclose(cnsr_res["c_index"], ref_c_index, rtol=1e-10, atol=1e-12)

    # 3. Formula-only Survival model (independent_vars=None)
    m_formula = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA, Treatment(reference='Treatment 1')) + AGE",
        penalizer=0.1,
    )
    m_formula.fit()
    form_res = m_formula.validation(external_data=df_ext_cnsr)["external"]
    assert np.isclose(form_res["c_index"], ref_c_index, rtol=1e-10, atol=1e-12)

    # 4. Numerical-only predictors still work
    m_num = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_num.fit()
    num_res = m_num.validation(external_data=df_ext)["external"]
    assert np.isfinite(num_res["c_index"])

    # 5. Unseen categorical level raises informative ValueError
    df_unseen = df_ext_cnsr.copy()
    df_unseen.loc[0, "TRTA"] = "Treatment 3"
    with pytest.raises(ValueError, match="unseen categorical level.*TRTA.*Treatment 3"):
        m_cnsr.validation(external_data=df_unseen)

    # 6. Missing censoring_var raises informative ValueError
    with pytest.raises(ValueError, match="missing required columns.*CNSR"):
        m_cnsr.validation(external_data=df_ext[["AVAL", "TRTA", "AGE"]])


def test_survival_event_and_censoring_percentages_in_summary(capsys):
    """SURV-P1: Event and censoring counts and percentages appear in model_info and summary()."""
    df_train, _ = _make_survival_dataset()
    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
    )
    model.fit()
    expected_events = int((1 - df_train["CNSR"]).sum())
    expected_censored = len(df_train) - expected_events

    assert model.model_info["N_events"] == expected_events
    assert model.model_info["N_censored"] == expected_censored
    assert np.isclose(model.model_info["N_events_pct"], 100.0 * expected_events / len(df_train))
    assert np.isclose(model.model_info["N_censored_pct"], 100.0 * expected_censored / len(df_train))

    model.summary()
    out = capsys.readouterr().out
    assert "N_events_pct" in out
    assert "N_censored_pct" in out
