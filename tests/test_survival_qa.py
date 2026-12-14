"""Phase 1, 2A, 2B.1 & 2B.2 QA regression tests for Survival Analysis."""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter, NelsonAalenFitter
from lifelines.statistics import (
    logrank_test,
    multivariate_logrank_test,
    proportional_hazard_test,
)

import isaric as isa
from isaric.modelevaluation.assumptions import (
    test_proportional_hazards as run_proportional_hazards_test,
)
from isaric.modeling.survival import (
    _compute_cox_martingale_and_deviance,
    _compute_cox_snell_residuals,
    _compute_dfbeta_residuals,
)
from isaric.visualization.survivalcurves import (
    compare_survival_curves,
    compute_at_risk_table,
    compute_cox_snell_nelson_aalen,
    compute_log_minus_log_survival,
    cox_snell_residuals_plot,
    dfbeta_plot,
    kaplan_meier_curve,
    log_minus_log_plot,
)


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
    curve_traces = [
        tr for tr in fig_pl.data
        if tr.mode == "lines" and tr.fill != "toself"
    ]
    assert len(curve_traces) == 2
    by_name = {tr.name: tr for tr in curve_traces}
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
    direct_by_name = {
        tr.name: tr for tr in fig_direct_pl.data
        if tr.mode == "lines" and tr.fill != "toself"
    }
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


def test_survival_event_and_censoring_percentages_in_summary(capsys, monkeypatch):
    """SURV-P1: Event and censoring counts and percentages appear in model_info and summary()."""
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: shown.append(self))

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
    assert len(shown) == 1


def test_survival_default_km_plot_grouped_ungrouped_and_suppression(monkeypatch):
    """Phase 2A: Survival.summary() defaults to grouped or overall KM plot and respects plots=[]."""
    df_train, _ = _make_survival_dataset()

    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: shown.append(self))

    # Independent lifelines references
    km_overall_ref = KaplanMeierFitter().fit(
        df_train["AVAL"], event_observed=1 - df_train["CNSR"]
    )
    km_group_ref = {
        arm: KaplanMeierFitter().fit(
            df_train.loc[df_train["TRTA"] == arm, "AVAL"],
            event_observed=1 - df_train.loc[df_train["TRTA"] == arm, "CNSR"],
        )
        for arm in ["Treatment 1", "Treatment 2"]
    }

    # 1. Explicit group_var -> default plot is compare_survival_curves before and after fit()
    m_grp = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
    )
    assert m_grp._summary_default_plots == ("compare_survival_curves",)
    m_grp.fit()
    assert m_grp._summary_default_plots == ("compare_survival_curves",)

    shown.clear()
    m_grp.summary()
    assert len(shown) == 1
    by_name = {
        tr.name: tr for tr in shown[0].data
        if tr.mode == "lines" and tr.fill != "toself"
    }
    assert set(by_name.keys()) == {"Treatment 1", "Treatment 2"}
    for arm in ["Treatment 1", "Treatment 2"]:
        assert by_name[arm].line.shape == "hv"
        np.testing.assert_allclose(
            np.asarray(by_name[arm].y, dtype=float),
            km_group_ref[arm].survival_function_.iloc[:, 0].values,
            rtol=1e-12,
        )

    # plots=[] suppresses all figures
    shown.clear()
    m_grp.summary(plots=[])
    assert len(shown) == 0

    # Explicit plot selection overrides default
    shown.clear()
    m_grp.summary(plots=["survival_curve"])
    assert len(shown) == 1
    surv_traces = [tr for tr in shown[0].data if tr.name == "Survival"]
    assert len(surv_traces) == 1
    assert surv_traces[0].line.shape == "hv"
    np.testing.assert_allclose(
        np.asarray(surv_traces[0].y, dtype=float),
        km_overall_ref.survival_function_.iloc[:, 0].values,
        rtol=1e-12,
    )

    # 2. Ungrouped continuous-only covariates -> default plot is overall survival_curve
    m_num = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
    )
    assert m_num._summary_default_plots == ("survival_curve",)
    m_num.fit()
    assert m_num._summary_default_plots == ("survival_curve",)

    shown.clear()
    m_num.summary()
    assert len(shown) == 1
    surv_traces = [tr for tr in shown[0].data if tr.name == "Survival"]
    assert len(surv_traces) == 1
    assert surv_traces[0].line.shape == "hv"
    np.testing.assert_allclose(
        np.asarray(surv_traces[0].x, dtype=float),
        km_overall_ref.survival_function_.index.values,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(surv_traces[0].y, dtype=float),
        km_overall_ref.survival_function_.iloc[:, 0].values,
        rtol=1e-12,
    )

    shown.clear()
    m_num.summary(plots=[])
    assert len(shown) == 0

    # 3. Formula-only model without explicit group_var does not infer grouping from formula
    m_formula = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="TRTA + AGE",
    )
    m_formula.fit()
    assert m_formula.group_var is None
    assert m_formula._summary_default_plots == ("survival_curve",)
    shown.clear()
    m_formula.summary()
    assert len(shown) == 1
    assert any(tr.name == "Survival" for tr in shown[0].data)

    # 4. Non-existent group_var safely falls back to overall survival_curve
    m_bad_grp = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        group_var="NONEXISTENT_COL",
    )
    assert m_bad_grp._summary_default_plots == ("survival_curve",)
    m_bad_grp.fit()
    assert m_bad_grp._summary_default_plots == ("survival_curve",)
    shown.clear()
    m_bad_grp.summary()
    assert len(shown) == 1


def test_survival_fit_metrics_console_matches_lifelines_and_handles_edge_cases(capsys):
    """Phase 2A: Survival console FIT METRICS match lifelines and handle inf/NaN cleanly."""
    df_train, _ = _make_survival_dataset()

    # Independent lifelines reference calculations
    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_train, duration_col="AVAL", event_col="EVENT", formula="TRTA + AGE"
    )
    km_ref = KaplanMeierFitter().fit(df_train["AVAL"], event_observed=df_train["EVENT"])
    lr_ref = multivariate_logrank_test(df_train["AVAL"], df_train["TRTA"], df_train["EVENT"])

    n_obs = len(df_train)
    n_params = len(cph_ref.params_)
    ref_ll = float(cph_ref.log_likelihood_)
    ref_aic = float(cph_ref.AIC_partial_)
    ref_bic = float(-2.0 * ref_ll + n_params * np.log(n_obs))
    ref_lrt = cph_ref.log_likelihood_ratio_test()

    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    model.fit()

    assert np.isclose(model.metrics["c_index"], cph_ref.concordance_index_, rtol=1e-10)
    assert np.isclose(model.metrics["aic"], ref_aic, rtol=1e-10)
    assert np.isclose(model.metrics["bic"], ref_bic, rtol=1e-10)
    assert np.isclose(model.metrics["log_likelihood"], ref_ll, rtol=1e-10)
    assert np.isclose(model.metrics["median_survival"], km_ref.median_survival_time_, rtol=1e-12)
    assert np.isclose(model.metrics["lrt_statistic"], ref_lrt.test_statistic, rtol=1e-10)
    assert np.isclose(model.metrics["lrt_p_value"], ref_lrt.p_value, rtol=1e-10)
    assert np.isclose(model.metrics["logrank_statistic"], lr_ref.test_statistic, rtol=1e-10)
    assert np.isclose(model.metrics["logrank_p_value"], lr_ref.p_value, rtol=1e-10)

    model.summary(plots=[])
    out = capsys.readouterr().out
    assert "FIT METRICS" in out
    for key in (
        "c_index", "aic", "bic", "log_likelihood", "median_survival",
        "lrt_statistic", "lrt_p_value", "logrank_statistic", "logrank_p_value",
    ):
        assert key in out
    assert f"{ref_aic:.4f}" in out
    assert f"{ref_bic:.4f}" in out
    assert f"{ref_ll:.4f}" in out
    assert out.count("LOG-RANK TEST") == 1

    # Edge case: heavily censored dataset where median survival is not reached (inf)
    df_heavy = df_train.copy()
    df_heavy["CNSR"] = 1
    df_heavy.loc[:4, "CNSR"] = 0  # < 5% events -> KM never drops to 0.5
    m_heavy = isa.RAPID.create(
        data=df_heavy,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_heavy.fit()
    assert np.isinf(m_heavy.metrics["median_survival"])
    # Also verify NaN/None formatting
    m_heavy.metrics["lrt_p_value"] = float("nan")
    m_heavy.summary(plots=[])
    out_heavy = capsys.readouterr().out
    assert "Not reached (inf)" in out_heavy
    assert "N/A" in out_heavy


def test_survival_cox_parameter_table_matches_lifelines_and_exports(tmp_path: Path, capsys, monkeypatch):
    """Phase 2A: Cox result_df matches lifelines.CoxPHFitter.summary and preserves formats/exports/bootstrap."""
    df_train, _ = _make_survival_dataset()

    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_train, duration_col="AVAL", event_col="EVENT", formula="TRTA + AGE"
    )
    ref_sum = cph_ref.summary

    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    model.fit()

    expected_cols = [
        "Variable", "Coefficient", "HazardRatio", "std_error",
        "z_value", "LowerCI", "UpperCI", "p-value",
    ]
    assert list(model.result_df.columns) == expected_cols
    assert pd.api.types.is_float_dtype(model.result_df["p-value"])
    assert list(model.result_df["Variable"]) == list(ref_sum.index.astype(str))
    np.testing.assert_allclose(model.result_df["Coefficient"].values, ref_sum["coef"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["HazardRatio"].values, ref_sum["exp(coef)"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["std_error"].values, ref_sum["se(coef)"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["z_value"].values, ref_sum["z"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["LowerCI"].values, ref_sum["exp(coef) lower 95%"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["UpperCI"].values, ref_sum["exp(coef) upper 95%"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.result_df["p-value"].values, ref_sum["p"].values, rtol=1e-10, atol=1e-12)

    # Full vs short summary table formats
    model.summary(table_format="full", plots=[])
    out_full = capsys.readouterr().out
    for col in expected_cols:
        assert col in out_full

    model.summary(table_format="short", plots=[])
    out_short = capsys.readouterr().out
    for col in ("Variable", "HazardRatio", "LowerCI", "UpperCI", "p-value"):
        assert col in out_short
    # Short RESULTS table omits Coefficient / std_error / z_value
    results_block = out_short.split("RESULTS")[1]
    assert "Coefficient" not in results_block
    assert "std_error" not in results_block
    assert "z_value" not in results_block

    # Forest plot compatibility
    fig_forest = model.plots_map["forest_plot"](backend="plotly")
    assert isinstance(fig_forest, go.Figure)
    assert len(fig_forest.data) > 0

    # PDF & CSV report exports
    monkeypatch.chdir(tmp_path)
    model.report(format=["csv", "pdf"])
    csv_files = list(tmp_path.glob("*_results.csv"))
    pdf_files = list(tmp_path.glob("*.pdf"))
    assert len(csv_files) == 1
    assert len(pdf_files) == 1
    assert pdf_files[0].stat().st_size > 1000
    csv_df = pd.read_csv(csv_files[0])
    assert list(csv_df.columns[-len(expected_cols):]) == expected_cols
    np.testing.assert_allclose(csv_df["Coefficient"].values, ref_sum["coef"].values, rtol=1e-10)
    np.testing.assert_allclose(csv_df["HazardRatio"].values, ref_sum["exp(coef)"].values, rtol=1e-10)
    np.testing.assert_allclose(csv_df["std_error"].values, ref_sum["se(coef)"].values, rtol=1e-10)
    np.testing.assert_allclose(csv_df["z_value"].values, ref_sum["z"].values, rtol=1e-10)
    assert pd.api.types.is_numeric_dtype(csv_df["p-value"])

    # Bootstrap backward compatibility
    m_boot = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
        random_seed=42,
    )
    m_boot.fit(bootstrap=True, n_iterations=15)
    assert m_boot.bootstrap_results is not None
    assert "hazard_ratios" in m_boot.bootstrap_results
    assert not m_boot.bootstrap_results["hazard_ratios"].empty
    m_boot.summary(plots=[])
    out_boot = capsys.readouterr().out
    assert "BOOTSTRAP CONFIDENCE INTERVALS" in out_boot


def test_survival_aval_cnsr_defaults_external_validation_and_invalid_inputs():
    """Phase 2A: Safe AVAL/CNSR defaults, external validation, polarity warning, and validation errors."""
    df_train, df_ext = _make_survival_dataset()

    # 1. Default AVAL + CNSR auto-resolution (including a NaN row in CNSR handled by dropna)
    df_cnsr_only = df_train[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    df_cnsr_only["CNSR"] = df_cnsr_only["CNSR"].astype(float)
    df_cnsr_only.loc[0, "CNSR"] = np.nan
    df_cnsr_clean = df_cnsr_only.dropna(subset=["AVAL", "CNSR"]).copy()

    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_cnsr_clean.assign(_ev=1 - df_cnsr_clean["CNSR"].astype(int)),
        duration_col="AVAL",
        event_col="_ev",
        formula="TRTA + AGE",
    )
    df_ext_cnsr = df_ext[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    ref_ext_c = float(
        cph_ref.score(
            df_ext_cnsr.assign(_ev=1 - df_ext_cnsr["CNSR"]),
            scoring_method="concordance_index",
        )
    )

    m_auto = isa.RAPID.create(
        data=df_cnsr_only,
        model="survival",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_auto.fit()
    assert m_auto.duration_var == "AVAL"
    assert m_auto.censoring_var == "CNSR"
    assert m_auto.event_var == "_event_computed"
    assert m_auto.model_info["parameters"]["censoring_var"] == "CNSR"
    assert m_auto.model_info["N_observations"] == len(df_cnsr_clean)
    np.testing.assert_allclose(
        m_auto.result_df["Coefficient"].values, cph_ref.summary["coef"].values, rtol=1e-10
    )

    # External validation automatically uses the resolved CNSR convention
    ext_res = m_auto.validation(external_data=df_ext_cnsr)["external"]
    assert ext_res["n_events"] == int((1 - df_ext_cnsr["CNSR"]).sum())
    assert np.isclose(ext_res["c_index"], ref_ext_c, rtol=1e-10, atol=1e-12)

    # 2. Legacy default: DataFrame with 'event' (and no 'CNSR') uses event_var='event'
    df_legacy = df_train[["AVAL", "EVENT", "TRTA", "AGE"]].rename(columns={"EVENT": "event"})
    m_legacy = isa.RAPID.create(
        data=df_legacy,
        model="survival",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_legacy.fit()
    assert m_legacy.event_var == "event"
    assert m_legacy.censoring_var is None
    assert m_legacy.model_info["parameters"]["censoring_var"] is None

    # 3. Ambiguous DataFrame with BOTH 'CNSR' and 'event' raises informative ValueError
    df_both = df_train[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    df_both["event"] = df_train["EVENT"]
    with pytest.raises(ValueError, match="Both 'CNSR' and 'event'"):
        isa.RAPID.create(
            data=df_both,
            model="survival",
            independent_vars=["TRTA", "AGE"],
        )

    # Explicit choice resolves the ambiguity without error
    m_explicit = isa.RAPID.create(
        data=df_both,
        model="survival",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
    )
    m_explicit.fit()
    assert m_explicit.censoring_var == "CNSR"
    assert m_explicit.model_info["N_events"] == int((1 - df_both["CNSR"]).sum())

    # 4. Explicit event_var='CNSR' warns about CDISC polarity WITHOUT overriding user's input
    with pytest.warns(UserWarning, match="event_var='CNSR'"):
        m_warn = isa.RAPID.create(
            data=df_train[["AVAL", "CNSR", "TRTA", "AGE"]],
            model="survival",
            event_var="CNSR",
            independent_vars=["TRTA", "AGE"],
            group_var="TRTA",
        )
    m_warn.fit()
    assert m_warn.event_var == "CNSR"
    assert m_warn.censoring_var is None
    assert m_warn.model_info["N_events"] == int(df_train["CNSR"].sum())

    # 5. Non-binary censoring values rejected in training and external validation
    df_nonbin_num = df_train[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    df_nonbin_num.loc[0, "CNSR"] = 2
    with pytest.raises(ValueError, match="binary values"):
        isa.RAPID.create(
            data=df_nonbin_num,
            model="survival",
            censoring_var="CNSR",
            independent_vars=["TRTA", "AGE"],
        )

    df_nonbin_str = df_train[["AVAL", "CNSR", "TRTA", "AGE"]].copy()
    df_nonbin_str["CNSR"] = df_nonbin_str["CNSR"].map({0: "event", 1: "censored"})
    with pytest.raises(ValueError, match="binary values"):
        isa.RAPID.create(
            data=df_nonbin_str,
            model="survival",
            censoring_var="CNSR",
            independent_vars=["TRTA", "AGE"],
        )

    df_ext_bad = df_ext_cnsr.copy()
    df_ext_bad.loc[0, "CNSR"] = 3
    with pytest.raises(ValueError, match="binary values"):
        m_auto.validation(external_data=df_ext_bad)


def test_survival_km_risk_table_counts_t0_end_of_followup_and_opt_out():
    """Phase 2B.1: KMunicate at-risk counts match lifelines at t=0 and end of follow-up across backends."""
    df_edge = pd.DataFrame({
        "AVAL": [0, 0, 5, 10, 10, 20, 30, 40, 0, 5, 15, 25, 40],
        "EVENT": [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
        "TRTA": ["Arm A"] * 8 + ["Arm B"] * 5,
    })

    km_overall = KaplanMeierFitter().fit(df_edge["AVAL"], event_observed=df_edge["EVENT"])
    km_a = KaplanMeierFitter().fit(
        df_edge.loc[df_edge["TRTA"] == "Arm A", "AVAL"],
        event_observed=df_edge.loc[df_edge["TRTA"] == "Arm A", "EVENT"],
        label="Arm A",
    )
    km_b = KaplanMeierFitter().fit(
        df_edge.loc[df_edge["TRTA"] == "Arm B", "AVAL"],
        event_observed=df_edge.loc[df_edge["TRTA"] == "Arm B", "EVENT"],
        label="Arm B",
    )
    ticks = [0.0, 10.0, 20.0, 40.0]

    # 1. End-of-period KMunicate convention (default): At risk + Censored + Events == N at every tick
    tbl_all = compute_at_risk_table({"Overall": km_overall}, time_points=ticks)
    assert list(tbl_all.columns) == ticks
    # At t=0: 1 event (Arm A), 2 censored (Arm A + Arm B) -> 10 remaining at risk out of 13
    assert tbl_all.loc[("Overall", "At risk"), 0.0] == 10
    assert tbl_all.loc[("Overall", "Censored"), 0.0] == 2
    assert tbl_all.loc[("Overall", "Events"), 0.0] == 1
    # At t=40 (end of follow-up): 0 remaining at risk, all 13 accounted for
    assert tbl_all.loc[("Overall", "At risk"), 40.0] == 0
    assert tbl_all.loc[("Overall", "Events"), 40.0] == int(df_edge["EVENT"].sum())
    assert tbl_all.loc[("Overall", "Censored"), 40.0] == int((1 - df_edge["EVENT"]).sum())
    for t in ticks:
        total = (
            tbl_all.loc[("Overall", "At risk"), t]
            + tbl_all.loc[("Overall", "Censored"), t]
            + tbl_all.loc[("Overall", "Events"), t]
        )
        assert total == len(df_edge)

    # 2. Grouped table matches independent lifelines event_table arithmetic
    km_dict = {"Arm A": km_a, "Arm B": km_b}
    sf_a_before = km_a.survival_function_.copy()
    tbl_grp = compute_at_risk_table(km_dict, time_points=ticks)
    for grp, kmf, n_grp in [("Arm A", km_a, 8), ("Arm B", km_b, 5)]:
        for t in ticks:
            sub = kmf.event_table.loc[:t]
            ref_ar = int(sub["at_risk"].iloc[-1] - sub["removed"].iloc[-1])
            ref_c = int(sub["censored"].sum())
            ref_e = int(sub["observed"].sum())
            assert tbl_grp.loc[(grp, "At risk"), t] == ref_ar
            assert tbl_grp.loc[(grp, "Censored"), t] == ref_c
            assert tbl_grp.loc[(grp, "Events"), t] == ref_e
            assert ref_ar + ref_c + ref_e == n_grp
    # Fitted KM models are not mutated or refitted
    pd.testing.assert_frame_equal(km_a.survival_function_, sf_a_before)

    # 3. Start-of-period opt-in convention
    tbl_start = compute_at_risk_table(
        {"Arm A": km_a}, time_points=[0.0, 10.0], at_risk_count_from_start_of_period=True
    )
    assert tbl_start.loc[("Arm A", "At risk"), 0.0] == 8
    assert tbl_start.loc[("Arm A", "At risk"), 10.0] == 5

    # 4. Plotly & Matplotlib render identical counts at identical ticks, and show_risk_table=False opts out
    fig_pl_on = compare_survival_curves(
        df_edge, "AVAL", "EVENT", "TRTA", kmf_dict=km_dict,
        risk_table_times=ticks, show_risk_table=True, backend="plotly",
    )
    risk_traces = [tr for tr in fig_pl_on.data if tr.name == "At-risk table"]
    assert len(risk_traces) == 1
    expected_texts = [
        str(int(tbl_grp.loc[(grp, m), t]))
        for grp in ["Arm A", "Arm B"]
        for m in ["At risk", "Censored", "Events"]
        for t in ticks
    ]
    assert list(risk_traces[0].text) == expected_texts

    fig_pl_off = compare_survival_curves(
        df_edge, "AVAL", "EVENT", "TRTA", kmf_dict=km_dict,
        show_risk_table=False, backend="plotly",
    )
    assert not any(tr.name == "At-risk table" for tr in fig_pl_off.data)

    fig_mp_on = compare_survival_curves(
        df_edge, "AVAL", "EVENT", "TRTA", kmf_dict=km_dict,
        risk_table_times=ticks, show_risk_table=True, backend="matplotlib",
    )
    assert len(fig_mp_on.axes) == 2
    mp_numeric_texts = [
        txt.get_text() for txt in fig_mp_on.axes[1].texts
        if txt.get_text().isdigit()
    ]
    assert mp_numeric_texts == expected_texts
    plt.close(fig_mp_on)

    fig_mp_off = compare_survival_curves(
        df_edge, "AVAL", "EVENT", "TRTA", kmf_dict=km_dict,
        show_risk_table=False, backend="matplotlib",
    )
    assert len(fig_mp_off.axes) == 1
    plt.close(fig_mp_off)

    # Overall KM opt-out
    fig_ov_off = kaplan_meier_curve(
        df_edge, "AVAL", "EVENT", kmf=km_overall, show_risk_table=False, backend="plotly"
    )
    assert not any(tr.name == "At-risk table" for tr in fig_ov_off.data)


def _assert_axis_aligned_step_polygon(xs: np.ndarray, ys: np.ndarray) -> None:
    """Assert every edge of a CI polygon is strictly horizontal or vertical (no diagonal ramps)."""
    assert len(xs) == len(ys) and len(xs) >= 4
    dx = np.abs(np.diff(xs))
    dy = np.abs(np.diff(ys))
    assert np.all((dx <= 1e-12) | (dy <= 1e-12)), "Detected diagonal segment in KM CI band"


def test_survival_km_step_function_ci_geometry_and_logrank_annotation():
    """Phase 2B.1: Overall & grouped KM CI bands use right-continuous step geometry and log-rank annotation."""
    df_train, _ = _make_survival_dataset()
    model = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
    )
    model.fit()

    # 1. Overall KM Plotly CI polygon has strictly axis-aligned step segments matching lifelines CI
    fig_ov_pl = model.plots_map["survival_curve"](backend="plotly")
    ci_traces_ov = [tr for tr in fig_ov_pl.data if tr.fill == "toself"]
    assert len(ci_traces_ov) == 1
    _assert_axis_aligned_step_polygon(
        np.asarray(ci_traces_ov[0].x, dtype=float),
        np.asarray(ci_traces_ov[0].y, dtype=float),
    )
    ci_ref = model.km_model.confidence_interval_
    assert np.isclose(np.max(ci_traces_ov[0].y), ci_ref.iloc[:, 1].max(), rtol=1e-12)
    assert np.isclose(np.min(ci_traces_ov[0].y), ci_ref.iloc[:, 0].min(), rtol=1e-12)

    # 2. Grouped KM Plotly CI polygons (one per group) are step functions + title has log-rank p-value
    fig_grp_pl = model.plots_map["compare_survival_curves"](backend="plotly")
    ci_traces_grp = [tr for tr in fig_grp_pl.data if tr.fill == "toself"]
    assert len(ci_traces_grp) == 2
    for tr in ci_traces_grp:
        _assert_axis_aligned_step_polygon(
            np.asarray(tr.x, dtype=float),
            np.asarray(tr.y, dtype=float),
        )
    p_val = model.logrank_results["p_value"]
    expected_p = f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}"
    assert f"Log-rank p = {expected_p}" in fig_grp_pl.layout.title.text

    # 3. Matplotlib overall & grouped KM CI PolyCollections use axis-aligned step geometry + log-rank title
    for plot_key, expected_n_polys in [("survival_curve", 1), ("compare_survival_curves", 2)]:
        fig_mp = model.plots_map[plot_key](backend="matplotlib")
        ax_main = fig_mp.axes[0]
        assert len(ax_main.collections) == expected_n_polys
        for coll in ax_main.collections:
            verts = coll.get_paths()[0].vertices
            _assert_axis_aligned_step_polygon(verts[:, 0], verts[:, 1])
        if plot_key == "compare_survival_curves":
            assert f"Log-rank p = {expected_p}" in ax_main.get_title()
        plt.close(fig_mp)


def test_survival_proportional_hazards_assumption_defaults_and_matches_lifelines():
    """Phase 2B.1 (D1): Survival PH test runs by default, respects False/True, and matches lifelines."""
    df_train, _ = _make_survival_dataset()

    # Independent lifelines reference
    cph_ref = CoxPHFitter(penalizer=0.1).fit(
        df_train, duration_col="AVAL", event_col="EVENT", formula="TRTA + AGE"
    )
    ph_ref = proportional_hazard_test(cph_ref, df_train, time_transform="rank").summary

    # 1. Default fit() runs PH assumption test automatically for Survival
    m_def = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_def.fit()
    assert m_def.assumptions is not None
    ph = m_def.assumptions["proportional_hazards"]
    assert ph["applicable"] is True
    assert "error" not in ph
    assert ph["time_transform"] == "rank"
    assert ph["variables"] == [str(v) for v in ph_ref.index.tolist()]
    np.testing.assert_allclose(ph["test_statistic"], ph_ref["test_statistic"].values, rtol=1e-10)
    np.testing.assert_allclose(ph["p_values"], ph_ref["p"].values, rtol=1e-10)
    assert np.isclose(ph["min_p_value"], float(ph_ref["p"].min()), rtol=1e-10)
    assert "does not prove" in ph["note"].lower()
    if ph["min_p_value"] >= 0.05:
        assert "No statistically significant evidence" in ph["status"]

    # 2. Explicit fit(assumptions=False) suppresses PH test
    m_off = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_off.fit(assumptions=False)
    assert m_off.assumptions is None

    # 3. Explicit fit(assumptions=True) runs PH test
    m_on = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_on.fit(assumptions=True)
    assert m_on.assumptions["proportional_hazards"]["min_p_value"] == ph["min_p_value"]

    # 4. Non-Survival models retain their existing default (assumptions=None unless requested)
    df_log = pd.DataFrame({
        "y": (df_train["EVENT"]).astype(int),
        "x1": df_train["AGE"],
        "x2": (df_train["TRTA"] == "Treatment 2").astype(float),
    })
    m_log = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log.fit()
    assert getattr(m_log, "assumptions", None) is None
    m_log.fit(assumptions=True)
    assert m_log.assumptions is not None and "vif" in m_log.assumptions

    # 5. Dataset with deliberate strong PH violation (crossing hazards) triggers violation status
    rng = np.random.default_rng(77)
    n_arm = 160
    # Arm A has early burst of events (t ~ Uniform(1, 20)), Arm B has late events (t ~ Uniform(80, 120))
    t_a = np.concatenate([rng.uniform(1, 15, n_arm // 2), rng.uniform(100, 150, n_arm // 2)])
    t_b = rng.uniform(35, 75, n_arm)
    df_viol = pd.DataFrame({
        "AVAL": np.concatenate([t_a, t_b]),
        "EVENT": np.ones(2 * n_arm, dtype=int),
        "TRTA": ["Arm A"] * n_arm + ["Arm B"] * n_arm,
    })
    m_viol = isa.RAPID.create(
        data=df_viol,
        model="survival",
        duration_var="AVAL",
        event_var="EVENT",
        independent_vars=["TRTA"],
        group_var="TRTA",
        penalizer=0.01,
    )
    m_viol.fit()
    ph_viol = m_viol.assumptions["proportional_hazards"]
    assert ph_viol["min_p_value"] < 0.05
    assert "violation" in ph_viol["status"].lower()

    # 6. Non-applicable & error paths never silently report success
    na_res = run_proportional_hazards_test(None, df_train)
    assert na_res["applicable"] is False
    assert "Not applicable" in na_res["status"]

    class _BrokenCox:
        params_ = pd.Series({"x": 0.1})

    err_res = run_proportional_hazards_test(_BrokenCox(), df_train)
    assert "error" in err_res
    assert err_res["status"].startswith("Failed:")


def test_survival_schoenfeld_martingale_deviance_residuals_alignment_and_formulas():
    """Phase 2B.1: Schoenfeld uses event times; Martingale/Deviance work on formulas & shuffled indices."""
    df_train, _ = _make_survival_dataset()
    # Deliberately shuffle row order with non-contiguous index and inject a NaN row
    rng = np.random.default_rng(999)
    perm = rng.permutation(len(df_train))
    df_shuf = df_train.iloc[perm].copy()
    df_shuf.index = (np.arange(len(df_shuf)) * 3 + 100)[perm]
    df_shuf.loc[df_shuf.index[0], "CNSR"] = np.nan

    # 1. Numerical-only model: validate directly against lifelines compute_residuals
    m_num = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_num.fit()

    res_ours = _compute_cox_martingale_and_deviance(
        m_num.fitted_model, m_num.model_data, "AVAL", m_num.event_var
    )
    assert res_ours.index.equals(m_num.model_data.index)

    ref_mart = m_num.fitted_model.compute_residuals(m_num.model_data, "martingale").reindex(
        m_num.model_data.index
    )
    ref_dev = m_num.fitted_model.compute_residuals(m_num.model_data, "deviance").reindex(
        m_num.model_data.index
    )
    np.testing.assert_allclose(res_ours["martingale"].values, ref_mart["martingale"].values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res_ours["deviance"].values, ref_dev["deviance"].values, rtol=1e-10, atol=1e-12)

    # Verify Martingale plot pairs each patient's exact AGE with that patient's residual (not scrambled!)
    mart_figs_num = m_num.plots_map["martingale_residuals"](backend="plotly")
    assert len(mart_figs_num) == 1
    scatter_tr = [tr for tr in mart_figs_num[0].data if tr.mode == "markers"][0]
    np.testing.assert_allclose(
        np.asarray(scatter_tr.x, dtype=float),
        m_num.model_data["AGE"].to_numpy(dtype=float),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(scatter_tr.y, dtype=float),
        ref_mart["martingale"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-12,
    )

    # 2. Formula + categorical model: verify Schoenfeld event times & Martingale/Deviance without crash
    m_cat = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA, Treatment(reference='Treatment 1')) + AGE",
        group_var="TRTA",
        penalizer=0.1,
    )
    m_cat.fit()
    params_before = m_cat.fitted_model.params_.copy()

    # Schoenfeld x-axis MUST be actual event times (AVAL of observed events), NOT observation indices (>=100)
    ref_sch = m_cat.fitted_model.compute_residuals(m_cat.model_data, "schoenfeld")
    expected_event_times = np.sort(
        m_cat.model_data.loc[ref_sch.index, "AVAL"].to_numpy(dtype=float)
    )
    sch_figs_pl = m_cat.plots_map["schoenfeld_residuals"](backend="plotly")
    assert len(sch_figs_pl) == len(ref_sch.columns)
    for fig, col in zip(sch_figs_pl, ref_sch.columns):
        tr = fig.data[0]
        np.testing.assert_allclose(
            np.asarray(tr.x, dtype=float), expected_event_times, rtol=1e-12
        )
        # Ensure x-axis is NOT the observation indices (which start at 100)
        assert np.min(tr.x) < 100.0
        order = np.argsort(
            m_cat.model_data.loc[ref_sch.index, "AVAL"].to_numpy(dtype=float),
            kind="mergesort",
        )
        np.testing.assert_allclose(
            np.asarray(tr.y, dtype=float),
            ref_sch[col].to_numpy(dtype=float)[order],
            rtol=1e-10,
        )
        assert "DAYS" in fig.layout.xaxis.title.text

    sch_figs_mp = m_cat.plots_map["schoenfeld_residuals"](backend="matplotlib")
    assert len(sch_figs_mp) == len(ref_sch.columns)
    for f in sch_figs_mp:
        assert "DAYS" in f.axes[0].get_xlabel()
        plt.close(f)

    # Martingale on formula+categorical model: runs cleanly, selects continuous AGE (not TRTA), adds LOWESS
    res_cat = _compute_cox_martingale_and_deviance(
        m_cat.fitted_model, m_cat.model_data, "AVAL", m_cat.event_var
    )
    # Independent mathematical check: r_M = E - H_0(T) * exp(X beta)
    ph_vec = m_cat.fitted_model.predict_partial_hazard(m_cat.model_data).to_numpy(dtype=float).ravel()
    h0 = m_cat.fitted_model.baseline_cumulative_hazard_.iloc[:, 0]
    h0_at_t = np.array([h0.loc[:t].iloc[-1] if not h0.loc[:t].empty else 0.0 for t in m_cat.model_data["AVAL"]])
    expected_mart = m_cat.model_data[m_cat.event_var].to_numpy(dtype=float) - ph_vec * h0_at_t
    np.testing.assert_allclose(res_cat["martingale"].values, expected_mart, rtol=1e-12, atol=1e-12)

    mart_figs_cat = m_cat.plots_map["martingale_residuals"](backend="plotly")
    assert len(mart_figs_cat) == 1  # only continuous AGE, not categorical TRTA
    assert mart_figs_cat[0].layout.xaxis.title.text == "AGE"
    assert any(tr.name == "Smoother" for tr in mart_figs_cat[0].data)

    # Deviance on formula+categorical model: runs cleanly for resolved formula variables (AGE & TRTA)
    dev_figs_cat = m_cat.plots_map["deviance_residuals"](backend="plotly")
    dev_xaxes = {fig.layout.xaxis.title.text for fig in dev_figs_cat}
    assert dev_xaxes == {"AGE", "TRTA"}
    for f in m_cat.plots_map["deviance_residuals"](backend="matplotlib"):
        plt.close(f)

    # Fitted model state unmutated by diagnostics
    pd.testing.assert_series_equal(m_cat.fitted_model.params_, params_before)


def test_survival_assumptions_summary_pdf_and_aspect_ratio_report(tmp_path: Path, capsys, monkeypatch):
    """Phase 2B.1: ASSUMPTION TESTS in summary/PDF, 'Not reached (inf)' in PDF, and KM PNG aspect ratio."""
    from PIL import Image as PILImage
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Table

    df_train, _ = _make_survival_dataset()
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
        penalizer=0.1,
    )
    model.fit()

    # Console summary displays ASSUMPTION TESTS cleanly when computed
    model.summary(plots=[])
    out = capsys.readouterr().out
    assert "ASSUMPTION TESTS" in out
    assert "Proportional Hazards (Schoenfeld Residual Test)" in out
    assert "does not prove" in out.lower()

    # Suppressed when fit(assumptions=False)
    m_no_assump = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_no_assump.fit(assumptions=False)
    m_no_assump.summary(plots=[])
    out_off = capsys.readouterr().out
    assert "ASSUMPTION TESTS" not in out_off

    # Export PNG & PDF report with default grouped KM + risk table + Assumption Tests
    def _forbid_brier(*args, **kwargs):
        raise AssertionError("On-demand brier_score must not be invoked during standard report()")

    model.plots_map["brier_score"] = _forbid_brier
    monkeypatch.chdir(tmp_path)
    model.summary()  # records only default compare_survival_curves in _displayed_plots
    capsys.readouterr()
    assert model._displayed_plots == ["compare_survival_curves"]

    captured_stories.clear()
    model.report(format=["png", "pdf"])
    all_pngs = list(tmp_path.glob("*.png"))
    png_files = list(tmp_path.glob("*compare_survival_curves*.png"))
    pdf_files = list(tmp_path.glob("*.pdf"))
    assert len(all_pngs) == 1
    assert len(png_files) == 1
    assert len(pdf_files) == 1
    assert pdf_files[0].stat().st_size > 2000

    # Verify grouped KM + risk table PNG is taller than the old squashed 0.6 aspect ratio
    with PILImage.open(png_files[0]) as im:
        w, h = im.size
        png_aspect = h / w
        assert png_aspect > 0.65

    # Verify ReportLab story contains Assumption Tests, zero unavailable-figure errors,
    # and exactly 1 un-squashed grouped KM image
    assert len(captured_stories) == 1
    story = captured_stories[0]
    para_texts = [f.text for f in story if isinstance(f, Paragraph)]
    assert any("Assumption Tests" in t for t in para_texts)
    assert any("Proportional Hazards" in t for t in para_texts)
    assert not any("unavailable" in t.lower() for t in para_texts)

    rl_images = [f for f in story if isinstance(f, RLImage)]
    assert len(rl_images) == 1
    assert "compare_survival_curves" in str(rl_images[0].filename)
    img_aspect = rl_images[0].drawHeight / rl_images[0].drawWidth
    assert np.isclose(img_aspect, png_aspect, rtol=0.05)
    assert rl_images[0].drawHeight <= 7.0 * 72 + 1.0

    # Heavily censored model -> PDF Fit Metrics renders "Not reached (inf)" cleanly
    df_heavy = df_train.copy()
    df_heavy["CNSR"] = 1
    df_heavy.loc[:4, "CNSR"] = 0
    heavy_dir = tmp_path / "heavy"
    heavy_dir.mkdir()
    monkeypatch.chdir(heavy_dir)
    m_heavy = isa.RAPID.create(
        data=df_heavy,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_heavy.fit()
    m_heavy.summary(plots=[])
    captured_stories.clear()
    m_heavy.report(format=["pdf"])
    heavy_pdfs = list(heavy_dir.glob("*.pdf"))
    assert len(heavy_pdfs) == 1
    heavy_tables = [f for f in captured_stories[0] if isinstance(f, Table)]
    table_cells = [
        str(cell)
        for tbl in heavy_tables
        for row in tbl._cellvalues
        for cell in row
    ]
    assert "Not reached (inf)" in table_cells

    # Non-Survival Logistic model with assumptions=True renders cleanly in summary() and PDF
    log_dir = tmp_path / "logistic_assump"
    log_dir.mkdir()
    monkeypatch.chdir(log_dir)
    df_log = pd.DataFrame({
        "y": df_train["EVENT"].astype(int),
        "x1": df_train["AGE"],
        "x2": (df_train["TRTA"] == "Treatment 2").astype(float),
    })
    m_log = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log.fit(assumptions=True)
    m_log.summary(plots=[])
    out_log = capsys.readouterr().out
    assert "ASSUMPTION TESTS" in out_log
    assert "Multicollinearity (VIF)" in out_log
    captured_stories.clear()
    m_log.report(format=["pdf"])
    assert len(list(log_dir.glob("*.pdf"))) == 1
    log_paras = [f.text for f in captured_stories[0] if isinstance(f, Paragraph)]
    assert any("Assumption Tests" in t for t in log_paras)
    assert any("Multicollinearity (VIF)" in t for t in log_paras)


def test_survival_report_plot_selection_defaults_direct_explicit_and_cross_family(
    tmp_path: Path, capsys, monkeypatch
):
    """Phase 2B.1 blocking fix: report() exports only intended plots across direct, summary, explicit & cross-family workflows."""
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate

    df_train, _ = _make_survival_dataset()
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: None)

    captured_stories = []
    orig_build = SimpleDocTemplate.build

    def _spy_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return orig_build(self, flowables, *args, **kwargs)

    monkeypatch.setattr(SimpleDocTemplate, "build", _spy_build)

    def _forbid_brier(*args, **kwargs):
        raise AssertionError("brier_score must not be invoked unless explicitly requested")

    # 1. Direct fit() -> report() without summary() (grouped Survival)
    dir_direct_grp = tmp_path / "direct_grp"
    dir_direct_grp.mkdir()
    monkeypatch.chdir(dir_direct_grp)
    m_grp = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_grp.fit()
    assert m_grp._displayed_plots is None
    m_grp.plots_map["brier_score"] = _forbid_brier

    captured_stories.clear()
    m_grp.report(format=["png", "pdf"])
    capsys.readouterr()
    pngs = list(dir_direct_grp.glob("*.png"))
    assert len(pngs) == 1
    assert "compare_survival_curves" in pngs[0].name
    story = captured_stories[0]
    rl_imgs = [f for f in story if isinstance(f, RLImage)]
    paras = [f.text for f in story if isinstance(f, Paragraph)]
    assert len(rl_imgs) == 1
    assert "compare_survival_curves" in str(rl_imgs[0].filename)
    assert not any("unavailable" in t.lower() for t in paras)

    # 2. Direct fit() -> report() without summary() (ungrouped Survival)
    dir_direct_ov = tmp_path / "direct_ov"
    dir_direct_ov.mkdir()
    monkeypatch.chdir(dir_direct_ov)
    m_ov = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_ov.fit()
    assert m_ov._displayed_plots is None
    m_ov.plots_map["brier_score"] = _forbid_brier

    captured_stories.clear()
    m_ov.report(format=["png", "pdf"])
    capsys.readouterr()
    pngs_ov = list(dir_direct_ov.glob("*.png"))
    assert len(pngs_ov) == 1
    assert "survival_curve" in pngs_ov[0].name
    rl_imgs_ov = [f for f in captured_stories[0] if isinstance(f, RLImage)]
    assert len(rl_imgs_ov) == 1
    assert "survival_curve" in str(rl_imgs_ov[0].filename)

    # After default summary(), ungrouped Survival records ["survival_curve"]
    m_ov.summary()
    capsys.readouterr()
    assert m_ov._displayed_plots == ["survival_curve"]

    # 3. Explicit summary(plots=[...]) -> report() preserves exact selection
    dir_explicit = tmp_path / "explicit"
    dir_explicit.mkdir()
    monkeypatch.chdir(dir_explicit)
    m_grp.summary(plots=["compare_survival_curves", "schoenfeld_residuals"])
    capsys.readouterr()
    assert m_grp._displayed_plots == ["compare_survival_curves", "schoenfeld_residuals"]

    captured_stories.clear()
    m_grp.report(format=["png", "pdf"])
    capsys.readouterr()
    explicit_pngs = sorted(p.name for p in dir_explicit.glob("*.png"))
    # 1 grouped KM + 2 Schoenfeld residual plots (TRTA & AGE)
    assert len(explicit_pngs) == 3
    assert sum("compare_survival_curves" in n for n in explicit_pngs) == 1
    assert sum("schoenfeld_residuals" in n for n in explicit_pngs) == 2
    rl_imgs_exp = [f for f in captured_stories[0] if isinstance(f, RLImage)]
    assert len(rl_imgs_exp) == 3
    assert not any(
        "unavailable" in f.text.lower()
        for f in captured_stories[0]
        if isinstance(f, Paragraph)
    )

    # 4. summary(plots=[]) -> report() suppresses all figures in PNG and PDF
    dir_empty = tmp_path / "empty_plots"
    dir_empty.mkdir()
    monkeypatch.chdir(dir_empty)
    m_grp.summary(plots=[])
    capsys.readouterr()
    assert m_grp._displayed_plots == []

    captured_stories.clear()
    m_grp.report(format=["png", "pdf"])
    capsys.readouterr()
    assert list(dir_empty.glob("*.png")) == []
    assert [f for f in captured_stories[0] if isinstance(f, RLImage)] == []
    assert not any(
        f.text == "Figures"
        for f in captured_stories[0]
        if isinstance(f, Paragraph)
    )

    # 5. Cross-family: Logistic summary() records its 2 default plots & report() exports them
    dir_log = tmp_path / "logistic_default_report"
    dir_log.mkdir()
    monkeypatch.chdir(dir_log)
    df_log = pd.DataFrame({
        "y": df_train["EVENT"].astype(int),
        "x1": df_train["AGE"],
        "x2": (df_train["TRTA"] == "Treatment 2").astype(float),
    })
    m_log = isa.RAPID.create(
        data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"]
    )
    m_log.fit()
    m_log.summary()
    capsys.readouterr()
    assert m_log._displayed_plots == ["binned_residuals", "cooks_distance"]

    captured_stories.clear()
    m_log.report(format=["png", "pdf"])
    capsys.readouterr()
    log_pngs = sorted(p.name for p in dir_log.glob("*.png"))
    assert len(log_pngs) == 2
    assert any("binned_residuals" in n for n in log_pngs)
    assert any("cooks_distance" in n for n in log_pngs)
    assert len([f for f in captured_stories[0] if isinstance(f, RLImage)]) == 2

    # 6. Cross-family: LCA _default_plots priority remains unchanged
    rng = np.random.default_rng(42)
    df_lca = pd.DataFrame({f"s{i}": rng.binomial(1, 0.4, size=60) for i in range(4)})
    m_lca = isa.RAPID.create(
        data=df_lca,
        model="lca",
        measurement_vars=["s0", "s1", "s2", "s3"],
        n_clusters=2,
        random_seed=42,
    )
    m_lca.fit(bootstrap=False, param_grid={"n_clusters": [1, 2]})
    m_lca.summary()
    capsys.readouterr()
    assert m_lca._displayed_plots == [
        p for p in m_lca._default_plots if p in m_lca.plots_map
    ]
    assert len(m_lca._displayed_plots) == 5


# ============================================================================
# PHASE 2B.2 — ADDITIONAL SURVIVAL DIAGNOSTICS
# (log_minus_log, cox_snell_residuals, dfbeta)
# ============================================================================


def test_survival_log_minus_log_grouped_ungrouped_edge_cases_and_no_refit(monkeypatch):
    """Phase 2B.2: log_minus_log matches -ln(-ln(S(t))) vs raw time, handles edge cases, never refits KM."""
    df_train, _ = _make_survival_dataset()

    # 1. Grouped Survival model
    m_grp = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["TRTA", "AGE"],
        group_var="TRTA",
        penalizer=0.1,
    )
    m_grp.fit()
    assert "log_minus_log" in m_grp.plots_map

    # Snapshot fitted state to assert zero mutation
    params_before = m_grp.fitted_model.params_.copy()
    metrics_before = dict(m_grp.metrics)
    km_before = {k: v.survival_function_.copy() for k, v in m_grp.km_by_group.items()}

    # Independent lifelines reference per group
    ref_lml = {}
    for arm in ["Treatment 1", "Treatment 2"]:
        sub = df_train[df_train["TRTA"] == arm]
        km_ref = KaplanMeierFitter().fit(sub["AVAL"], event_observed=1 - sub["CNSR"], label=arm)
        sf = km_ref.survival_function_
        t = sf.index.to_numpy(dtype=float)
        s = sf.iloc[:, 0].to_numpy(dtype=float)
        mask = (s > 0.0) & (s < 1.0) & np.isfinite(t) & np.isfinite(s)
        ref_lml[arm] = (t[mask], -np.log(-np.log(s[mask])))

    # Forbid KaplanMeierFitter.fit during log_minus_log to prove zero KM refitting
    def _forbid_km_fit(*args, **kwargs):
        raise AssertionError("log_minus_log must reuse existing fitted KM models without refitting")

    monkeypatch.setattr(KaplanMeierFitter, "fit", _forbid_km_fit)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig_pl = m_grp.plots_map["log_minus_log"](backend="plotly")
        fig_mp = m_grp.plots_map["log_minus_log"](backend="matplotlib")

    # Plotly verification: exact transformation, raw time axis, clear labels, PH note
    traces_by_name = {tr.name: tr for tr in fig_pl.data}
    assert set(traces_by_name.keys()) == {"Treatment 1", "Treatment 2"}
    assert "DAYS" in fig_pl.layout.xaxis.title.text
    assert "-ln(-ln(S(t)))" in fig_pl.layout.yaxis.title.text
    note_texts = [ann.text.lower() for ann in (fig_pl.layout.annotations or [])]
    assert any("schoenfeld" in txt and "visual" in txt for txt in note_texts)

    for arm in ["Treatment 1", "Treatment 2"]:
        tr = traces_by_name[arm]
        t_ref, y_ref = ref_lml[arm]
        assert tr.line.shape == "hv"
        np.testing.assert_allclose(np.asarray(tr.x, dtype=float), t_ref, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(tr.y, dtype=float), y_ref, rtol=1e-12)
        assert np.all(np.isfinite(tr.x)) and np.all(np.isfinite(tr.y))

    # Matplotlib parity verification
    ax = fig_mp.axes[0]
    mp_lines = {line.get_label(): line for line in ax.get_lines()}
    assert set(mp_lines.keys()) == {"Treatment 1", "Treatment 2"}
    assert "DAYS" in ax.get_xlabel()
    assert "-ln(-ln(S(t)))" in ax.get_ylabel()
    fig_texts = [txt.get_text().lower() for txt in fig_mp.texts]
    assert any("schoenfeld" in txt and "visual" in txt for txt in fig_texts)
    for arm in ["Treatment 1", "Treatment 2"]:
        t_ref, y_ref = ref_lml[arm]
        assert mp_lines[arm].get_drawstyle() == "steps-post"
        np.testing.assert_allclose(mp_lines[arm].get_xdata(), t_ref, rtol=1e-12)
        np.testing.assert_allclose(mp_lines[arm].get_ydata(), y_ref, rtol=1e-12)
    plt.close(fig_mp)

    # 2. Ungrouped Survival model uses Overall fitted KM without refitting
    monkeypatch.undo()
    m_ov = isa.RAPID.create(
        data=df_train,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_ov.fit()
    sf_ov = m_ov.km_model.survival_function_
    t_ov = sf_ov.index.to_numpy(dtype=float)
    s_ov = sf_ov.iloc[:, 0].to_numpy(dtype=float)
    mask_ov = (s_ov > 0.0) & (s_ov < 1.0)

    monkeypatch.setattr(KaplanMeierFitter, "fit", _forbid_km_fit)
    fig_ov_pl = m_ov.plots_map["log_minus_log"](backend="plotly")
    fig_ov_mp = m_ov.plots_map["log_minus_log"](backend="matplotlib")
    assert len(fig_ov_pl.data) == 1
    assert fig_ov_pl.data[0].name == "Overall"
    np.testing.assert_allclose(np.asarray(fig_ov_pl.data[0].x, dtype=float), t_ov[mask_ov], rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(fig_ov_pl.data[0].y, dtype=float),
        -np.log(-np.log(s_ov[mask_ov])),
        rtol=1e-12,
    )
    assert len(fig_ov_mp.axes[0].get_lines()) == 1
    plt.close(fig_ov_mp)
    monkeypatch.undo()

    # 3. Edge cases: S(t)=1, S(t)=0, t=0 event (0 < S(0) < 1), all-censored, nonfinite values
    km_edge = KaplanMeierFitter().fit([0.0, 1.0, 2.0, 5.0], event_observed=[1, 0, 1, 1], label="Edge")
    km_all_cens = KaplanMeierFitter().fit([1.0, 2.0, 3.0], event_observed=[0, 0, 0], label="AllCens")

    class _FakeNonfiniteKMF:
        survival_function_ = pd.DataFrame(
            {"Bad": [1.0, np.nan, 0.75, np.inf, 0.25, 0.0, -0.1, 1.2]},
            index=[0.0, 1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0],
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        curves = compute_log_minus_log_survival({
            "Edge": km_edge,
            "AllCens": km_all_cens,
            "Nonfinite": _FakeNonfiniteKMF(),
        })
        # Edge includes t=0 because event at t=0 yields S(0)=0.75 in (0, 1), excludes S(5)=0.0
        assert 0.0 in curves["Edge"]["time"].values
        assert 5.0 not in curves["Edge"]["time"].values
        assert np.all(np.isfinite(curves["Edge"]["log_minus_log"].values))
        # All-censored has S(t)==1 everywhere -> empty finite curve
        assert curves["AllCens"].empty
        # Nonfinite retains only (t=2.0, S=0.75)
        assert len(curves["Nonfinite"]) == 1
        assert np.isclose(curves["Nonfinite"]["time"].iloc[0], 2.0)
        assert np.isclose(
            curves["Nonfinite"]["log_minus_log"].iloc[0],
            -np.log(-np.log(0.75)),
            rtol=1e-12,
        )

        # Rendering all-censored & single-point curves on both backends succeeds without error
        for km_dict in [{"AllCens": km_all_cens}, {"Nonfinite": _FakeNonfiniteKMF()}]:
            f_p = log_minus_log_plot(kmf_dict=km_dict, backend="plotly")
            f_m = log_minus_log_plot(kmf_dict=km_dict, backend="matplotlib")
            assert isinstance(f_p, go.Figure)
            assert isinstance(f_m, plt.Figure)
            plt.close(f_m)

    # Zero model mutation verified
    pd.testing.assert_series_equal(m_grp.fitted_model.params_, params_before)
    assert m_grp.metrics == metrics_before
    for k, sf_prev in km_before.items():
        pd.testing.assert_frame_equal(m_grp.km_by_group[k].survival_function_, sf_prev)


def test_survival_cox_snell_residuals_alignment_formulas_and_lifelines_parity():
    """Phase 2B.2: cox_snell_residuals preserves shuffled indices, handles formulas, matches lifelines NA."""
    df_train, _ = _make_survival_dataset()
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(df_train))
    df_shuf = df_train.iloc[perm].copy()
    df_shuf.index = (np.arange(len(df_shuf)) * 5 + 200)[perm]
    df_shuf.loc[df_shuf.index[0], "CNSR"] = np.nan  # missing observation dropped in model_data

    # 1. Numerical-only Cox model: verify against lifelines martingale (cox_snell = E - martingale)
    m_num = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE"],
        penalizer=0.1,
    )
    m_num.fit()
    assert "cox_snell_residuals" in m_num.plots_map

    cs_num = _compute_cox_snell_residuals(
        m_num.fitted_model, m_num.model_data, "AVAL", m_num.event_var
    )
    assert cs_num.index.equals(m_num.model_data.index)
    ref_mart = m_num.fitted_model.compute_residuals(m_num.model_data, "martingale").reindex(
        m_num.model_data.index
    )
    expected_cs_num = m_num.model_data[m_num.event_var].to_numpy(dtype=float) - ref_mart["martingale"].to_numpy(dtype=float)
    np.testing.assert_allclose(cs_num["cox_snell"].to_numpy(dtype=float), expected_cs_num, rtol=1e-10, atol=1e-12)

    # 2. Formula + categorical Cox model with shuffled non-contiguous index
    m_cat = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA, Treatment(reference='Treatment 1')) + AGE",
        group_var="TRTA",
        penalizer=0.1,
    )
    m_cat.fit()
    params_before = m_cat.fitted_model.params_.copy()
    result_before = m_cat.result_df.copy()
    metrics_before = dict(m_cat.metrics)

    cs_cat = _compute_cox_snell_residuals(
        m_cat.fitted_model, m_cat.model_data, "AVAL", m_cat.event_var
    )
    assert cs_cat.index.equals(m_cat.model_data.index)

    # Independent lifelines reference computation
    ph_ref = m_cat.fitted_model.predict_partial_hazard(m_cat.model_data).reindex(m_cat.model_data.index)
    h0 = m_cat.fitted_model.baseline_cumulative_hazard_.iloc[:, 0]
    h0_at_t = np.array([
        float(h0.loc[:t].iloc[-1]) if not h0.loc[:t].empty else 0.0
        for t in m_cat.model_data["AVAL"].to_numpy(dtype=float)
    ])
    expected_cs_cat = ph_ref.to_numpy(dtype=float) * h0_at_t
    np.testing.assert_allclose(cs_cat["cox_snell"].to_numpy(dtype=float), expected_cs_cat, rtol=1e-12, atol=1e-12)

    # Independent Nelson-Aalen fit on Cox-Snell residuals with original event indicators
    naf_ref = NelsonAalenFitter().fit(
        expected_cs_cat,
        event_observed=m_cat.model_data[m_cat.event_var].to_numpy(dtype=float),
    )
    naf_ref_x = naf_ref.cumulative_hazard_.index.to_numpy(dtype=float)
    naf_ref_y = naf_ref.cumulative_hazard_.iloc[:, 0].to_numpy(dtype=float)

    _, curve_df = compute_cox_snell_nelson_aalen(
        cs_cat["cox_snell"].to_numpy(dtype=float),
        cs_cat[m_cat.event_var].to_numpy(dtype=float),
    )
    np.testing.assert_allclose(curve_df["cox_snell"].to_numpy(dtype=float), naf_ref_x, rtol=1e-12)
    np.testing.assert_allclose(curve_df["cumulative_hazard"].to_numpy(dtype=float), naf_ref_y, rtol=1e-12)

    # Plotly & Matplotlib parity: NA step curve + 45-degree reference line + matching non-negative limits
    fig_pl = m_cat.plots_map["cox_snell_residuals"](backend="plotly")
    fig_mp = m_cat.plots_map["cox_snell_residuals"](backend="matplotlib")

    assert len(fig_pl.data) == 2
    na_tr, ref_tr = fig_pl.data[0], fig_pl.data[1]
    assert na_tr.line.shape == "hv"
    np.testing.assert_allclose(np.asarray(na_tr.x, dtype=float), naf_ref_x, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(na_tr.y, dtype=float), naf_ref_y, rtol=1e-12)
    # 45-degree reference line y == x starting at (0, 0)
    np.testing.assert_allclose(np.asarray(ref_tr.x, dtype=float), np.asarray(ref_tr.y, dtype=float), rtol=1e-12)
    assert float(ref_tr.x[0]) == 0.0 and float(ref_tr.x[-1]) > 0.0
    assert fig_pl.layout.xaxis.range[0] == 0.0 and fig_pl.layout.yaxis.range[0] == 0.0
    assert np.isclose(fig_pl.layout.xaxis.range[1], fig_pl.layout.yaxis.range[1], rtol=1e-12)
    assert "Cox-Snell" in fig_pl.layout.xaxis.title.text
    assert "Cumulative Hazard" in fig_pl.layout.yaxis.title.text

    ax = fig_mp.axes[0]
    lines = ax.get_lines()
    assert len(lines) == 2
    assert lines[0].get_drawstyle() == "steps-post"
    np.testing.assert_allclose(lines[0].get_xdata(), naf_ref_x, rtol=1e-12)
    np.testing.assert_allclose(lines[0].get_ydata(), naf_ref_y, rtol=1e-12)
    np.testing.assert_allclose(lines[1].get_xdata(), lines[1].get_ydata(), rtol=1e-12)
    assert ax.get_xlim()[0] == 0.0 and ax.get_ylim()[0] == 0.0
    assert np.isclose(ax.get_xlim()[1], ax.get_ylim()[1], rtol=1e-12)
    assert "Cox-Snell" in ax.get_xlabel()
    assert "Cumulative Hazard" in ax.get_ylabel()
    plt.close(fig_mp)

    # 3. Edge cases: nonfinite duration in helper, nonfinite/negative values, all-censored, empty valid set
    df_nan_t = m_num.model_data.iloc[:5].copy()
    df_nan_t.loc[df_nan_t.index[0], "AVAL"] = np.nan
    cs_nan_t = _compute_cox_snell_residuals(m_num.fitted_model, df_nan_t, "AVAL", m_num.event_var)
    assert np.isnan(cs_nan_t.loc[df_nan_t.index[0], "cox_snell"])
    assert np.all(np.isfinite(cs_nan_t["cox_snell"].iloc[1:].to_numpy(dtype=float)))

    for r_arr, e_arr in [
        (np.array([0.0, 0.2, np.nan, -0.5, np.inf, 0.8]), np.array([0, 1, 1, 1, 0, 1])),
        (np.array([0.1, 0.4, 0.9]), np.array([0, 0, 0])),
        (np.array([np.nan, np.inf, -1.0]), np.array([1, 0, 1])),
    ]:
        f_p = cox_snell_residuals_plot(r_arr, e_arr, backend="plotly")
        f_m = cox_snell_residuals_plot(r_arr, e_arr, backend="matplotlib")
        assert isinstance(f_p, go.Figure)
        assert isinstance(f_m, plt.Figure)
        plt.close(f_m)

    # Zero model mutation verified
    pd.testing.assert_series_equal(m_cat.fitted_model.params_, params_before)
    pd.testing.assert_frame_equal(m_cat.result_df, result_before)
    assert m_cat.metrics == metrics_before


def test_survival_dfbeta_alignment_formulas_multicovariate_and_lifelines_parity():
    """Phase 2B.2: dfbeta matches lifelines delta_beta, preserves indices/names, handles many covariates cleanly."""
    df_train, _ = _make_survival_dataset()
    rng = np.random.default_rng(314)
    perm = rng.permutation(len(df_train))
    df_shuf = df_train.iloc[perm].copy()
    df_shuf.index = (np.arange(len(df_shuf)) * 4 + 50)[perm]
    df_shuf["X2"] = rng.normal(0.0, 1.0, size=len(df_shuf))
    df_shuf.loc[df_shuf.index[0], "CNSR"] = np.nan

    # 1. Numerical Cox model
    m_num = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        independent_vars=["AGE", "X2"],
        penalizer=0.1,
    )
    m_num.fit()
    assert "dfbeta" in m_num.plots_map

    db_num = _compute_dfbeta_residuals(m_num.fitted_model, m_num.model_data)
    ref_db_num = m_num.fitted_model.compute_residuals(m_num.model_data, kind="delta_beta").reindex(
        m_num.model_data.index
    )
    assert db_num.index.equals(m_num.model_data.index)
    assert list(db_num.columns) == list(ref_db_num.columns) == ["AGE", "X2"]
    np.testing.assert_allclose(db_num.to_numpy(dtype=float), ref_db_num.to_numpy(dtype=float), rtol=1e-12, atol=1e-12)

    # 2. Formula + categorical Cox model
    m_cat = isa.RAPID.create(
        data=df_shuf,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA, Treatment(reference='Treatment 1')) + AGE + X2",
        group_var="TRTA",
        penalizer=0.1,
    )
    m_cat.fit()
    params_before = m_cat.fitted_model.params_.copy()
    metrics_before = dict(m_cat.metrics)

    db_cat = _compute_dfbeta_residuals(m_cat.fitted_model, m_cat.model_data)
    ref_db_cat = m_cat.fitted_model.compute_residuals(m_cat.model_data, kind="delta_beta").reindex(
        m_cat.model_data.index
    )
    assert db_cat.index.equals(m_cat.model_data.index)
    assert list(db_cat.columns) == list(ref_db_cat.columns)
    assert len(db_cat.columns) == 3
    np.testing.assert_allclose(db_cat.to_numpy(dtype=float), ref_db_cat.to_numpy(dtype=float), rtol=1e-12, atol=1e-12)

    # Plotly & Matplotlib parity on 3-covariate formula model
    fig_pl = m_cat.plots_map["dfbeta"](backend="plotly")
    fig_mp = m_cat.plots_map["dfbeta"](backend="matplotlib")
    assert isinstance(fig_pl, go.Figure)
    assert isinstance(fig_mp, plt.Figure)

    # Every covariate has its own trace matching exact observation index and delta_beta values
    main_traces = {tr.name: tr for tr in fig_pl.data if tr.mode == "markers"}
    assert set(main_traces.keys()) == set(db_cat.columns)
    for col in db_cat.columns:
        tr = main_traces[col]
        np.testing.assert_allclose(
            np.asarray(tr.x, dtype=float),
            db_cat.index.to_numpy(dtype=float),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(tr.y, dtype=float),
            db_cat[col].to_numpy(dtype=float),
            rtol=1e-12,
        )
        assert list(tr.customdata) == [str(idx) for idx in db_cat.index]

    # Note explicitly avoids formal statistical significance claims
    pl_notes = [ann.text.lower() for ann in (fig_pl.layout.annotations or [])]
    assert any("not a formal" in txt and "significance" in txt for txt in pl_notes)

    mp_titles = [ax.get_title() for ax in fig_mp.axes if ax.get_visible()]
    assert mp_titles == list(db_cat.columns)
    mp_notes = [t.get_text().lower() for t in fig_mp.texts]
    assert any("not a formal" in txt and "significance" in txt for txt in mp_notes)
    plt.close(fig_mp)

    # 3. Multiple covariates (> 6) paginate cleanly without excessive clutter + string indices + NaNs
    n_obs = 30
    wide_df = pd.DataFrame(
        {f"cov_{j}": rng.normal(0.0, 0.02, size=n_obs) for j in range(8)},
        index=[f"PAT-{i:03d}" for i in range(n_obs)],
    )
    wide_df.iloc[0, 0] = np.nan
    wide_df.iloc[1, 1] = np.inf

    figs_wide_pl = dfbeta_plot(wide_df, backend="plotly", max_panels_per_fig=6)
    figs_wide_mp = dfbeta_plot(wide_df, backend="matplotlib", max_panels_per_fig=6)
    assert isinstance(figs_wide_pl, list) and len(figs_wide_pl) == 2
    assert isinstance(figs_wide_mp, list) and len(figs_wide_mp) == 2
    # Page 1 has 6 covariates, Page 2 has 2 covariates
    p1_traces = [tr.name for tr in figs_wide_pl[0].data if tr.mode == "markers"]
    p2_traces = [tr.name for tr in figs_wide_pl[1].data if tr.mode == "markers"]
    assert p1_traces == [f"cov_{j}" for j in range(6)]
    assert p2_traces == [f"cov_{j}" for j in range(6, 8)]
    # String IDs preserved in customdata (first row NaN dropped for cov_0)
    cov0_tr = [tr for tr in figs_wide_pl[0].data if tr.name == "cov_0"][0]
    assert len(cov0_tr.customdata) == n_obs - 1
    assert "PAT-000" not in list(cov0_tr.customdata)
    assert "PAT-001" in list(cov0_tr.customdata)
    for f in figs_wide_mp:
        plt.close(f)

    # Zero model mutation verified
    pd.testing.assert_series_equal(m_cat.fitted_model.params_, params_before)
    assert m_cat.metrics == metrics_before


def test_survival_phase2b2_on_demand_selection_and_report_export(
    tmp_path: Path, capsys, monkeypatch
):
    """Phase 2B.2: New diagnostics are strictly on-demand, respect explicit selection, and export PNG/PDF."""
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate

    df_train, _ = _make_survival_dataset()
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
        penalizer=0.1,
    )
    model.fit()
    params_before = model.fitted_model.params_.copy()

    # 1. Default summary() and direct report() MUST NOT invoke the 3 on-demand diagnostics
    orig_fns = {
        k: model.plots_map[k]
        for k in ("log_minus_log", "cox_snell_residuals", "dfbeta")
    }

    def _forbid_on_demand(*args, **kwargs):
        raise AssertionError("Phase 2B.2 on-demand diagnostic must not run by default")

    for k in orig_fns:
        model.plots_map[k] = _forbid_on_demand

    dir_default = tmp_path / "default_only"
    dir_default.mkdir()
    monkeypatch.chdir(dir_default)
    captured_stories.clear()
    model.report(format=["png", "pdf"])
    capsys.readouterr()
    default_pngs = [p.name for p in dir_default.glob("*.png")]
    assert len(default_pngs) == 1 and "compare_survival_curves" in default_pngs[0]

    model.summary()
    capsys.readouterr()
    assert model._displayed_plots == ["compare_survival_curves"]

    # Restore real diagnostic plot callables
    for k, fn in orig_fns.items():
        model.plots_map[k] = fn

    # 2. Explicit summary(plots=[...]) with all three new diagnostics -> report() exports all 3 in PNG & PDF
    dir_diag = tmp_path / "explicit_diag"
    dir_diag.mkdir()
    monkeypatch.chdir(dir_diag)
    requested = ["log_minus_log", "cox_snell_residuals", "dfbeta"]
    model.summary(plots=requested)
    capsys.readouterr()
    assert model._displayed_plots == requested

    captured_stories.clear()
    model.report(format=["png", "pdf"])
    capsys.readouterr()

    diag_pngs = sorted(p.name for p in dir_diag.glob("*.png"))
    assert len(diag_pngs) == 3
    for name in requested:
        assert sum(name in fn for fn in diag_pngs) == 1

    pdfs = list(dir_diag.glob("*.pdf"))
    assert len(pdfs) == 1 and pdfs[0].stat().st_size > 2000
    assert len(captured_stories) == 1
    rl_imgs = [f for f in captured_stories[0] if isinstance(f, RLImage)]
    paras = [f.text for f in captured_stories[0] if isinstance(f, Paragraph)]
    assert len(rl_imgs) == 3
    for name in requested:
        assert any(name in str(img.filename) for img in rl_imgs)
    assert not any("unavailable" in t.lower() for t in paras)

    # 3. summary(plots=[]) suppresses all figures in both summary() and report()
    dir_empty = tmp_path / "suppressed"
    dir_empty.mkdir()
    monkeypatch.chdir(dir_empty)
    model.summary(plots=[])
    capsys.readouterr()
    assert model._displayed_plots == []

    captured_stories.clear()
    model.report(format=["png", "pdf"])
    capsys.readouterr()
    assert list(dir_empty.glob("*.png")) == []
    assert [f for f in captured_stories[0] if isinstance(f, RLImage)] == []

    # No fitted-model mutation across all summary/report cycles
    pd.testing.assert_series_equal(model.fitted_model.params_, params_before)


def test_survival_phase2b2_f1_duplicate_index_guards_only_affected_diagnostics(
    tmp_path: Path, capsys, monkeypatch
):
    """Phase 2B.2 (F1): Duplicate indices raise informative ValueError in cox_snell & dfbeta without breaking fit/default report."""
    df_train, _ = _make_survival_dataset(n_per_arm=40)
    df_dup = df_train.copy()
    # Deliberately assign duplicate observation indices
    df_dup.index = [i // 2 for i in range(len(df_dup))]
    assert not df_dup.index.is_unique

    # General fit() and default summary()/report() MUST remain unaffected
    m_dup = isa.RAPID.create(
        data=df_dup,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA) + AGE",
        group_var="TRTA",
        penalizer=0.1,
    )
    m_dup.fit()
    orig_index = m_dup.model_data.index.copy()

    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: None)
    monkeypatch.chdir(tmp_path)
    m_dup.summary()
    capsys.readouterr()
    assert m_dup._displayed_plots == ["compare_survival_curves"]
    m_dup.report(format=["png"])
    capsys.readouterr()
    assert len(list(tmp_path.glob("*compare_survival_curves*.png"))) == 1

    # Both cox_snell_residuals and dfbeta reject duplicate indices with an informative ValueError
    with pytest.raises(ValueError, match=r"unique.*reset_index\(drop=True\)"):
        _compute_cox_snell_residuals(m_dup.fitted_model, m_dup.model_data, "AVAL", m_dup.event_var)

    with pytest.raises(ValueError, match=r"unique.*reset_index\(drop=True\)"):
        m_dup.plots_map["cox_snell_residuals"](backend="plotly")

    with pytest.raises(ValueError, match=r"unique.*reset_index\(drop=True\)"):
        _compute_dfbeta_residuals(m_dup.fitted_model, m_dup.model_data)

    with pytest.raises(ValueError, match=r"unique.*reset_index\(drop=True\)"):
        m_dup.plots_map["dfbeta"](backend="plotly")

    # Fitted model's DataFrame index must NOT be silently reset or mutated
    assert m_dup.model_data.index.equals(orig_index)
    assert not m_dup.model_data.index.is_unique

    # Unique non-contiguous shuffled indices continue to work cleanly
    rng = np.random.default_rng(77)
    perm = rng.permutation(len(df_train))
    df_unique = df_train.iloc[perm].copy()
    df_unique.index = (np.arange(len(df_unique)) * 7 + 500)[perm]
    m_ok = isa.RAPID.create(
        data=df_unique,
        model="survival",
        duration_var="AVAL",
        censoring_var="CNSR",
        formula="C(TRTA) + AGE",
        group_var="TRTA",
        penalizer=0.1,
    )
    m_ok.fit()
    cs_ok = _compute_cox_snell_residuals(m_ok.fitted_model, m_ok.model_data, "AVAL", m_ok.event_var)
    db_ok = _compute_dfbeta_residuals(m_ok.fitted_model, m_ok.model_data)
    assert cs_ok.index.equals(m_ok.model_data.index)
    assert db_ok.index.equals(m_ok.model_data.index)


def test_survival_phase2b2_f2_degenerate_cox_snell_plots_plotly_and_matplotlib():
    """Phase 2B.2 (F2): Zero-event, all-zero, and single-point Cox-Snell plots annotate clearly and render visible markers."""
    # 1. Zero observed events with positive residuals -> step curve + uninformative zero-events annotation
    r_zero_ev = np.array([0.1, 0.4, 0.9, 1.3])
    e_zero_ev = np.array([0, 0, 0, 0])
    fp_ze = cox_snell_residuals_plot(r_zero_ev, e_zero_ev, backend="plotly")
    fm_ze = cox_snell_residuals_plot(r_zero_ev, e_zero_ev, backend="matplotlib")

    ze_pl_notes = [a.text.lower() for a in (fp_ze.layout.annotations or [])]
    assert any("no observed events" in t and "uninformative" in t for t in ze_pl_notes)
    assert fp_ze.layout.xaxis.range[0] == 0.0 and np.isfinite(fp_ze.layout.xaxis.range[1])
    assert np.isclose(fp_ze.layout.xaxis.range[1], fp_ze.layout.yaxis.range[1], rtol=1e-12)
    ref_tr = fp_ze.data[-1]
    np.testing.assert_allclose(np.asarray(ref_tr.x, dtype=float), np.asarray(ref_tr.y, dtype=float))

    ax_ze = fm_ze.axes[0]
    ze_mp_notes = [t.get_text().lower() for t in ax_ze.texts]
    assert any("no observed events" in t and "uninformative" in t for t in ze_mp_notes)
    assert ax_ze.get_xlim()[0] == 0.0 and np.isfinite(ax_ze.get_xlim()[1])
    assert np.isclose(ax_ze.get_xlim()[1], ax_ze.get_ylim()[1], rtol=1e-12)
    plt.close(fm_ze)

    # 2. All-zero Cox-Snell residuals with zero events -> single point rendered as visible marker + zero-events note
    r_all_zero = np.zeros(10)
    e_all_zero = np.zeros(10)
    fp_az = cox_snell_residuals_plot(r_all_zero, e_all_zero, backend="plotly")
    fm_az = cox_snell_residuals_plot(r_all_zero, e_all_zero, backend="matplotlib")

    assert fp_az.data[0].mode == "markers"
    assert len(fp_az.data[0].x) == 1
    az_pl_notes = [a.text.lower() for a in (fp_az.layout.annotations or [])]
    assert any("no observed events" in t and "uninformative" in t for t in az_pl_notes)
    assert fp_az.layout.xaxis.range == (0.0, 1.05) and fp_az.layout.yaxis.range == (0.0, 1.05)

    ax_az = fm_az.axes[0]
    assert len(ax_az.collections) == 1  # visible scatter marker instead of invisible 1-point step
    az_mp_notes = [t.get_text().lower() for t in ax_az.texts]
    assert any("no observed events" in t and "uninformative" in t for t in az_mp_notes)
    assert np.allclose(ax_az.get_xlim(), [0.0, 1.05]) and np.allclose(ax_az.get_ylim(), [0.0, 1.05])
    plt.close(fm_az)

    # 3. Exactly one valid curve point with events (all residuals == 0.0, some events == 1) -> visible marker + single-point note
    r_single = np.zeros(6)
    e_single = np.array([1, 1, 0, 1, 0, 0])
    fp_sp = cox_snell_residuals_plot(r_single, e_single, backend="plotly")
    fm_sp = cox_snell_residuals_plot(r_single, e_single, backend="matplotlib")

    assert fp_sp.data[0].mode == "markers"
    assert len(fp_sp.data[0].x) == 1 and float(fp_sp.data[0].y[0]) > 0.0
    sp_pl_notes = [a.text.lower() for a in (fp_sp.layout.annotations or [])]
    assert any("single residual point" in t and "uninformative" in t for t in sp_pl_notes)
    assert np.all(np.isfinite(fp_sp.layout.xaxis.range)) and np.all(np.isfinite(fp_sp.layout.yaxis.range))

    ax_sp = fm_sp.axes[0]
    assert len(ax_sp.collections) == 1
    sp_mp_notes = [t.get_text().lower() for t in ax_sp.texts]
    assert any("single residual point" in t and "uninformative" in t for t in sp_mp_notes)
    plt.close(fm_sp)

    # 4. Ordinary nondegenerate dataset -> step line, NO degenerate/uninformative annotation
    r_ok = np.array([0.05, 0.2, 0.45, 0.8, 1.2, 1.8])
    e_ok = np.array([1, 0, 1, 1, 0, 1])
    fp_ok = cox_snell_residuals_plot(r_ok, e_ok, backend="plotly")
    fm_ok = cox_snell_residuals_plot(r_ok, e_ok, backend="matplotlib")
    assert fp_ok.data[0].mode == "lines" and fp_ok.data[0].line.shape == "hv"
    assert not (fp_ok.layout.annotations or [])
    assert len(fm_ok.axes[0].texts) == 0
    assert fm_ok.axes[0].get_lines()[0].get_drawstyle() == "steps-post"
    plt.close(fm_ok)


def test_survival_phase2b2_f3_f4_dfbeta_unstandardized_labels_and_empty_panel_parity():
    """Phase 2B.2 (F3 & F4): Unstandardized y-axis labeling and empty-panel message parity across Plotly & Matplotlib."""
    df_mixed = pd.DataFrame(
        {
            "valid_cov": [0.015, -0.022, 0.008, -0.004],
            "empty_cov": [np.nan, np.inf, -np.inf, np.nan],
        },
        index=[10, 20, 30, 40],
    )

    fig_pl = dfbeta_plot(df_mixed, backend="plotly")
    fig_mp = dfbeta_plot(df_mixed, backend="matplotlib")

    expected_ylabel = "delta_beta (unstandardized Δβ)"

    # F3: Consistent unstandardized y-axis label in Plotly & Matplotlib (no SE standardization)
    assert fig_pl.layout.yaxis.title.text == expected_ylabel
    assert fig_pl.layout.yaxis2.title.text == expected_ylabel
    for ax in fig_mp.axes:
        if ax.get_visible():
            assert ax.get_ylabel() == expected_ylabel

    # F4: Empty covariate panel shows "No finite dfbeta values." in BOTH Plotly & Matplotlib without fabricating data
    empty_pl_ann = [
        a for a in (fig_pl.layout.annotations or [])
        if a.text == "No finite dfbeta values."
    ]
    assert len(empty_pl_ann) == 1
    assert empty_pl_ann[0].xref == "x2 domain" and empty_pl_ann[0].yref == "y2 domain"

    empty_tr = [tr for tr in fig_pl.data if tr.name == "empty_cov"][0]
    assert len(empty_tr.x) == 0 and len(empty_tr.y) == 0
    valid_tr = [tr for tr in fig_pl.data if tr.name == "valid_cov"][0]
    np.testing.assert_allclose(np.asarray(valid_tr.y, dtype=float), df_mixed["valid_cov"].to_numpy())

    assert [t.get_text() for t in fig_mp.axes[1].texts] == ["No finite dfbeta values."]
    assert len(fig_mp.axes[0].collections) >= 1
    assert len(fig_mp.axes[1].collections) == 0
    plt.close(fig_mp)
