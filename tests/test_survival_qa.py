"""Phase 1 & 2A QA regression tests for Survival Analysis."""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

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
    by_name = {tr.name: tr for tr in shown[0].data}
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
