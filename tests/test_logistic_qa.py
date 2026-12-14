"""Phase 1 QA regression tests for Logistic Regression (LOG-P1 through LOG-P4, calibration CI, link metadata)."""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from statsmodels.stats.proportion import proportion_confint

import isaric as isa
from isaric.modelevaluation.assumptions import test_binned_residuals as compute_binned_residuals
from isaric.modelevaluation.calibration import calibration_curve_wilson_ci
from isaric.visualization.lineplots import binned_residuals_plot


def _make_logistic_dataset(seed: int = 42, n: int = 240):
    rng = np.random.default_rng(seed)
    trta = rng.choice(
        ["Active Drug 10mg", "Active Drug 20mg", "Placebo"],
        size=n,
        p=[0.33, 0.34, 0.33],
    )
    age = rng.normal(55.0, 12.0, size=n)
    sex = rng.choice(["F", "M"], size=n)
    linpred = (
        -1.4
        + np.where(trta == "Active Drug 20mg", 1.9, np.where(trta == "Active Drug 10mg", 0.7, 0.0))
        + 0.035 * (age - 55.0)
        - 0.3 * (sex == "M")
    )
    probs = 1.0 / (1.0 + np.exp(-linpred))
    aval = rng.binomial(1, probs)
    df = pd.DataFrame({"AVAL": aval, "TRTA": trta, "AGE": age, "SEX": sex})
    return df.iloc[:170].reset_index(drop=True), df.iloc[170:].reset_index(drop=True)


def test_logistic_explicit_reference_level_matches_statsmodels():
    """LOG-P1: C(TRTA, Treatment(reference='Placebo')) matches independent statsmodels/Patsy."""
    df_train, _ = _make_logistic_dataset()
    formula = "AVAL ~ C(TRTA, Treatment(reference='Placebo')) + AGE"

    rapid_model = isa.RAPID.create(data=df_train, model="logistic", formula=formula)
    ret = rapid_model.fit()
    assert ret is rapid_model

    # Placebo must be the reference level (not a dummy indicator [T.Placebo])
    cols = list(rapid_model.X.columns)
    assert not any("[T.Placebo]" in c for c in cols)
    assert any("[T.Active Drug 10mg]" in c for c in cols)
    assert any("[T.Active Drug 20mg]" in c for c in cols)

    sm_ref = smf.glm(formula=formula, data=df_train, family=sm.families.Binomial()).fit()
    np.testing.assert_allclose(
        rapid_model.fitted_model.params.values,
        sm_ref.params.values,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        rapid_model.fitted_model.bse.values,
        sm_ref.bse.values,
        rtol=1e-10,
        atol=1e-12,
    )


def test_logistic_summary_metrics_and_default_plots(monkeypatch, capsys):
    """LOG-P2 & D1: summary() prints IC/pseudo-R2 + classification metrics and respects plots=[]."""
    df_train, _ = _make_logistic_dataset()
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **kw: shown.append(self))

    model = isa.RAPID.create(
        data=df_train,
        model="logistic",
        formula="AVAL ~ C(TRTA, Treatment(reference='Placebo')) + AGE",
    )
    model.fit()
    model.summary()
    out = capsys.readouterr().out

    for expected in [
        "FIT METRICS",
        "sensitivity",
        "specificity",
        "recall",
        "precision",
        "f1",
        "ppv (Positive Predictive Value)",
        "npv (Negative Predictive Value)",
        "log_likelihood",
        "aic",
        "bic",
        "mcfadden_r2",
        "efron_r2",
    ]:
        assert expected in out, f"Missing '{expected}' in Logistic summary() output"

    assert len(shown) == 2
    titles = [f.layout.title.text or "" for f in shown]
    assert any("Binned Residual" in t for t in titles)
    assert any("Cook's Distance" in t for t in titles)

    # Explicit plots=[] must suppress all figures
    shown.clear()
    model.summary(plots=[])
    capsys.readouterr()
    assert len(shown) == 0


def test_logistic_external_validation_formula_and_categorical_matches_statsmodels():
    """LOG-P4: External validation works for formula & categorical models without refitting."""
    df_train, df_ext = _make_logistic_dataset()
    formula = "AVAL ~ C(TRTA, Treatment(reference='Placebo')) + AGE"

    # 1. Formula-based model (independent_vars=None)
    m_formula = isa.RAPID.create(data=df_train, model="logistic", formula=formula)
    m_formula.fit()
    ext_res = m_formula.validation(external_data=df_ext)["external"]

    # Independent statsmodels reference on external data
    sm_ref = smf.glm(formula=formula, data=df_train, family=sm.families.Binomial()).fit()
    y_prob_ref = np.asarray(sm_ref.predict(df_ext), dtype=float)
    y_true_ref = df_ext["AVAL"].values
    y_pred_ref = (y_prob_ref >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_ref, y_pred_ref, labels=[0, 1]).ravel()

    assert ext_res["n_samples"] == len(df_ext)
    assert ext_res["n_events"] == int(y_true_ref.sum())
    assert np.isclose(ext_res["auc"], roc_auc_score(y_true_ref, y_prob_ref), rtol=1e-10, atol=1e-12)
    assert np.isclose(ext_res["brier_score"], brier_score_loss(y_true_ref, y_prob_ref), rtol=1e-10, atol=1e-12)
    assert np.isclose(ext_res["accuracy"], accuracy_score(y_true_ref, y_pred_ref), rtol=1e-10, atol=1e-12)
    assert np.isclose(ext_res["sensitivity"], tp / (tp + fn), rtol=1e-10, atol=1e-12)
    assert np.isclose(ext_res["specificity"], tn / (tn + fp), rtol=1e-10, atol=1e-12)

    # 2. External dataset missing one training category level must keep exact training reference/columns
    df_ext_subset = df_ext[df_ext["TRTA"] != "Active Drug 20mg"].reset_index(drop=True)
    ext_sub_res = m_formula.validation(external_data=df_ext_subset)["external"]
    y_prob_sub = np.asarray(sm_ref.predict(df_ext_subset), dtype=float)
    assert np.isclose(
        ext_sub_res["brier_score"],
        brier_score_loss(df_ext_subset["AVAL"].values, y_prob_sub),
        rtol=1e-10,
        atol=1e-12,
    )

    # 3. Categorical independent_vars path (non-formula create)
    m_cat = isa.RAPID.create(
        data=df_train,
        model="logistic",
        dependent_var="AVAL",
        independent_vars=["TRTA", "AGE"],
    )
    m_cat.fit()
    cat_res = m_cat.validation(external_data=df_ext)["external"]
    assert np.isclose(cat_res["brier_score"], ext_res["brier_score"], rtol=1e-10, atol=1e-12)

    # 4. Numerical-only predictors still work identically
    m_num = isa.RAPID.create(
        data=df_train,
        model="logistic",
        dependent_var="AVAL",
        independent_vars=["AGE"],
    )
    m_num.fit()
    num_res = m_num.validation(external_data=df_ext)["external"]
    assert 0.0 <= num_res["auc"] <= 1.0

    # 5. Unseen categorical level must raise informative ValueError
    df_unseen = df_ext.copy()
    df_unseen.loc[0, "TRTA"] = "Active Drug 50mg"
    with pytest.raises(ValueError, match="unseen categorical level.*TRTA.*Active Drug 50mg"):
        m_formula.validation(external_data=df_unseen)

    # 6. Missing raw column must raise informative ValueError
    with pytest.raises(ValueError, match="missing required columns.*AGE"):
        m_formula.validation(external_data=df_ext[["AVAL", "TRTA"]])


def test_binned_residuals_handles_empty_and_singleton_bins_without_polygon_split():
    """LOG-P3: Empty & singleton bins produce no ddof warnings, no fabricated SEs, and contiguous band."""
    # Construct probabilities with empty bins (0.6..0.7, 0.9..1.0) and a singleton bin (0.85)
    y_prob = np.array([
        0.05, 0.08, 0.12, 0.15, 0.18,
        0.22, 0.25, 0.28, 0.33, 0.37,
        0.42, 0.45, 0.48, 0.52, 0.57,
        0.85,  # singleton bin
    ])
    y_true = np.array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1], dtype=float)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = compute_binned_residuals(y_true, y_prob, n_bins=10)

    # No Degrees of freedom <= 0 RuntimeWarning from singleton bin
    assert not any("Degrees of freedom" in str(w.message) for w in caught)

    # Singleton bin has finite bin_center & mean_residual, but NaN SE (not fabricated)
    singleton_idx = np.where(res["n_per_bin"] == 1)[0]
    assert len(singleton_idx) == 1
    si = singleton_idx[0]
    assert np.isfinite(res["bin_centers"][si])
    assert np.isfinite(res["mean_residuals"][si])
    assert np.isnan(res["se"][si])
    assert np.isnan(res["lower_bound"][si])
    assert np.isnan(res["upper_bound"][si])

    # Bounds are centered at 0 (±2*SE) for all bins with n >= 2
    valid_se = np.isfinite(res["se"])
    np.testing.assert_allclose(res["lower_bound"][valid_se], -2.0 * res["se"][valid_se])
    np.testing.assert_allclose(res["upper_bound"][valid_se], 2.0 * res["se"][valid_se])

    # Plotly backend: single contiguous, non-self-crossing polygon with zero NaNs
    fig_pl = binned_residuals_plot(
        bin_centers=res["bin_centers"],
        mean_residuals=res["mean_residuals"],
        lower_bound=res["lower_bound"],
        upper_bound=res["upper_bound"],
        n_per_bin=res["n_per_bin"],
        backend="plotly",
    )
    band_trace = fig_pl.data[0]
    pts_trace = fig_pl.data[1]
    bx = np.asarray(band_trace.x, dtype=float)
    by = np.asarray(band_trace.y, dtype=float)
    assert np.all(np.isfinite(bx))
    assert np.all(np.isfinite(by))
    half = len(bx) // 2
    # Upper edge strictly ascending in x; lower edge exact reverse (no self-crossing)
    assert np.all(np.diff(bx[:half]) > 0)
    np.testing.assert_allclose(bx[half:], bx[:half][::-1])
    assert np.all(by[:half] >= by[half:][::-1])
    # Singleton bin still plotted as a marker (more plotted points than finite-SE band bins)
    assert len(pts_trace.x) == int(np.sum(res["n_per_bin"] > 0))
    assert half == int(np.sum(res["n_per_bin"] >= 2))

    # Matplotlib backend also renders cleanly with finite fill_between vertices
    fig_mp = binned_residuals_plot(
        bin_centers=res["bin_centers"],
        mean_residuals=res["mean_residuals"],
        lower_bound=res["lower_bound"],
        upper_bound=res["upper_bound"],
        n_per_bin=res["n_per_bin"],
        backend="matplotlib",
    )
    ax = fig_mp.axes[0]
    assert len(ax.collections) >= 2  # fill_between PolyCollection + scatter PathCollection
    plt.close(fig_mp)


def test_logistic_calibration_wilson_ci_matches_statsmodels():
    """Calibration curve uses statistically valid 95% Wilson score binomial CIs, not 0.9x/1.1x."""
    df_train, _ = _make_logistic_dataset()
    model = isa.RAPID.create(
        data=df_train,
        model="logistic",
        formula="AVAL ~ C(TRTA, Treatment(reference='Placebo')) + AGE",
    )
    model.fit()
    y_prob = np.asarray(model.fitted_model.predict(model.X), dtype=float)

    calib = calibration_curve_wilson_ci(model.y, y_prob, n_bins=8, strategy="quantile", confidence=0.95)
    assert calib["ci_method"] == "wilson"
    assert np.all(calib["ci_lower"] >= 0.0)
    assert np.all(calib["ci_upper"] <= 1.0)
    assert np.all(calib["ci_lower"] <= calib["fraction_positive"])
    assert np.all(calib["fraction_positive"] <= calib["ci_upper"])

    # Independent comparison against statsmodels proportion_confint(method='wilson')
    k_pos = np.round(calib["fraction_positive"] * calib["n_per_bin"]).astype(int)
    ref_lo, ref_hi = proportion_confint(k_pos, calib["n_per_bin"], alpha=0.05, method="wilson")
    np.testing.assert_allclose(calib["ci_lower"], ref_lo, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(calib["ci_upper"], ref_hi, rtol=1e-12, atol=1e-12)

    # Confirm bounds are NOT heuristic 0.9x / 1.1x
    assert not np.allclose(calib["ci_lower"], calib["fraction_positive"] * 0.9)
    assert not np.allclose(calib["ci_upper"], calib["fraction_positive"] * 1.1)

    # Both Plotly & Matplotlib calibration plots succeed with [0, 1] axis limits
    fig_pl = model.plots_map["calibration_curve"](backend="plotly")
    assert list(fig_pl.layout.xaxis.range) == [0, 1]
    assert list(fig_pl.layout.yaxis.range) == [0, 1]
    fig_mp = model.plots_map["calibration_curve"](backend="matplotlib")
    assert fig_mp.axes[0].get_xlim() == (0.0, 1.0)
    assert fig_mp.axes[0].get_ylim() == (0.0, 1.0)
    plt.close(fig_mp)


@pytest.mark.parametrize(
    ("link_name", "sm_link_cls", "expected_cls_name"),
    [
        ("logit", sm.families.links.Logit, "Logit"),
        ("probit", sm.families.links.Probit, "Probit"),
        ("cloglog", sm.families.links.CLogLog, "CLogLog"),
    ],
)
def test_logistic_link_metadata_matches_fitted_model(link_name, sm_link_cls, expected_cls_name):
    """Logistic metadata reports actual link used (logit, probit, cloglog), not always logit."""
    df_train, _ = _make_logistic_dataset()
    formula = "AVAL ~ C(TRTA, Treatment(reference='Placebo')) + AGE"

    model = isa.RAPID.create(data=df_train, model="logistic", formula=formula, link=link_name)
    model.fit()

    assert model.link == link_name
    assert model.model_info["parameters"]["link"] == link_name
    assert model.model_info["link_function"] == expected_cls_name

    sm_ref = smf.glm(
        formula=formula,
        data=df_train,
        family=sm.families.Binomial(link=sm_link_cls()),
    ).fit()
    np.testing.assert_allclose(
        model.fitted_model.params.values,
        sm_ref.params.values,
        rtol=1e-10,
        atol=1e-12,
    )
