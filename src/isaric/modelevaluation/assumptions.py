"""
Assumption checking for the RAPID methodology.

This module provides functions to verify model assumptions during
modelling (Step 3 of the RAPID methodology). Assumption checking
includes tests for linearity, independence of errors, normality,
multicollinearity, and influential observations.

Techniques:
- test_durbin_watson: Test autocorrelation in residuals.
- test_shapiro_wilk: Test normality of residuals.
- test_vif: Compute Variance Inflation Factor.
- test_cooks_distance: Detect influential observations.
- test_epv: Calculate Events Per Variable.
- test_proportional_hazards: Test PH assumption for Cox models.
- likelihood_ratio_test: Nested model LRT (chi-square).
- test_binned_residuals: Binned residuals for binary outcomes.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor


def test_durbin_watson(residuals: np.ndarray) -> float:
    """
    Test for autocorrelation in residuals (Durbin-Watson).

    Values close to 2 suggest independence. Values below 1.5 suggest
    positive autocorrelation; above 2.5 suggest negative autocorrelation.

    Args:
        residuals: Array of model residuals.

    Returns:
        Durbin-Watson statistic.
    """
    from statsmodels.stats.stattools import durbin_watson
    return float(durbin_watson(residuals))


def test_shapiro_wilk(residuals: np.ndarray) -> Dict[str, float]:
    """
    Test for normality of residuals (Shapiro-Wilk).

    Args:
        residuals: Array of model residuals.

    Returns:
        Dictionary with 'statistic' and 'p_value'.
    """
    n = len(residuals)

    if n > 5000:
        # Shapiro-Wilk is not valid for N > 5000
        sample = np.random.choice(residuals, 5000, replace=False)
    else:
        sample = residuals

    statistic, p_value = stats.shapiro(sample)

    return {
        'statistic': float(statistic),
        'p_value': float(p_value)
    }


def test_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor (VIF) for each predictor.

    VIF measures how much the variance of a coefficient is inflated
    due to collinearity with other predictors.

    Args:
        X: Predictor matrix (DataFrame).

    Returns:
        DataFrame with columns 'feature' and 'VIF'.
    """
    X_with_const = X.copy()

    # Add constant if not present
    if not any(col.lower() in ('intercept', 'const', 'constant') for col in X_with_const.columns):
        X_with_const = X_with_const.assign(constant=1.0)

    vif_data = []
    for i, col in enumerate(X_with_const.columns):
        vif_value = variance_inflation_factor(X_with_const.values, i)
        vif_data.append({
            'feature': col,
            'VIF': round(vif_value, 2)
        })

    return pd.DataFrame(vif_data)


def test_cooks_distance(
    fitted_model,
    X: pd.DataFrame,
    y: np.ndarray
) -> Dict[str, Any]:
    """
    Detect influential observations using Cook's Distance.

    Args:
        fitted_model: Fitted model with get_influence() method.
        X: Predictor matrix.
        y: Outcome vector.

    Returns:
        Dictionary with Cook's distance values and influential indices.
    """
    influence = fitted_model.get_influence()
    cooks_d, _ = influence.cooks_distance

    n = len(cooks_d)
    threshold = 4 / n

    influential_indices = [
        i for i, val in enumerate(cooks_d) if val > threshold
    ]

    return {
        'cooks_distance': cooks_d,
        'threshold': threshold,
        'influential_indices': influential_indices,
        'n_influential': len(influential_indices)
    }


def test_epv(
    y: np.ndarray,
    n_predictors: int
) -> Dict[str, Any]:
    """
    Calculate Events Per Variable (EPV).

    For binary outcomes: EPV = (number of events) / (number of predictors).
    Values below 10 may lead to unstable coefficient estimates.

    Args:
        y: Outcome vector (binary).
        n_predictors: Number of predictor variables.

    Returns:
        Dictionary with EPV value and interpretation.
    """
    unique_y = np.unique(y)

    if len(unique_y) == 2:
        n_events = min(np.sum(y == val) for val in unique_y)
        context = "Classification (Minority Class)"
    else:
        n_events = len(y)
        context = "Linear Regression (Total N)"

    epv_value = n_events / n_predictors if n_predictors > 0 else np.inf

    if epv_value < 10:
        status = "High Risk (Overfitting Likely)"
    elif epv_value < 20:
        status = "Caution (Low Power)"
    else:
        status = "Robust"

    return {
        'epv': round(float(epv_value), 2),
        'n_events': int(n_events),
        'n_predictors': int(n_predictors),
        'context': context,
        'status': status
    }


def test_proportional_hazards(
    fitted_model,
    model_data: pd.DataFrame,
    time_transform: str = 'rank',
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Test Proportional Hazards (PH) assumption for Cox models using
    Schoenfeld residuals (lifelines.statistics.proportional_hazard_test).

    A non-significant p-value does not prove that the proportional hazards
    assumption holds; always inspect Schoenfeld residual plots alongside
    this test.

    Args:
        fitted_model: Fitted lifelines CoxPHFitter.
        model_data: DataFrame used for fitting.
        time_transform: Time transformation passed to lifelines
            proportional_hazard_test (default 'rank').
        alpha: Significance threshold used for diagnostic flags (default 0.05).

    Returns:
        Dictionary with structured per-covariate and overall PH test results.
    """
    params = getattr(fitted_model, 'params_', None)
    if (
        fitted_model is None
        or model_data is None
        or params is None
        or len(params) == 0
    ):
        return {
            'applicable': False,
            'time_transform': time_transform,
            'alpha': float(alpha),
            'status': 'Not applicable (no fitted Cox covariates)',
        }

    try:
        from lifelines.statistics import proportional_hazard_test

        results = proportional_hazard_test(
            fitted_model,
            model_data,
            time_transform=time_transform,
        )

        summary_df = results.summary
        variables = [str(v) for v in summary_df.index.tolist()]
        test_statistics = [float(x) for x in summary_df['test_statistic'].values]
        p_values = [float(x) for x in summary_df['p'].values]

        per_covariate = []
        for var, stat, pval in zip(variables, test_statistics, p_values):
            if np.isnan(pval):
                cov_status = 'Indeterminate (NaN)'
            elif pval < alpha:
                cov_status = f'Potential violation (p < {alpha:g})'
            else:
                cov_status = f'No evidence of violation (p >= {alpha:g})'
            per_covariate.append({
                'variable': var,
                'test_statistic': stat,
                'p_value': pval,
                'status': cov_status,
            })

        finite_p = [p for p in p_values if np.isfinite(p)]
        if not finite_p:
            min_p = float('nan')
            overall_status = 'Indeterminate (no finite p-values)'
        else:
            min_p = float(min(finite_p))
            if min_p < alpha:
                overall_status = f'Potential PH violation detected (min p < {alpha:g})'
            else:
                overall_status = (
                    f'No statistically significant evidence of PH violation '
                    f'(min p >= {alpha:g})'
                )

        return {
            'applicable': True,
            'time_transform': time_transform,
            'alpha': float(alpha),
            'variables': variables,
            'test_statistic': test_statistics,
            'p_values': p_values,
            'min_p_value': min_p,
            'per_covariate': per_covariate,
            'status': overall_status,
            'note': (
                'Schoenfeld residual test (lifelines proportional_hazard_test). '
                'A non-significant p-value does not prove the proportional hazards '
                'assumption holds; inspect Schoenfeld residual plots alongside this test.'
            ),
        }

    except Exception as e:
        return {
            'applicable': True,
            'time_transform': time_transform,
            'alpha': float(alpha),
            'error': str(e),
            'status': f'Failed: {e}',
        }


def likelihood_ratio_test(
    null_ll: float,
    alt_ll: float,
    null_dof: int,
    alt_dof: int
) -> Dict[str, float]:
    """
    Likelihood Ratio Test (LRT) for comparing nested models.

    Args:
        null_ll: Log-likelihood of the simpler (null) model.
        alt_ll: Log-likelihood of the complex (alternative) model.
        null_dof: Degrees of freedom of the null model.
        alt_dof: Degrees of freedom of the alternative model.

    Returns:
        Dictionary with LR statistic, delta DOF, and p-value.
    """
    lr_stat = 2 * (alt_ll - null_ll)
    dof_diff = abs(alt_dof - null_dof)

    if lr_stat < 0:
        lr_stat = 0.0

    p_value = stats.chi2.sf(lr_stat, dof_diff)

    return {
        'log_likelihood_diff': float(lr_stat),
        'dof_diff': int(dof_diff),
        'p_value': float(p_value)
    }

def test_binned_residuals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> Dict[str, Any]:
    """
    Compute binned residuals for binary outcomes.

    Divides predicted probabilities into bins and computes the mean
    residual per bin. Residuals should fall within ±2 standard errors
    if the model is well-calibrated.

    Args:
        y_true: True binary labels (0/1).
        y_prob: Predicted probabilities.
        n_bins: Number of bins (default 10).

    Returns:
        Dictionary with:
        - 'bin_centers': mean predicted probability per bin.
        - 'mean_residuals': mean residual per bin.
        - 'se': standard error per bin (NaN when bin has fewer than 2 observations).
        - 'n_per_bin': number of observations per bin.
        - 'lower_bound': -2*se (reference band centered at 0).
        - 'upper_bound': +2*se (reference band centered at 0).
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    # Bin edges in probability space
    edges = np.linspace(0, 1, n_bins + 1)
    # Evita extremos idênticos
    bin_idx = np.digitize(y_prob, edges[1:-1])

    # Residuals para classificação binária: y_true - y_prob
    residuals = y_true - y_prob

    bin_centers = []
    mean_residuals = []
    ses = []
    ns = []

    for i in range(n_bins):
        mask = bin_idx == i
        n = int(mask.sum())
        if n == 0:
            bin_centers.append(np.nan)
            mean_residuals.append(np.nan)
            ses.append(np.nan)
            ns.append(0)
            continue

        bin_centers.append(float(y_prob[mask].mean()))
        mean_residuals.append(float(residuals[mask].mean()))
        # Standard error requires at least 2 observations; do not fabricate SE for n=1
        if n >= 2:
            se = float(residuals[mask].std(ddof=1) / np.sqrt(n))
        else:
            se = np.nan
        ses.append(se)
        ns.append(n)

    bin_centers = np.array(bin_centers, dtype=float)
    mean_residuals = np.array(mean_residuals, dtype=float)
    ses = np.array(ses, dtype=float)

    return {
        'bin_centers': bin_centers,
        'mean_residuals': mean_residuals,
        'se': ses,
        'n_per_bin': np.array(ns, dtype=int),
        'lower_bound': -2.0 * ses,
        'upper_bound': 2.0 * ses,
    }
