"""
Bootstrapping for the RAPID methodology.

This module provides functions for bootstrap confidence intervals and
statistical inference. Bootstrap is called during fit() when bootstrap=True,
not during validation().

Bootstrap is applicable to:
- Regression (logistic, GLM): CIs for coefficients + bootstrapped p-values.
- Survival (CoxPH): CIs for hazard ratios.
- Clustering (LCA): CIs for metrics by k (parametric bootstrap).
- Clustering (KMeans): CIs for centroid stability + silhouette.
- Tree-based / Predictive: CIs for feature importance / coefficients.

Types of bootstrap CIs:
- percentile: Simple quantile-based CI [α/2, 1-α/2] percentiles.
- bias_corrected (BC): Corrects for median bias in the bootstrap
  distribution using the z0 correction factor.
- bca: Bias-corrected and accelerated. Standard for regression
  coefficients; accounts for both bias and skewness via jackknife
  acceleration. Computationally more expensive than BC.
- parametric: Samples from the fitted model's distribution (LCA only).
  Uses bootstrap_stepmix from gridsearch module.

Functions:
- non_parametric_bootstrap: Draw samples with replacement.
- confidence_interval: Compute CI from bootstrap distribution.
- bootstrap_metrics: Bootstrap performance metrics.
- bootstrap_c_index: Bootstrap C-index for survival models.
- bootstrap_coefficients: Bootstrap CIs + p-values for coefficients.
- bootstrap_hazard_ratios: Bootstrap CIs for Cox hazard ratios.
"""

import pandas as pd
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple


def non_parametric_bootstrap(
    data: pd.DataFrame,
    n_iterations: int = 1000,
    random_state: int = 42
) -> List[pd.DataFrame]:
    """
    Draw bootstrap samples with replacement from the original data.

    Args:
        data: Input DataFrame.
        n_iterations: Number of bootstrap samples (default 1000).
        random_state: Seed for reproducibility.

    Returns:
        List of bootstrap samples (each is a DataFrame).

    Raises:
        ValueError: If n_iterations is invalid.
    """
    if n_iterations < 1:
        raise ValueError(
            f"n_iterations must be at least 1. Received: {n_iterations}"
        )

    rng = np.random.default_rng(random_state)
    n_samples = len(data)

    bootstrap_samples = []
    for _ in range(n_iterations):
        indices = rng.integers(0, n_samples, n_samples)
        bootstrap_samples.append(data.iloc[indices].reset_index(drop=True))

    return bootstrap_samples


def confidence_interval(
    values: np.ndarray,
    alpha: float = 0.05,
    bootstrap_type: str = "percentile",
    observed: Optional[float] = None,
    jackknife_values: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Compute confidence interval from a bootstrap distribution.

    Supports three non-parametric CI types following Efron (1987) and
    Efron & Tibshirani (1993, Ch. 14):
    - ``"percentile"``: Interpolated (Hyndman & Fan Type 7) quantile interval
      ``[alpha/2, 1 - alpha/2]``.
    - ``"bias_corrected"`` (BC): Adjusts quantile probabilities via the median
      bias-correction factor ``z0 = Phi^{-1}(mean(boot < observed))``:
      ``alpha_1 = Phi(2*z0 + z_{alpha/2})``, ``alpha_2 = Phi(2*z0 + z_{1-alpha/2})``.
    - ``"bca"``: Bias-corrected and accelerated interval incorporating the
      leave-one-out jackknife acceleration factor ``a``:
      ``alpha_k = Phi(z0 + (z0 + z_k) / (1 - a * (z0 + z_k)))``.

    Safeguards:
    - Uses interpolated Type 7 quantiles (``np.quantile(..., method="linear")``)
      across all methods rather than asymmetric discrete ``floor``/``ceil`` ranks.
    - Excludes non-finite (``NaN`` / ``±Inf``) bootstrap and jackknife values
      with an explicit ``UserWarning``.
    - Returns ``(c, c)`` with a warning for legitimately constant distributions
      when ``observed`` matches the constant value (or for percentile intervals).
    - Never silently substitutes another method (e.g., percentile for BC, or BC
      for BCa) and never clips extreme bias proportions to fabricate zero-width
      intervals: returns ``(np.nan, np.nan)`` with an explicit ``UserWarning``
      whenever the requested BC/BCa interval is mathematically undefined.

    Args:
        values: Array of bootstrap estimates (1D, length B).
        alpha: Significance level in ``(0, 1)`` (default 0.05 -> 95% CI).
        bootstrap_type: CI computation method: ``"percentile"``,
            ``"bias_corrected"``, or ``"bca"``. Default ``"percentile"``.
        observed: Finite observed estimate from the original data. Required
            for ``"bias_corrected"`` and ``"bca"``.
        jackknife_values: Leave-one-out estimates for BCa acceleration factor
            (1D, length n >= 2 with non-zero variance). Required for ``"bca"``.

    Returns:
        Tuple of ``(lower_bound, upper_bound)``, or ``(np.nan, np.nan)`` when
        the requested interval is mathematically undefined.

    Raises:
        ValueError: If ``alpha`` is invalid or ``bootstrap_type`` is unknown.
    """
    import warnings
    from scipy.stats import norm

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.floating, np.integer))
        or not np.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(
            f"alpha must be a finite float between 0.0 and 1.0. Received: {alpha!r}"
        )
    alpha = float(alpha)

    valid_types = {"percentile", "bias_corrected", "bca"}
    if bootstrap_type not in valid_types:
        raise ValueError(
            f"bootstrap_type must be one of {sorted(valid_types)}. "
            f"Received: {bootstrap_type!r}"
        )

    raw_values = np.asarray(values, dtype=float).ravel()
    finite_mask = np.isfinite(raw_values)
    n_non_finite = int(np.sum(~finite_mask))
    if n_non_finite > 0:
        warnings.warn(
            f"Excluded {n_non_finite} non-finite (NaN/Inf) bootstrap replicate(s) "
            f"before computing '{bootstrap_type}' confidence interval.",
            UserWarning,
            stacklevel=2,
        )
    clean_values = raw_values[finite_mask]
    B = int(len(clean_values))

    if B < 2:
        warnings.warn(
            f"Bootstrap distribution has fewer than 2 finite replicates (B={B}); "
            f"'{bootstrap_type}' confidence interval is undefined. Returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    if B * (alpha / 2.0) < 1.0:
        warnings.warn(
            f"Small bootstrap replicate count (B={B}) for alpha={alpha:g} "
            f"(B * alpha / 2 = {B * alpha / 2.0:.3g} < 1); tail quantiles may be unstable.",
            UserWarning,
            stacklevel=2,
        )

    is_constant = bool(np.ptp(clean_values) == 0.0)

    # ── Percentile ────────────────────────────────────────────────────────
    if bootstrap_type == "percentile":
        if is_constant:
            c = float(clean_values[0])
            warnings.warn(
                f"Bootstrap distribution has zero variance (all B={B} finite "
                f"replicates equal {c:g}); returning degenerate interval ({c:g}, {c:g}).",
                UserWarning,
                stacklevel=2,
            )
            return (c, c)
        return (
            float(np.quantile(clean_values, alpha / 2.0, method="linear")),
            float(np.quantile(clean_values, 1.0 - alpha / 2.0, method="linear")),
        )

    # ── Bias-corrected (BC) and BCa — require finite observed ─────────────
    if observed is None or isinstance(observed, bool):
        warnings.warn(
            f"bootstrap_type='{bootstrap_type}' requires a finite 'observed' "
            f"estimate; returning (NaN, NaN) rather than silently substituting "
            f"another method.",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    try:
        obs_val = float(observed)
    except (TypeError, ValueError):
        warnings.warn(
            f"bootstrap_type='{bootstrap_type}' received non-numeric observed="
            f"{observed!r}; returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    if not np.isfinite(obs_val):
        warnings.warn(
            f"bootstrap_type='{bootstrap_type}' received non-finite observed="
            f"{obs_val}; returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    # Zero-variance (legitimately constant) bootstrap distribution
    if is_constant:
        c = float(clean_values[0])
        if np.isclose(obs_val, c, rtol=0.0, atol=1e-12):
            warnings.warn(
                f"Bootstrap distribution has zero variance (all B={B} finite "
                f"replicates equal observed={c:g}); returning degenerate interval "
                f"({c:g}, {c:g}).",
                UserWarning,
                stacklevel=2,
            )
            return (c, c)
        warnings.warn(
            f"Bootstrap distribution is constant ({c:g}) while observed="
            f"{obs_val:g} differs; '{bootstrap_type}' interval is mathematically "
            f"undefined. Returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    # Bias-correction factor z0 = Phi^{-1}(P(boot < observed))
    prop_below = float(np.mean(clean_values < obs_val))
    if prop_below <= 0.0 or prop_below >= 1.0:
        warnings.warn(
            f"Extreme bias proportion (prop_below={prop_below:.4g} for "
            f"observed={obs_val:g} across B={B} finite replicates): z0 is "
            f"non-finite so '{bootstrap_type}' interval is mathematically "
            f"undefined. Returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    z0 = float(norm.ppf(prop_below))
    z_alpha_lo = float(norm.ppf(alpha / 2.0))
    z_alpha_hi = float(norm.ppf(1.0 - alpha / 2.0))

    # ── Bias-corrected (BC) ───────────────────────────────────────────────
    if bootstrap_type == "bias_corrected":
        phi_lo = float(norm.cdf(2.0 * z0 + z_alpha_lo))
        phi_hi = float(norm.cdf(2.0 * z0 + z_alpha_hi))
        if not (
            np.isfinite(phi_lo)
            and np.isfinite(phi_hi)
            and 0.0 < phi_lo < phi_hi < 1.0
        ):
            warnings.warn(
                f"Bias-corrected adjusted percentile probabilities are invalid or "
                f"underflowed/overflowed (phi_lo={phi_lo}, phi_hi={phi_hi}); "
                f"returning (NaN, NaN).",
                UserWarning,
                stacklevel=2,
            )
            return (np.nan, np.nan)
        return (
            float(np.quantile(clean_values, phi_lo, method="linear")),
            float(np.quantile(clean_values, phi_hi, method="linear")),
        )

    # ── BCa ───────────────────────────────────────────────────────────────
    if jackknife_values is None:
        warnings.warn(
            "bootstrap_type='bca' requires jackknife_values to compute "
            "acceleration; returning (NaN, NaN) rather than silently substituting "
            "another method.",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    jk_raw = np.asarray(jackknife_values, dtype=float).ravel()
    jk_finite_mask = np.isfinite(jk_raw)
    n_jk_non_finite = int(np.sum(~jk_finite_mask))
    if n_jk_non_finite > 0:
        warnings.warn(
            f"Excluded {n_jk_non_finite} non-finite (NaN/Inf) jackknife value(s) "
            f"before computing BCa acceleration.",
            UserWarning,
            stacklevel=2,
        )
    jk = jk_raw[jk_finite_mask]

    if len(jk) < 2:
        warnings.warn(
            f"bootstrap_type='bca' requires at least 2 finite jackknife values "
            f"(received {len(jk)}); acceleration is undefined. Returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    jk_mean = float(np.mean(jk))
    diff = jk_mean - jk
    sum_sq = float(np.sum(diff ** 2))
    if not np.isfinite(sum_sq) or sum_sq <= 0.0:
        warnings.warn(
            "Jackknife estimates have zero variance; BCa acceleration 'a' is "
            "mathematically undefined (0/0). Returning (NaN, NaN) rather than "
            "silently substituting another method.",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    num = float(np.sum(diff ** 3))
    den = 6.0 * (sum_sq ** 1.5)
    a = num / den
    if not np.isfinite(a):
        warnings.warn(
            "Computed BCa acceleration 'a' is non-finite; returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    denom_lo = 1.0 - a * (z0 + z_alpha_lo)
    denom_hi = 1.0 - a * (z0 + z_alpha_hi)
    if denom_lo <= 1e-12 or denom_hi <= 1e-12:
        warnings.warn(
            f"BCa denominator 1 - a*(z0 + z_alpha) is non-positive or singular "
            f"(denom_lo={denom_lo:.4g}, denom_hi={denom_hi:.4g}, a={a:.4g}, z0={z0:.4g}); "
            f"BCa transformation is mathematically undefined. Returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    phi_lo = float(norm.cdf(z0 + (z0 + z_alpha_lo) / denom_lo))
    phi_hi = float(norm.cdf(z0 + (z0 + z_alpha_hi) / denom_hi))
    if not (
        np.isfinite(phi_lo)
        and np.isfinite(phi_hi)
        and 0.0 < phi_lo < phi_hi < 1.0
    ):
        warnings.warn(
            f"BCa adjusted percentile probabilities are invalid or "
            f"underflowed/overflowed (phi_lo={phi_lo}, phi_hi={phi_hi}); "
            f"returning (NaN, NaN).",
            UserWarning,
            stacklevel=2,
        )
        return (np.nan, np.nan)

    return (
        float(np.quantile(clean_values, phi_lo, method="linear")),
        float(np.quantile(clean_values, phi_hi, method="linear")),
    )

def bootstrap_metrics(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_iterations: int = 1000,
    metric_func: Optional[Callable] = None,
    random_state: int = 42,
    prediction_method: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Bootstrap performance metrics for a fitted model.

    Trains the model on bootstrap samples and evaluates on out-of-bag
    observations, or evaluates the fitted model on bootstrap samples.

    Supports:
    - sklearn models (predict, predict_proba)
    - statsmodels models (predict)
    - lifelines CoxPHFitter (predict_partial_hazard)

    Args:
        model: Fitted model.
        X: Predictor matrix.
        y: Outcome vector.
        n_iterations: Number of bootstrap samples (default 1000).
        metric_func: Function to compute metric (default: accuracy).
        random_state: Seed for reproducibility.
        prediction_method: Override detection.
            Options: "predict", "predict_proba", "predict_partial_hazard".
            If None, auto-detects based on model type.

    Returns:
        Dictionary with 'values' (bootstrap metric values),
        'mean', 'ci_lower', and 'ci_upper'.

    Raises:
        ValueError: If n_iterations is invalid.
    """
    if n_iterations < 1:
        raise ValueError(
            f"n_iterations must be at least 1. Received: {n_iterations}"
        )

    if metric_func is None:
        from sklearn.metrics import accuracy_score
        metric_func = accuracy_score

    # Detecta o método de predição
    if prediction_method is None:
        if hasattr(model, 'predict_partial_hazard'):
            # lifelines CoxPHFitter
            prediction_method = 'predict_partial_hazard'
        elif hasattr(model, 'predict_proba'):
            # sklearn classificadores
            prediction_method = 'predict_proba'
        elif hasattr(model, 'predict'):
            # sklearn regressores, statsmodels
            prediction_method = 'predict'
        else:
            raise ValueError(
                f"Model of type {type(model).__name__} has no known "
                f"prediction method. Provide 'prediction_method'."
            )

    rng = np.random.default_rng(random_state)
    n_samples = len(X)
    bootstrap_values = []

    for _ in range(n_iterations):
        indices = rng.integers(0, n_samples, n_samples)
        X_boot = X.iloc[indices].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[indices]
        y_boot = y.iloc[indices].reset_index(drop=True) if isinstance(y, pd.Series) else y[indices]

        # Aplica o método de predição detectado
        if prediction_method == 'predict_partial_hazard':
            # lifelines CoxPHFitter
            y_pred = model.predict_partial_hazard(X_boot).values
        elif prediction_method == 'predict_proba':
            # sklearn classificadores
            y_pred = model.predict_proba(X_boot)[:, 1]
        else:
            # sklearn regressores, statsmodels
            y_pred = model.predict(X_boot)

        # Detecta se o metric_func aceita probabilidades
        metric_name = getattr(metric_func, '__name__', '')

        if metric_name == 'roc_auc_score':
            # Passa probabilidades diretamente
            value = metric_func(y_boot, y_pred)
        else:
            # Converte para classes binárias (threshold 0.5)
            if len(np.unique(y_boot)) == 2:
                y_pred = (y_pred >= 0.5).astype(int)
            value = metric_func(y_boot, y_pred)

        bootstrap_values.append(value)

    values = np.array(bootstrap_values, dtype=float)
    finite_vals = values[np.isfinite(values)]
    ci_lower, ci_upper = confidence_interval(values)

    return {
        'values': values,
        'mean': float(np.mean(finite_vals)) if len(finite_vals) > 0 else np.nan,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    }

def bootstrap_c_index(
    fitted_model,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    n_iterations: int = 1000,
    random_state: int = 42
) -> Dict[str, np.ndarray]:
    """
    Bootstrap C-index for survival models.

    Each bootstrap sample re-samples the rows of model_data, computes
    the partial hazard on the bootstrapped data, and calculates the
    concordance index against the bootstrapped durations and events.

    Args:
        fitted_model: Fitted lifelines CoxPHFitter.
        model_data: DataFrame used for fitting.
        duration_var: Time-to-event column.
        event_var: Event indicator column.
        n_iterations: Number of bootstrap samples (default 1000).
        random_state: Seed for reproducibility.

    Returns:
        Dictionary with 'values', 'mean', 'ci_lower', 'ci_upper'.
    """
    from lifelines.utils import concordance_index

    if n_iterations < 1:
        raise ValueError(
            f"n_iterations must be at least 1. Received: {n_iterations}"
        )

    rng = np.random.default_rng(random_state)
    n_samples = len(model_data)
    bootstrap_values = []

    for _ in range(n_iterations):
        indices = rng.integers(0, n_samples, n_samples)
        data_boot = model_data.iloc[indices].reset_index(drop=True)

        T_boot = data_boot[duration_var].values
        E_boot = data_boot[event_var].values

        # Partial hazard: risco previsto
        risk_boot = fitted_model.predict_partial_hazard(data_boot).values

        # Concordance index: risco alto → sobrevida curta
        c_idx = concordance_index(T_boot, -risk_boot, E_boot)
        bootstrap_values.append(c_idx)

    values = np.array(bootstrap_values, dtype=float)
    finite_vals = values[np.isfinite(values)]
    ci_lower, ci_upper = confidence_interval(values)

    return {
        'values': values,
        'mean': float(np.mean(finite_vals)) if len(finite_vals) > 0 else np.nan,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    }


def bootstrap_coefficients(
    X: pd.DataFrame,
    y: pd.Series,
    fit_func: Callable,
    n_iterations: int = 1000,
    bootstrap_type: str = "bias_corrected",
    alpha: float = 0.05,
    random_state: int = 42,
    variable_names: Optional[List[str]] = None,
    collect_metrics: bool = False,
):
    """
    Bootstrap confidence intervals and p-values for model coefficients.

    Repeatedly resamples (X, y) with replacement, fits the model via
    fit_func, and collects coefficient estimates. Computes CIs of the
    requested type and bootstrapped p-values.

    fit_func can return:
    - np.ndarray of shape (p,): coefficients only (default behaviour).
    - Tuple (np.ndarray, dict): coefficients + metrics dict. When a
      tuple is returned and collect_metrics=True, metrics are collected
      across all iterations and returned as a separate DataFrame.

    Args:
        X: Predictor matrix (n_samples, n_features).
        y: Outcome vector (n_samples,).
        fit_func: Callable(X_boot, y_boot) → np.ndarray or
            Tuple[np.ndarray, dict].
        n_iterations: Number of bootstrap samples (default 1000).
        bootstrap_type: CI type: "percentile", "bias_corrected", "bca".
            Default "bias_corrected".
        alpha: Significance level (default 0.05 → 95% CI).
        random_state: Seed for reproducibility.
        variable_names: Variable names. If None, uses X.columns.
        collect_metrics: If True and fit_func returns a tuple, collects
            metrics across iterations and returns (coef_df, metrics_df).
            Default False — returns coef_df only.

    Returns:
        When collect_metrics=False (default):
            DataFrame with columns: variable, observed, bootstrap_mean,
            bootstrap_se, ci_lower, ci_upper, bootstrap_p_value,
            bootstrap_type, n_iterations.
        When collect_metrics=True and fit_func returns tuple:
            Tuple (coef_df, metrics_df) where metrics_df has one row
            per iteration with all metric keys from the fit_func dict.
    """
    if variable_names is None:
        if hasattr(X, 'columns'):
            variable_names = list(X.columns)
        else:
            n_vars = X.shape[1] if hasattr(X, 'shape') else 1
            variable_names = [f"var_{i}" for i in range(n_vars)]

    # Observed estimates
    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    y_arr = y.values if isinstance(y, pd.Series) else np.asarray(y)

    observed_result = fit_func(X, y)
    if isinstance(observed_result, tuple):
        observed = np.asarray(observed_result[0], dtype=float)
    else:
        observed = np.asarray(observed_result, dtype=float)
    p = len(observed)

    rng = np.random.default_rng(random_state)
    n_samples = X_arr.shape[0]
    boot_estimates  = np.full((n_iterations, p), np.nan)
    boot_metrics_list = []   # populated when fit_func returns tuple

    for i in range(n_iterations):
        idx    = rng.integers(0, n_samples, n_samples)
        X_boot = X.iloc[idx].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X_arr[idx]
        y_boot = y.iloc[idx].reset_index(drop=True) if isinstance(y, pd.Series) else y_arr[idx]
        try:
            result = fit_func(X_boot, y_boot)
            if isinstance(result, tuple):
                est, iter_metrics = result[0], result[1]
                if collect_metrics and isinstance(iter_metrics, dict):
                    boot_metrics_list.append(iter_metrics)
            else:
                est = result
            boot_estimates[i] = np.asarray(est, dtype=float)
        except Exception:
            pass

    # Jackknife for BCa
    jackknife = None
    if bootstrap_type == "bca":
        jackknife = np.full((n_samples, p), np.nan)
        for i in range(n_samples):
            idx  = np.delete(np.arange(n_samples), i)
            X_jk = X.iloc[idx].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X_arr[idx]
            y_jk = y.iloc[idx].reset_index(drop=True) if isinstance(y, pd.Series) else y_arr[idx]
            try:
                jk_result = fit_func(X_jk, y_jk)
                est_jk = jk_result[0] if isinstance(jk_result, tuple) else jk_result
                jackknife[i] = np.asarray(est_jk, dtype=float)
            except Exception:
                pass

    # Build coefficient DataFrame
    rows = []
    for j, var in enumerate(variable_names):
        boot_j_raw = boot_estimates[:, j]
        boot_j = boot_j_raw[np.isfinite(boot_j_raw)]
        obs_j  = float(observed[j])
        jk_j   = jackknife[:, j] if jackknife is not None else None

        ci_lo, ci_hi = confidence_interval(
            values=boot_j,
            alpha=alpha,
            bootstrap_type=bootstrap_type,
            observed=obs_j,
            jackknife_values=jk_j,
        )

        if len(boot_j) > 0 and np.isfinite(obs_j):
            p_val = float(np.mean(boot_j <= 0) if obs_j >= 0 else np.mean(boot_j >= 0)) * 2
            p_val = min(p_val, 1.0)
        else:
            p_val = np.nan

        rows.append({
            'variable':          var,
            'observed':          obs_j,
            'bootstrap_mean':    float(np.mean(boot_j)) if len(boot_j) > 0 else np.nan,
            'bootstrap_se':      float(np.std(boot_j, ddof=1)) if len(boot_j) > 1 else np.nan,
            'ci_lower':          ci_lo,
            'ci_upper':          ci_hi,
            'bootstrap_p_value': p_val,
            'bootstrap_type':    bootstrap_type,
            'n_iterations':      n_iterations,
        })

    coef_df = pd.DataFrame(rows)

    # Return with metrics if requested and available
    if collect_metrics and boot_metrics_list:
        metrics_df = pd.DataFrame(boot_metrics_list)
        return coef_df, metrics_df

    return coef_df


def bootstrap_hazard_ratios(
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    covariates: List[str],
    n_iterations: int = 1000,
    bootstrap_type: str = "bias_corrected",
    alpha: float = 0.05,
    random_state: int = 42,
    penalizer: float = 0.0,
    formula: Optional[str] = None,
) -> pd.DataFrame:
    """
    Bootstrap confidence intervals for Cox proportional hazard ratios.

    Repeatedly resamples the survival dataset with replacement, refits
    a CoxPHFitter, and collects log-HR estimates. CIs are computed on
    log-HR scale and exponentiated for the HR CI bounds.

    When formula is provided (e.g. from censoring_var conversion),
    all fitting steps use formula-based spec to handle categorical
    and string covariates correctly. Parameter names are derived
    from the fitted model (Patsy expansion) rather than from the
    covariates list.

    Args:
        data: DataFrame with duration, event, and covariate columns.
        duration_var: Time-to-event column name.
        event_var: Event indicator column (1=event, 0=censored).
        covariates: List of covariate column names.
        n_iterations: Number of bootstrap samples (default 1000).
        bootstrap_type: CI type: "percentile", "bias_corrected", "bca".
            Default "bias_corrected".
        alpha: Significance level (default 0.05 → 95% CI).
        random_state: Seed for reproducibility.
        penalizer: Ridge penalizer for CoxPHFitter (default 0.0).
        formula: Formula for the Cox model (default None).
            When provided, uses formula-based fitting in all steps.

    Returns:
        DataFrame with columns: variable, observed_hr, observed_log_hr,
        bootstrap_mean_log_hr, bootstrap_se_log_hr,
        hr_ci_lower, hr_ci_upper, bootstrap_p_value,
        bootstrap_type, n_iterations.
    """
    from lifelines import CoxPHFitter

    cols_needed = [duration_var, event_var] + covariates
    data_fit    = data[cols_needed].dropna().copy()
    n_samples   = len(data_fit)

    rng = np.random.default_rng(random_state)

    # ── Observed log-HRs ─────────────────────────────────────────────────────
    # When formula is provided, use formula-based fit to handle
    # categorical/string covariates. Parameter names come from Patsy
    # expansion and may differ from the original covariates list.
    cph_obs = CoxPHFitter(penalizer=penalizer)

    if formula is not None:
        cph_obs.fit(
            data_fit,
            duration_col=duration_var,
            event_col=event_var,
            formula=formula,
        )
        _param_names    = list(cph_obs.params_.index)
        observed_log_hr = cph_obs.params_.values.astype(float)
        p               = len(_param_names)
    else:
        cph_obs.fit(
            data_fit,
            duration_col=duration_var,
            event_col=event_var,
        )
        _param_names    = list(covariates)
        observed_log_hr = cph_obs.params_.loc[covariates].values.astype(float)
        p               = len(covariates)

    boot_log_hrs = np.full((n_iterations, p), np.nan)

    # ── Bootstrap loop ────────────────────────────────────────────────────────
    for i in range(n_iterations):
        idx       = rng.integers(0, n_samples, n_samples)
        data_boot = data_fit.iloc[idx].reset_index(drop=True)
        try:
            cph_boot = CoxPHFitter(penalizer=penalizer)
            if formula is not None:
                cph_boot.fit(
                    data_boot,
                    duration_col=duration_var,
                    event_col=event_var,
                    formula=formula,
                )
                boot_log_hrs[i] = cph_boot.params_.values.astype(float)
            else:
                cph_boot.fit(
                    data_boot,
                    duration_col=duration_var,
                    event_col=event_var,
                )
                boot_log_hrs[i] = cph_boot.params_.loc[covariates].values.astype(float)
        except Exception:
            pass

    # ── Jackknife for BCa ─────────────────────────────────────────────────────
    jackknife = None
    if bootstrap_type == "bca":
        jackknife = np.full((n_samples, p), np.nan)
        for i in range(n_samples):
            idx     = np.delete(np.arange(n_samples), i)
            data_jk = data_fit.iloc[idx].reset_index(drop=True)
            try:
                cph_jk = CoxPHFitter(penalizer=penalizer)
                if formula is not None:
                    cph_jk.fit(
                        data_jk,
                        duration_col=duration_var,
                        event_col=event_var,
                        formula=formula,
                    )
                    jackknife[i] = cph_jk.params_.values.astype(float)
                else:
                    cph_jk.fit(
                        data_jk,
                        duration_col=duration_var,
                        event_col=event_var,
                    )
                    jackknife[i] = cph_jk.params_.loc[covariates].values.astype(float)
            except Exception:
                pass

    # ── Build result DataFrame ────────────────────────────────────────────────
    rows = []
    for j, var in enumerate(_param_names):
        boot_j_raw = boot_log_hrs[:, j]
        boot_j     = boot_j_raw[np.isfinite(boot_j_raw)]
        obs_log_j  = float(observed_log_hr[j])
        jk_j       = jackknife[:, j] if jackknife is not None else None

        ci_lo_log, ci_hi_log = confidence_interval(
            values=boot_j,
            alpha=alpha,
            bootstrap_type=bootstrap_type,
            observed=obs_log_j,
            jackknife_values=jk_j,
        )

        # Bootstrapped two-sided p-value on log-HR scale
        if len(boot_j) > 0 and np.isfinite(obs_log_j):
            if obs_log_j >= 0:
                p_val = float(np.mean(boot_j <= 0)) * 2
            else:
                p_val = float(np.mean(boot_j >= 0)) * 2
            p_val = min(p_val, 1.0)
        else:
            p_val = np.nan

        rows.append({
            'variable':             var,
            'observed_hr':          float(np.exp(obs_log_j)),
            'observed_log_hr':      obs_log_j,
            'bootstrap_mean_log_hr': float(np.mean(boot_j)) if len(boot_j) > 0 else np.nan,
            'bootstrap_se_log_hr':  float(np.std(boot_j, ddof=1)) if len(boot_j) > 1 else np.nan,
            'hr_ci_lower':          float(np.exp(ci_lo_log)) if np.isfinite(ci_lo_log) else np.nan,
            'hr_ci_upper':          float(np.exp(ci_hi_log)) if np.isfinite(ci_hi_log) else np.nan,
            'bootstrap_p_value':    p_val,
            'bootstrap_type':       bootstrap_type,
            'n_iterations':         n_iterations,
        })

    return pd.DataFrame(rows)