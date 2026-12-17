"""
Calibration curves and diagnostics for the RAPID methodology.

This module provides functions to assess the agreement between predicted
probabilities (or risks) and observed outcome frequencies (Step 4 of the
RAPID methodology). A well-calibrated model has predicted risks that
match reality.

Techniques:
- calibration_curve: Compute calibration curve for binary outcomes.
- binned_calibration: Compute binned calibration metrics.
- compute_brier_score: Compute Brier Score.
- predicted_vs_observed: Compare predicted vs observed for numeric outcomes.
- survival_calibration: Compute calibration for survival models.
- residuals_vs_fitted: Compute residuals vs fitted values.
- qq_plot: Compute Q-Q plot data for normality assessment.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from sklearn.metrics import brier_score_loss
from scipy import stats
from sklearn.calibration import calibration_curve as sklearn_calibration_curve

import warnings
try:
    from lifelines.exceptions import ApproximationWarning
    warnings.filterwarnings("ignore", category=ApproximationWarning)
except ImportError:
    pass

def calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile"
) -> Dict[str, np.ndarray]:
    """
    Compute calibration curve for binary outcomes.

    Groups observations into bins based on predicted probabilities and
    calculates the observed frequency of positive outcomes per bin.

    Args:
        y_true: True binary labels (0/1).
        y_prob: Predicted probabilities.
        n_bins: Number of bins (default 10).
        strategy: Binning strategy: "uniform" or "quantile".

    Returns:
        Dictionary with 'fraction_positive' and 'mean_predicted'.

    Raises:
        ValueError: If strategy is invalid.
    """
    if strategy not in ("uniform", "quantile"):
        raise ValueError(
            f"strategy must be 'uniform' or 'quantile'. Received: {strategy}"
        )

    fraction_positive, mean_predicted = sklearn_calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )

    return {
        'fraction_positive': fraction_positive,
        'mean_predicted': mean_predicted
    }


def calibration_curve_wilson_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
    confidence: float = 0.95,
) -> Dict[str, np.ndarray]:
    """
    Compute binary calibration curve with Wilson score binomial confidence intervals.

    Uses the same binning edges as scikit-learn's calibration_curve (uniform or
    quantile) and computes exact per-bin counts (n_b, k_b) to construct
    two-sided Wilson score intervals (Wilson 1927; Brown, Cai & DasGupta 2001)
    for each bin's observed event proportion. Wilson intervals are closed-form,
    guaranteed to lie within [0, 1], and behave reliably even at extreme
    proportions (0 or 1) or small bin counts.

    Args:
        y_true: True binary labels (0/1).
        y_prob: Predicted probabilities in [0, 1].
        n_bins: Number of bins (default 10).
        strategy: Binning strategy: "uniform" or "quantile".
        confidence: Confidence level in (0, 1) (default 0.95).

    Returns:
        Dictionary with 'mean_predicted', 'fraction_positive', 'ci_lower',
        'ci_upper', 'n_per_bin', and 'ci_method' ('wilson').
    """
    if strategy not in ("uniform", "quantile"):
        raise ValueError(
            f"strategy must be 'uniform' or 'quantile'. Received: {strategy}"
        )
    if not (0.0 < confidence < 1.0):
        raise ValueError(
            f"confidence must be strictly between 0 and 1. Received: {confidence}"
        )

    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    valid = np.isfinite(y_true_arr) & np.isfinite(y_prob_arr)
    y_true_arr = y_true_arr[valid]
    y_prob_arr = y_prob_arr[valid]

    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.percentile(y_prob_arr, quantiles * 100.0)
    else:
        bins = np.linspace(0.0, 1.0, n_bins + 1)

    binids = np.searchsorted(bins[1:-1], y_prob_arr)
    bin_sums = np.bincount(binids, weights=y_prob_arr, minlength=len(bins))
    bin_true = np.bincount(binids, weights=y_true_arr, minlength=len(bins))
    bin_total = np.bincount(binids, minlength=len(bins))

    nonzero = bin_total != 0
    n_per_bin = bin_total[nonzero].astype(int)
    mean_predicted = bin_sums[nonzero] / n_per_bin
    fraction_positive = bin_true[nonzero] / n_per_bin

    # Wilson score binomial confidence interval
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    z2 = z * z
    n_f = n_per_bin.astype(float)
    p_hat = fraction_positive
    denom = 1.0 + z2 / n_f
    center = (p_hat + z2 / (2.0 * n_f)) / denom
    half_width = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_f)) / n_f)
    ci_lower = np.clip(center - half_width, 0.0, 1.0)
    ci_upper = np.clip(center + half_width, 0.0, 1.0)

    return {
        'mean_predicted': mean_predicted,
        'fraction_positive': fraction_positive,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n_per_bin': n_per_bin,
        'ci_method': 'wilson',
    }


def binned_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile"
) -> pd.DataFrame:
    """
    Compute binned calibration metrics as a DataFrame.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        n_bins: Number of bins (default 10).
        strategy: Binning strategy.

    Returns:
        DataFrame with columns: Bin, Predicted_Mean, Observed_Mean,
        Count, Difference.

    Raises:
        ValueError: If strategy is invalid.
    """
    if strategy not in ("uniform", "quantile"):
        raise ValueError(
            f"strategy must be 'uniform' or 'quantile'. Received: {strategy}"
        )

    result = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )
    fraction_positive = result['fraction_positive']
    mean_predicted = result['mean_predicted']

    # Count observations per bin
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])
    counts = [np.sum(bin_indices == i) for i in range(n_bins)]

    rows = []
    for i in range(len(mean_predicted)):
        rows.append({
            'Bin': i + 1,
            'Predicted_Mean': round(mean_predicted[i], 4),
            'Observed_Mean': round(fraction_positive[i], 4),
            'Count': counts[i],
            'Difference': round(fraction_positive[i] - mean_predicted[i], 4)
        })

    return pd.DataFrame(rows)


def compute_brier_score(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> float:
    """
    Compute Brier Score for binary outcomes.

    Brier Score measures the mean squared difference between predicted
    probabilities and actual outcomes. Lower is better (0 = perfect).

    Args:
        y_true: True binary labels (0/1).
        y_prob: Predicted probabilities.

    Returns:
        Brier Score value.
    """
    return float(brier_score_loss(y_true, y_prob))


def predicted_vs_observed(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Compare predicted vs observed values for numeric outcomes.

    Used to assess agreement between continuous predicted values and
    true observed values.

    Args:
        y_true: True continuous values.
        y_pred: Predicted continuous values.

    Returns:
        Dictionary with 'predicted' and 'observed' arrays.
    """
    return {
        'predicted': np.asarray(y_pred),
        'observed': np.asarray(y_true)
    }


class SurvivalCalibrationError(ValueError):
    """
    Raised when horizon-specific grouped Kaplan-Meier survival calibration
    cannot be computed meaningfully (e.g., N < 2, zero total observed events,
    unsupported follow-up horizon, non-finite/out-of-range predictions, or no
    groups with supported Kaplan-Meier estimates).

    Subclasses ValueError so callers catching ValueError continue to work
    while pipeline callers can distinguish expected support limitations from
    programming errors.
    """


def _assign_calibration_groups(
    pred_surv: np.ndarray,
    n_groups: int,
    min_group_size: int,
) -> List[np.ndarray]:
    """
    Partition predicted survival probabilities into ordered non-overlapping
    risk/survival groups without splitting identical predictions across groups
    and respecting ``min_group_size`` for every formed group.
    """
    n_samples = len(pred_surv)
    unique_vals = np.unique(pred_surv)
    n_unique = len(unique_vals)
    max_groups = min(int(n_groups), n_samples // int(min_group_size), n_unique)

    if max_groups < 1:
        raise SurvivalCalibrationError(
            f"Insufficient sample size (N={n_samples}) to form even a single "
            f"calibration group of size >= {min_group_size}."
        )

    if max_groups == 1:
        return [np.arange(n_samples, dtype=int)]

    if n_unique <= max_groups:
        # Group directly by exact unique sorted predictions; merge smallest
        # adjacent groups if any discrete stratum has fewer than min_group_size.
        groups = [np.where(pred_surv == u)[0] for u in unique_vals]
        while len(groups) > 1 and min(len(g) for g in groups) < min_group_size:
            smallest_idx = int(np.argmin([len(g) for g in groups]))
            if smallest_idx == 0:
                merge_with = 1
            elif smallest_idx == len(groups) - 1:
                merge_with = smallest_idx - 1
            else:
                left_size = len(groups[smallest_idx - 1])
                right_size = len(groups[smallest_idx + 1])
                merge_with = smallest_idx - 1 if left_size <= right_size else smallest_idx + 1
            lo_idx, hi_idx = sorted((smallest_idx, merge_with))
            merged = np.concatenate([groups[lo_idx], groups[hi_idx]])
            groups = groups[:lo_idx] + [merged] + groups[hi_idx + 1:]
        return groups

    # Continuous / many-valued predictions: use quantile cuts, stepping down q
    # if ties cause any bin to fall below min_group_size.
    for q in range(max_groups, 1, -1):
        codes = pd.qcut(pred_surv, q=q, labels=False, duplicates="drop")
        unique_codes = sorted(np.unique(codes))
        groups = [np.where(codes == c)[0] for c in unique_codes]
        if len(groups) >= 2 and all(len(g) >= min_group_size for g in groups):
            return groups

    return [np.arange(n_samples, dtype=int)]


def _evaluate_km_ci(kmf, target_time: float) -> Tuple[float, float]:
    """
    Evaluate KaplanMeierFitter confidence interval bounds at ``target_time``
    via right-continuous step lookup (never calling ``predict()`` / ``squeeze()``).
    """
    ci_df = getattr(kmf, "confidence_interval_", None)
    if not isinstance(ci_df, pd.DataFrame) or ci_df.empty or ci_df.shape[1] < 2:
        return (np.nan, np.nan)
    c_times = ci_df.index.to_numpy(dtype=float)
    lo_vals = ci_df.iloc[:, 0].to_numpy(dtype=float)
    hi_vals = ci_df.iloc[:, 1].to_numpy(dtype=float)
    idx = int(np.searchsorted(c_times, float(target_time), side="right")) - 1
    if idx < 0:
        return (1.0, 1.0)
    idx = min(idx, len(c_times) - 1)
    lo, hi = float(lo_vals[idx]), float(hi_vals[idx])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return (np.nan, np.nan)
    return (lo, hi)


def survival_calibration(
    fitted_model,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    target_time: float,
    n_groups: int = 5,
    min_group_size: int = 5,
    scale: str = "survival",
    evaluation_type: str = "apparent",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Compute horizon-specific grouped Kaplan-Meier calibration for survival models.

    Computes each subject's predicted survival probability ``S(t* | X_i)`` at
    ``target_time``, partitions subjects into ordered predicted-survival (or
    risk) quantile groups, and computes the within-group Kaplan-Meier observed
    survival probability ``S_KM(t*)`` (accounting for right censoring) for each
    group. Compares each group's mean predicted survival against its observed
    Kaplan-Meier survival (or converts both axes consistently to event risk
    ``1 - S(t*)`` when ``scale="risk"``).

    Safeguards:
    - Never repeats a single unconditional cohort-wide KM scalar across subjects.
    - Explicitly rejects ``N=0``, ``N=1``, insufficient sample sizes, zero-event
      cohorts, non-positive/non-finite horizons, horizons beyond observed
      follow-up, and non-finite or out-of-range predicted probabilities via
      ``SurvivalCalibrationError``.
    - Marks groups whose follow-up ends before ``target_time`` with residual
      censoring (undefined KM at ``target_time``) as unsupported rather than
      flat-extrapolating past the last censored observation.
    - Leaves confidence intervals as ``NaN`` when Greenwood variance is
      degenerate (e.g., zero events by ``target_time`` or boundary survival
      ``0.0`` / ``1.0``) rather than fabricating intervals.
    - Never mutates or refits ``fitted_model`` or ``model_data``.

    Args:
        fitted_model: Fitted lifelines ``CoxPHFitter`` (or compatible estimator
            implementing ``predict_survival_function(df, times=[...])``).
        model_data: Evaluation DataFrame (training data for apparent calibration
            or an independent dataset for external calibration).
        duration_var: Time-to-event column name.
        event_var: Binary event indicator column name (1=event, 0=censored).
        target_time: Positive finite time horizon ``t*`` for calibration.
        n_groups: Requested number of quantile groups (default 5, must be >= 2).
        min_group_size: Minimum observations required per group (default 5,
            must be >= 2).
        scale: ``"survival"`` (default, compares ``S(t*)``) or ``"risk"``
            (compares ``1 - S(t*)`` on both axes consistently).
        evaluation_type: ``"apparent"`` (training data) or ``"external"``
            (independent validation data).
        alpha: Significance level for within-group KM confidence intervals
            (default 0.05 for 95% CI).

    Returns:
        Dictionary containing grouped calibration arrays (``predicted_survival``,
        ``observed_survival``, ``observed_ci_lower``, ``observed_ci_upper``,
        ``predicted_risk``, ``observed_risk``, ``predicted``, ``observed``,
        ``ci_lower``, ``ci_upper``, ``group_sizes``, ``group_events``,
        ``group_at_risk``), counts (``n_groups_requested``, ``n_groups_formed``,
        ``n_groups_estimated``, ``n_groups_dropped``, ``n_samples``,
        ``n_events_total``), metadata (``target_time``, ``scale``,
        ``evaluation_type``, ``alpha``), summary errors
        (``mean_abs_calibration_error``, ``max_abs_calibration_error``), and
        full ``group_table`` DataFrame.

    Raises:
        ValueError: If parameter arguments (``n_groups``, ``min_group_size``,
            ``scale``, ``evaluation_type``, ``alpha``) or input columns are invalid.
        SurvivalCalibrationError: If calibration is statistically unsupported at
            ``target_time`` or on the supplied dataset.
    """
    from lifelines import KaplanMeierFitter

    # ── Parameter validation ─────────────────────────────────────────────────
    if (
        isinstance(n_groups, bool)
        or not isinstance(n_groups, (int, np.integer))
        or int(n_groups) < 2
    ):
        raise ValueError(f"n_groups must be an integer >= 2. Received: {n_groups!r}")
    n_groups = int(n_groups)

    if (
        isinstance(min_group_size, bool)
        or not isinstance(min_group_size, (int, np.integer))
        or int(min_group_size) < 2
    ):
        raise ValueError(
            f"min_group_size must be an integer >= 2. Received: {min_group_size!r}"
        )
    min_group_size = int(min_group_size)

    if scale not in ("survival", "risk"):
        raise ValueError(f"scale must be 'survival' or 'risk'. Received: {scale!r}")

    if evaluation_type not in ("apparent", "external"):
        raise ValueError(
            f"evaluation_type must be 'apparent' or 'external'. "
            f"Received: {evaluation_type!r}"
        )

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.floating, np.integer))
        or not np.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(f"alpha must be a finite float in (0, 1). Received: {alpha!r}")
    alpha = float(alpha)

    if (
        target_time is None
        or isinstance(target_time, bool)
        or not isinstance(target_time, (int, float, np.floating, np.integer))
        or not np.isfinite(float(target_time))
        or float(target_time) <= 0.0
    ):
        raise SurvivalCalibrationError(
            f"target_time must be a finite positive number. Received: {target_time!r}"
        )
    target_time = float(target_time)

    # ── Data validation (never mutates model_data) ───────────────────────────
    if not isinstance(model_data, pd.DataFrame):
        raise TypeError("model_data must be a pandas DataFrame.")
    if model_data.empty:
        raise SurvivalCalibrationError(
            "Cannot compute survival calibration: dataset is empty (N=0)."
        )

    predictor_cols = _extract_cox_predictor_columns(
        fitted_model, model_data, duration_var, event_var
    )
    required_cols = list(dict.fromkeys([duration_var, event_var, *predictor_cols]))
    missing_cols = [c for c in required_cols if c not in model_data.columns]
    if missing_cols:
        raise ValueError(
            f"Calibration dataset is missing required column(s): {missing_cols}."
        )

    na_mask = model_data[required_cols].isna().any(axis=1)
    if na_mask.any():
        n_dropped = int(na_mask.sum())
        cols_with_na = [c for c in required_cols if model_data[c].isna().any()]
        warnings.warn(
            f"Excluding {n_dropped} observation(s) with missing values in "
            f"{cols_with_na} before computing survival calibration.",
            UserWarning,
            stacklevel=2,
        )
        clean_df = model_data.loc[~na_mask]
    else:
        clean_df = model_data

    n_samples = len(clean_df)
    if n_samples == 0:
        raise SurvivalCalibrationError(
            "Cannot compute survival calibration: no complete observations remain (N=0)."
        )
    if n_samples == 1:
        raise SurvivalCalibrationError(
            "Cannot compute grouped survival calibration with N=1 observation."
        )
    if n_samples < min_group_size:
        raise SurvivalCalibrationError(
            f"Cannot compute grouped survival calibration: N={n_samples} is "
            f"smaller than min_group_size={min_group_size}."
        )

    try:
        T = pd.to_numeric(clean_df[duration_var], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Duration column '{duration_var}' must be numeric."
        ) from exc
    if not np.all(np.isfinite(T)):
        raise ValueError(
            f"Duration column '{duration_var}' contains non-finite values (NaN or Inf)."
        )
    if np.any(T < 0.0):
        raise SurvivalCalibrationError(
            f"Duration column '{duration_var}' contains negative follow-up times."
        )

    event_series = clean_df[event_var]
    if pd.api.types.is_bool_dtype(event_series):
        E = event_series.to_numpy(dtype=int)
    else:
        try:
            E_float = pd.to_numeric(event_series, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Event column '{event_var}' must contain binary values (0=censored, 1=event)."
            ) from exc
        if not np.all(np.isfinite(E_float)):
            raise ValueError(f"Event column '{event_var}' contains non-finite values.")
        unique_e = set(np.unique(E_float).tolist())
        if not unique_e.issubset({0.0, 1.0}):
            bad_e = sorted(unique_e - {0.0, 1.0})
            raise ValueError(
                f"Event column '{event_var}' must contain binary values (0=censored, 1=event). "
                f"Found: {bad_e}."
            )
        E = E_float.astype(int)

    # ── Follow-up & event support guards ─────────────────────────────────────
    n_events_total = int(np.sum(E))
    if n_events_total == 0:
        raise SurvivalCalibrationError(
            "Cannot compute survival calibration: dataset contains zero observed events."
        )

    max_followup = float(np.max(T))
    if target_time > max_followup:
        raise SurvivalCalibrationError(
            f"target_time={target_time:g} exceeds maximum observed follow-up "
            f"({max_followup:g}). Choose a horizon within supported follow-up."
        )

    n_at_risk_total = int(np.sum(T >= target_time))
    if n_at_risk_total == 0:
        raise SurvivalCalibrationError(
            f"No individuals remain at risk at target_time={target_time:g}."
        )

    # ── Individual predicted survival S(t* | X_i) without squeezing ──────────
    try:
        S_mat = _predict_survival_matrix(
            fitted_model, clean_df, np.array([target_time], dtype=float)
        )
    except ValueError as exc:
        raise SurvivalCalibrationError(str(exc)) from exc
    pred_surv = np.asarray(S_mat[0, :], dtype=float).ravel()

    if len(pred_surv) != n_samples:
        raise SurvivalCalibrationError(
            f"Predicted survival length ({len(pred_surv)}) does not match "
            f"dataset size ({n_samples})."
        )
    if not np.all(np.isfinite(pred_surv)):
        raise SurvivalCalibrationError(
            "Predicted survival probabilities contain non-finite values (NaN or Inf)."
        )
    if np.any(pred_surv < -1e-9) or np.any(pred_surv > 1.0 + 1e-9):
        raise SurvivalCalibrationError(
            f"Predicted survival probabilities must lie in [0, 1]. "
            f"Observed range: [{float(np.min(pred_surv)):.4g}, {float(np.max(pred_surv)):.4g}]."
        )
    pred_surv = np.clip(pred_surv, 0.0, 1.0)

    # ── Partition into ordered risk/survival groups ──────────────────────────
    n_unique_pred = int(len(np.unique(pred_surv)))
    groups = _assign_calibration_groups(pred_surv, n_groups, min_group_size)
    n_groups_formed = len(groups)

    if n_groups_formed < n_groups:
        reason_parts = []
        if n_unique_pred < n_groups:
            reason_parts.append(f"only {n_unique_pred} unique predicted probability value(s)")
        if n_samples // min_group_size < n_groups:
            reason_parts.append(f"N={n_samples} with min_group_size={min_group_size}")
        if not reason_parts:
            reason_parts.append("tied predictions requiring bin merging")
        warnings.warn(
            f"Reduced survival calibration groups from {n_groups} to "
            f"{n_groups_formed} due to {'; '.join(reason_parts)}.",
            UserWarning,
            stacklevel=2,
        )
    if n_groups_formed == 1:
        warnings.warn(
            "Only 1 calibration group could be formed (calibration-in-the-large only; "
            "discrimination across risk strata cannot be assessed).",
            UserWarning,
            stacklevel=2,
        )

    # ── Per-group Kaplan-Meier observed survival at target_time ──────────────
    rows = []
    for g_idx, member_pos in enumerate(groups, start=1):
        T_g = T[member_pos]
        E_g = E[member_pos]
        p_g = pred_surv[member_pos]

        n_g = int(len(member_pos))
        pred_mean_g = float(np.mean(p_g))
        pred_min_g = float(np.min(p_g))
        pred_max_g = float(np.max(p_g))
        n_events_g = int(np.sum((E_g == 1) & (T_g <= target_time)))
        n_censored_g = int(np.sum((E_g == 0) & (T_g < target_time)))
        n_at_risk_g = int(np.sum(T_g >= target_time))
        max_followup_g = float(np.max(T_g))

        kmf_g = KaplanMeierFitter(alpha=alpha)
        kmf_g.fit(T_g, event_observed=E_g)

        s_at_max = float(
            _evaluate_km_survival(
                kmf_g, np.array([max_followup_g], dtype=float), side="right"
            )[0]
        )
        # KM at target_time is well-defined iff either follow-up reaches
        # target_time (at least one subject observed >= target_time) OR all
        # subjects experienced the event before target_time (S reached 0.0).
        km_supported = bool((max_followup_g >= target_time) or (s_at_max == 0.0))

        note = "ok"
        if km_supported:
            obs_surv_g = float(
                _evaluate_km_survival(
                    kmf_g, np.array([target_time], dtype=float), side="right"
                )[0]
            )
            if not np.isfinite(obs_surv_g):
                km_supported = False
                obs_surv_g = np.nan
                obs_ci_lo_g = np.nan
                obs_ci_hi_g = np.nan
                note = "undefined_km_non_finite"
            elif n_events_g == 0:
                obs_ci_lo_g = np.nan
                obs_ci_hi_g = np.nan
                note = "no_events_by_horizon_ci_undefined"
            elif obs_surv_g <= 0.0 or obs_surv_g >= 1.0:
                obs_ci_lo_g = np.nan
                obs_ci_hi_g = np.nan
                note = "boundary_survival_ci_undefined"
            else:
                obs_ci_lo_g, obs_ci_hi_g = _evaluate_km_ci(kmf_g, target_time)
        else:
            obs_surv_g = np.nan
            obs_ci_lo_g = np.nan
            obs_ci_hi_g = np.nan
            note = "unsupported_horizon_exceeds_group_followup"
            warnings.warn(
                f"Calibration group {g_idx} (n={n_g}, mean predicted survival="
                f"{pred_mean_g:.3f}) has no individuals at risk at target_time="
                f"{target_time:g} (group max follow-up={max_followup_g:g} with "
                f"residual censoring). Omitting undefined KM point rather than "
                f"extrapolating.",
                UserWarning,
                stacklevel=2,
            )

        rows.append({
            'group': g_idx,
            'n': n_g,
            'n_events_by_horizon': n_events_g,
            'n_censored_before_horizon': n_censored_g,
            'n_at_risk': n_at_risk_g,
            'max_followup': max_followup_g,
            'predicted_survival_mean': pred_mean_g,
            'predicted_survival_min': pred_min_g,
            'predicted_survival_max': pred_max_g,
            'observed_survival': obs_surv_g,
            'observed_ci_lower': obs_ci_lo_g,
            'observed_ci_upper': obs_ci_hi_g,
            'predicted_risk_mean': 1.0 - pred_mean_g,
            'observed_risk': (1.0 - obs_surv_g) if np.isfinite(obs_surv_g) else np.nan,
            'observed_risk_ci_lower': (
                (1.0 - obs_ci_hi_g) if np.isfinite(obs_ci_hi_g) else np.nan
            ),
            'observed_risk_ci_upper': (
                (1.0 - obs_ci_lo_g) if np.isfinite(obs_ci_lo_g) else np.nan
            ),
            'km_supported': km_supported,
            'note': note,
        })

    group_table = pd.DataFrame(rows)
    valid_df = group_table[group_table['km_supported']].copy()

    n_groups_estimated = int(len(valid_df))
    if n_groups_estimated == 0:
        raise SurvivalCalibrationError(
            f"No calibration groups have supported Kaplan-Meier estimates at "
            f"target_time={target_time:g}. Heavy censoring or short follow-up "
            f"prevents horizon-specific calibration."
        )

    valid_pred_surv = valid_df['predicted_survival_mean'].to_numpy(dtype=float)
    valid_obs_surv = valid_df['observed_survival'].to_numpy(dtype=float)
    valid_obs_ci_lo = valid_df['observed_ci_lower'].to_numpy(dtype=float)
    valid_obs_ci_hi = valid_df['observed_ci_upper'].to_numpy(dtype=float)
    valid_pred_risk = valid_df['predicted_risk_mean'].to_numpy(dtype=float)
    valid_obs_risk = valid_df['observed_risk'].to_numpy(dtype=float)
    valid_risk_ci_lo = valid_df['observed_risk_ci_lower'].to_numpy(dtype=float)
    valid_risk_ci_hi = valid_df['observed_risk_ci_upper'].to_numpy(dtype=float)
    valid_group_sizes = valid_df['n'].to_numpy(dtype=int)
    valid_group_events = valid_df['n_events_by_horizon'].to_numpy(dtype=int)
    valid_group_at_risk = valid_df['n_at_risk'].to_numpy(dtype=int)

    if scale == "survival":
        predicted_vals = valid_pred_surv
        observed_vals = valid_obs_surv
        ci_lo_vals = valid_obs_ci_lo
        ci_hi_vals = valid_obs_ci_hi
    else:
        predicted_vals = valid_pred_risk
        observed_vals = valid_obs_risk
        ci_lo_vals = valid_risk_ci_lo
        ci_hi_vals = valid_risk_ci_hi

    abs_errors = np.abs(valid_pred_surv - valid_obs_surv)
    mean_abs_error = float(np.average(abs_errors, weights=valid_group_sizes))
    max_abs_error = float(np.max(abs_errors))

    return {
        'predicted_survival': valid_pred_surv,
        'observed_survival': valid_obs_surv,
        'observed_ci_lower': valid_obs_ci_lo,
        'observed_ci_upper': valid_obs_ci_hi,
        'predicted_risk': valid_pred_risk,
        'observed_risk': valid_obs_risk,
        'observed_risk_ci_lower': valid_risk_ci_lo,
        'observed_risk_ci_upper': valid_risk_ci_hi,
        'predicted': predicted_vals,
        'observed': observed_vals,
        'ci_lower': ci_lo_vals,
        'ci_upper': ci_hi_vals,
        'group_sizes': valid_group_sizes,
        'group_events': valid_group_events,
        'group_at_risk': valid_group_at_risk,
        'n_groups_requested': n_groups,
        'n_groups_formed': int(n_groups_formed),
        'n_groups_estimated': n_groups_estimated,
        'n_groups_dropped': int(n_groups_formed - n_groups_estimated),
        'n_samples': int(n_samples),
        'n_events_total': int(n_events_total),
        'target_time': float(target_time),
        'scale': scale,
        'evaluation_type': evaluation_type,
        'alpha': float(alpha),
        'mean_abs_calibration_error': mean_abs_error,
        'max_abs_calibration_error': max_abs_error,
        'group_table': group_table,
    }


class BrierSupportError(ValueError):
    """
    Raised when survival Brier Score / IPCW evaluation cannot be computed
    meaningfully due to unsupported evaluation time(s), insufficient censoring
    survival support (G(t) below threshold or zero), or insufficient event
    information (e.g., zero observed events).

    Subclasses ValueError so direct callers catching ValueError continue to
    work while pipeline callers can distinguish expected support errors from
    unexpected programming failures.
    """


def _extract_cox_predictor_columns(
    fitted_model,
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
) -> List[str]:
    """
    Identify raw required predictor and strata column names for a fitted Cox model.

    Does NOT silently filter out missing columns so ``_validate_and_clean_brier_frame``
    raises an informative ``ValueError`` before downstream formulaic/Cox evaluation.
    Uses ``Formula(formula).required_variables`` for formula models to avoid confusing
    encoded design-matrix terms (e.g., ``C(TRTA)[T.Active]`` or ``AGE:SEX``) with raw
    input column names.
    """
    cols: List[str] = []
    formula = getattr(fitted_model, "formula", None)
    if not formula:
        inner_model = getattr(fitted_model, "_model", None)
        formula = getattr(inner_model, "formula", None) if inner_model is not None else None

    if formula:
        from formulaic import Formula
        cols.extend(sorted(Formula(formula).required_variables))
    elif hasattr(fitted_model, "params_") and hasattr(fitted_model.params_, "index"):
        # Non-formula (matrix-based) Cox models use raw DataFrame column names as params_.index
        cols.extend(str(c) for c in fitted_model.params_.index)

    strata = getattr(fitted_model, "strata", None)
    if strata:
        strata_cols = list(strata) if isinstance(strata, (list, tuple)) else [strata]
        cols.extend(str(c) for c in strata_cols)

    return [
        c for c in dict.fromkeys(cols)
        if c not in (duration_var, event_var)
    ]


def _validate_and_clean_brier_frame(
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    predictor_cols: List[str],
    context_label: str = "evaluation",
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Validate survival DataFrame columns, finite values, and binary events without
    mutating the caller's DataFrame. Excludes rows with missing values only with
    an explicit UserWarning so observations are never lost silently.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{context_label} data must be a pandas DataFrame.")
    if data.empty:
        raise BrierSupportError(
            f"Cannot compute survival Brier score: {context_label} dataset is empty."
        )

    required_cols = list(dict.fromkeys([duration_var, event_var, *predictor_cols]))
    missing_cols = [c for c in required_cols if c not in data.columns]
    if missing_cols:
        raise ValueError(
            f"{context_label} dataset is missing required column(s): {missing_cols}."
        )

    na_mask = data[required_cols].isna().any(axis=1)
    if na_mask.any():
        n_dropped = int(na_mask.sum())
        cols_with_na = [c for c in required_cols if data[c].isna().any()]
        warnings.warn(
            f"Excluding {n_dropped} observation(s) from {context_label} data with "
            f"missing values in {cols_with_na} before computing survival Brier score.",
            UserWarning,
            stacklevel=3,
        )
        clean_df = data.loc[~na_mask]
    else:
        clean_df = data

    if clean_df.empty:
        raise BrierSupportError(
            f"Cannot compute survival Brier score: no complete observations remain "
            f"in {context_label} data after excluding missing values."
        )

    try:
        T = pd.to_numeric(clean_df[duration_var], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Duration column '{duration_var}' in {context_label} data must be numeric."
        ) from exc

    if not np.all(np.isfinite(T)):
        raise ValueError(
            f"Duration column '{duration_var}' in {context_label} data contains "
            f"non-finite values (NaN or Inf)."
        )

    event_series = clean_df[event_var]
    if pd.api.types.is_bool_dtype(event_series):
        E = event_series.to_numpy(dtype=int)
    else:
        try:
            E_float = pd.to_numeric(event_series, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Event column '{event_var}' in {context_label} data must contain "
                f"binary values (0=censored, 1=event)."
            ) from exc
        if not np.all(np.isfinite(E_float)):
            raise ValueError(
                f"Event column '{event_var}' in {context_label} data contains "
                f"non-finite values."
            )
        unique_e = set(np.unique(E_float).tolist())
        if not unique_e.issubset({0.0, 1.0}):
            bad_e = sorted(unique_e - {0.0, 1.0})
            raise ValueError(
                f"Event column '{event_var}' in {context_label} data must contain "
                f"binary values (0=censored, 1=event). Found: {bad_e}."
            )
        E = E_float.astype(int)

    for col in predictor_cols:
        col_series = clean_df[col]
        if pd.api.types.is_numeric_dtype(col_series) and not pd.api.types.is_bool_dtype(col_series):
            vals = col_series.to_numpy(dtype=float)
            if not np.all(np.isfinite(vals)):
                raise ValueError(
                    f"Predictor column '{col}' in {context_label} data contains "
                    f"non-finite values (Inf/-Inf)."
                )

    return clean_df, T, E


def _evaluate_km_survival(
    kmf,
    times: np.ndarray,
    side: str = "right",
) -> np.ndarray:
    """
    Evaluate a fitted KaplanMeierFitter survival function without calling
    ``predict()`` (which collapses 1-element outputs via ``.squeeze()``).

    Args:
        kmf: Fitted lifelines KaplanMeierFitter.
        times: 1D array of query times.
        side: ``"right"`` for right-continuous G(t) = P(C > t), or ``"left"``
            for left-continuous limit G(t-) = P(C >= t).

    Returns:
        1D float64 NumPy array aligned positionally with ``times``.
    """
    sf = kmf.survival_function_.iloc[:, 0]
    c_times = sf.index.to_numpy(dtype=float)
    c_vals = sf.to_numpy(dtype=float)
    t_arr = np.asarray(times, dtype=float).ravel()

    if len(c_times) == 0:
        return np.ones(len(t_arr), dtype=float)

    idx = np.searchsorted(c_times, t_arr, side=side) - 1
    return np.where(
        idx >= 0,
        c_vals[np.clip(idx, 0, len(c_vals) - 1)],
        1.0,
    ).astype(float)


def _predict_survival_matrix(
    fitted_model,
    eval_df: pd.DataFrame,
    time_grid: np.ndarray,
) -> np.ndarray:
    """
    Predict subject survival probabilities S_hat(t | X_i) in a single vectorized
    call with shape ``(len(time_grid), len(eval_df))``.

    Preserves exact subject alignment (including on shuffled non-contiguous
    indices and one-row DataFrames) and enforces the exact survival boundary
    ``S_hat(t | X_i) = 1.0`` for evaluation times strictly before the model's
    first positive baseline cumulative hazard event time (avoiding lifelines'
    left-endpoint ``np.interp`` clamping from the first fitted event time).
    """
    times_arr = np.asarray(time_grid, dtype=float).ravel()
    n_times = len(times_arr)
    n_obs = len(eval_df)

    sf_raw = fitted_model.predict_survival_function(eval_df, times=times_arr)
    if isinstance(sf_raw, pd.DataFrame):
        if (
            eval_df.index.is_unique
            and sf_raw.columns.is_unique
            and len(sf_raw.columns) == n_obs
            and list(sf_raw.columns) != list(eval_df.index)
            and set(sf_raw.columns) == set(eval_df.index)
        ):
            sf_raw = sf_raw.loc[:, eval_df.index]
        S_mat = sf_raw.to_numpy(dtype=float, copy=True)
    else:
        S_mat = np.asarray(sf_raw, dtype=float).copy()

    if S_mat.ndim == 0:
        S_mat = S_mat.reshape(1, 1)
    elif S_mat.ndim == 1:
        if n_times == 1 and len(S_mat) == n_obs:
            S_mat = S_mat.reshape(1, n_obs)
        elif n_obs == 1 and len(S_mat) == n_times:
            S_mat = S_mat.reshape(n_times, 1)

    if S_mat.shape != (n_times, n_obs):
        raise ValueError(
            f"Predicted survival matrix has unexpected shape {S_mat.shape}; "
            f"expected ({n_times}, {n_obs})."
        )

    # Enforce exact left boundary S(t | X) = 1.0 strictly before the first
    # observed event in the fitted Cox baseline cumulative hazard.
    bch = getattr(fitted_model, "baseline_cumulative_hazard_", None)
    if isinstance(bch, pd.DataFrame) and not bch.empty:
        strata = getattr(fitted_model, "strata", None)
        if not strata:
            h0_vals = bch.iloc[:, 0].to_numpy(dtype=float)
            h0_times = bch.index.to_numpy(dtype=float)
            pos_idx = np.where(h0_vals > 0.0)[0]
            if len(pos_idx) == 0:
                S_mat[:, :] = 1.0
            else:
                t_first_evt = float(h0_times[pos_idx[0]])
                before_first = times_arr < t_first_evt
                if np.any(before_first):
                    S_mat[before_first, :] = 1.0
        else:
            strata_cols = list(strata) if isinstance(strata, (list, tuple)) else [strata]
            h0_times = bch.index.to_numpy(dtype=float)
            for key, grp_positions in eval_df.reset_index(drop=True).groupby(strata_cols).groups.items():
                if key not in bch.columns:
                    continue
                h0_vals = bch[key].to_numpy(dtype=float)
                pos_idx = np.where(h0_vals > 0.0)[0]
                pos_arr = np.asarray(grp_positions, dtype=int)
                if len(pos_idx) == 0:
                    S_mat[:, pos_arr] = 1.0
                else:
                    t_first_evt = float(h0_times[pos_idx[0]])
                    before_first = times_arr < t_first_evt
                    if np.any(before_first):
                        S_mat[np.ix_(before_first, pos_arr)] = 1.0

    if not np.all(np.isfinite(S_mat)):
        raise ValueError("Predicted survival probabilities contain non-finite values.")
    if np.any(S_mat < -1e-6) or np.any(S_mat > 1.0 + 1e-6):
        raise ValueError(
            "Predicted survival probabilities must lie within [0, 1]."
        )
    return np.clip(S_mat, 0.0, 1.0)


def _compute_graf_ipcw_brier(
    T: np.ndarray,
    E: np.ndarray,
    S_mat: np.ndarray,
    time_grid: np.ndarray,
    G_T_minus: np.ndarray,
    G_grid: np.ndarray,
) -> np.ndarray:
    """
    Compute Graf et al. (1999) IPCW time-dependent Brier Score:

        BS(t) = (1 / N) * sum_i [
            I(T_i <= t, E_i = 1) * S_hat_i(t)^2 / G(T_i-)
            + I(T_i > t) * (1 - S_hat_i(t))^2 / G(t)
        ]

    Uses left-continuous G(T_i-) for observed events and right-continuous G(t)
    for event-free survivors. Never divides by zero or replaces invalid weights.
    """
    n_obs = len(T)
    n_times = len(time_grid)
    scores = np.empty(n_times, dtype=float)

    for j, t in enumerate(time_grid):
        g_t = float(G_grid[j])
        if not np.isfinite(g_t) or g_t <= 0.0:
            raise BrierSupportError(
                f"Invalid IPCW censoring survival probability G(t={t:.4g}) = {g_t}. "
                f"Cannot divide by zero or non-positive censoring weight."
            )

        is_event_by_t = (T <= t) & (E == 1)
        if np.any(is_event_by_t):
            g_evt = G_T_minus[is_event_by_t]
            if not np.all(np.isfinite(g_evt)) or np.any(g_evt <= 0.0):
                raise BrierSupportError(
                    f"Encountered non-positive or non-finite IPCW weight G(T_i-) "
                    f"for observed event(s) at or before t={t:.4g}."
                )
            term1 = float(np.sum((S_mat[j, is_event_by_t] ** 2) / g_evt))
        else:
            term1 = 0.0

        is_after_t = T > t
        if np.any(is_after_t):
            term2 = float(np.sum(((1.0 - S_mat[j, is_after_t]) ** 2) / g_t))
        else:
            term2 = 0.0

        score = (term1 + term2) / float(n_obs)
        if not np.isfinite(score):
            raise BrierSupportError(
                f"Computed non-finite IPCW Brier Score at t={t:.4g}."
            )
        scores[j] = score

    return scores


def survival_brier_score(
    fitted_model,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    target_time: Optional[float] = None,
    n_points: int = 100,
    min_censoring_prob: float = 0.05,
    times: Optional[np.ndarray] = None,
    censoring_data: Optional[pd.DataFrame] = None,
    censoring_source: str = "evaluation",
    target_time_is_explicit: bool = True,
) -> Dict:
    """
    Compute Graf et al. (1999) IPCW time-dependent Brier Score and Integrated
    Brier Score (IBS) for right-censored survival models.

    Mathematical definition:
        BS(t) = (1 / N) * sum_i [
            I(T_i <= t, E_i = 1) * S_hat(t | X_i)^2 / G(T_i-)
            + I(T_i > t) * (1 - S_hat(t | X_i))^2 / G(t)
        ]

        IBS = (1 / (t_max - t_min)) * integral_{t_min}^{t_max} BS(t) dt

    where:
    - ``E_i = 1`` indicates an observed event and ``E_i = 0`` indicates right-censoring.
    - ``G(t) = P(C > t)`` is estimated via reverse Kaplan-Meier
      (``KaplanMeierFitter().fit(T_cens, event_observed=1 - E_cens)``).
    - Observed events use the **left-continuous limit** ``G(T_i-)`` (strictly prior
      to ``T_i``), while event-free survivors beyond ``t`` use right-continuous
      ``G(t)``.
    - Note on tie convention: using ``G(T_i-)`` with standard reverse KM handles
      tied event and censoring times consistently with Graf et al. (1999) and
      avoids right-continuous downward jumps at tied timestamps; this can differ
      numerically from implementations such as ``scikit-survival`` on datasets
      containing exact event/censoring ties, while coinciding on no-tie datasets.
    - ``min_censoring_prob`` (default ``0.05``) is a configurable numerical-stability
      policy preventing extreme right-tail IPCW variance explosion when ``G(t)``
      approaches zero; it is not a universal statistical threshold.

    Statistical assumptions:
    - Marginal KM-IPCW assumes non-informative (conditionally independent)
      right-censoring ``C ⟂ (T*, X)`` and positive censoring survival support
      ``G(t) >= min_censoring_prob`` over the evaluation interval.
    - When evaluated on the training cohort, Brier Score and IBS reflect
      **apparent (in-sample)** performance rather than independent external
      validation.

    Args:
        fitted_model: Fitted lifelines ``CoxPHFitter`` (or compatible survival
            model implementing ``predict_survival_function``).
        model_data: Evaluation DataFrame (not mutated).
        duration_var: Time-to-event column.
        event_var: Event indicator column (``1=event``, ``0=censored``).
        target_time: Target evaluation time point. If ``None``, defaults to the
            median observed duration when within valid support, falling back to
            a valid effective time with a ``UserWarning``.
        n_points: Number of grid points for the default time curve (default 100;
            must be >= 2).
        min_censoring_prob: Minimum censoring survival probability ``G(t)``
            required for valid evaluation (default ``0.05``, in ``(0, 1]``).
        times: Optional explicit strictly increasing 1D array of evaluation times.
        censoring_data: Optional reference DataFrame containing ``duration_var``
            and ``event_var`` used to estimate the censoring distribution ``G``
            (e.g., training cohort when ``censoring_source="training"``). When
            ``None``, ``G`` is estimated from ``model_data``.
        censoring_source: Label describing the censoring reference population
            (e.g., ``"evaluation"``, ``"external"``, ``"training"``).
        target_time_is_explicit: If ``True`` (default when ``target_time`` is
            passed), an unsupported ``target_time`` raises ``BrierSupportError``
            (subclass of ``ValueError``). If ``False``, an unsupported default
            ``target_time`` falls back to a valid effective time with a warning.

    Returns:
        Dictionary containing:
            - ``'time_points'``: 1D float64 NumPy array of strictly increasing
              evaluation times spanning the usable follow-up interval.
            - ``'brier_scores'``: 1D float64 NumPy array of IPCW Brier Scores.
            - ``'target_time'``: Effective scalar evaluation time ``t*``.
            - ``'brier_at_target'``: Scalar IPCW Brier Score at ``t*``.
            - ``'brier_score'``: Alias equal to ``brier_at_target``.
            - ``'integrated_brier_score'``: Trapezoidal IBS normalized by
              ``time_points[-1] - time_points[0]`` (or ``np.nan`` if fewer than
              two distinct valid times exist).
            - ``'eval_range'``: Tuple ``(float(time_points[0]), float(time_points[-1]))``.
            - ``'censoring_source'``: Censoring reference population label.

    Raises:
        ValueError / BrierSupportError: If inputs are invalid, zero observed
            events are present, no valid censoring support exists, or an
            explicit ``target_time`` / ``times`` falls outside valid support.
    """
    from lifelines import KaplanMeierFitter

    if not isinstance(min_censoring_prob, (int, float, np.number)) or not np.isfinite(min_censoring_prob):
        raise ValueError(
            f"min_censoring_prob must be a finite float in (0, 1]. Received: {min_censoring_prob!r}"
        )
    min_censoring_prob = float(min_censoring_prob)
    if not (0.0 < min_censoring_prob <= 1.0):
        raise ValueError(
            f"min_censoring_prob must be in (0, 1]. Received: {min_censoring_prob}"
        )
    if times is None and (not isinstance(n_points, (int, np.integer)) or int(n_points) < 2):
        raise ValueError(f"n_points must be an integer >= 2. Received: {n_points!r}")

    predictor_cols = _extract_cox_predictor_columns(
        fitted_model, model_data, duration_var, event_var
    )
    eval_df, T, E = _validate_and_clean_brier_frame(
        model_data,
        duration_var=duration_var,
        event_var=event_var,
        predictor_cols=predictor_cols,
        context_label="evaluation",
    )

    if int(np.sum(E == 1)) == 0:
        raise BrierSupportError(
            "Cannot compute survival Brier score: evaluation dataset contains "
            "zero observed events."
        )

    # Estimate censoring survival distribution G(t) = P(C > t) via reverse KM
    if censoring_data is not None:
        _, T_cens, E_cens = _validate_and_clean_brier_frame(
            censoring_data,
            duration_var=duration_var,
            event_var=event_var,
            predictor_cols=[],
            context_label=f"censoring ({censoring_source})",
        )
        effective_censoring_source = censoring_source
    else:
        T_cens, E_cens = T, E
        effective_censoring_source = censoring_source

    kmf_censoring = KaplanMeierFitter()
    kmf_censoring.fit(T_cens, event_observed=1 - E_cens)

    c_sf = kmf_censoring.survival_function_.iloc[:, 0]
    c_times = c_sf.index.to_numpy(dtype=float)
    c_vals = c_sf.to_numpy(dtype=float)

    # Determine valid follow-up support bounds without extrapolating beyond the
    # trained Cox baseline survival horizon or usable censoring support.
    t_min_allowed = min(0.0, float(T.min()))
    t_max_eval = float(T.max())
    t_max_cens_timeline = float(c_times[-1]) if len(c_times) > 0 else t_max_eval

    t_max_model = np.inf
    bs_attr = getattr(fitted_model, "baseline_survival_", None)
    if isinstance(bs_attr, pd.DataFrame) and not bs_attr.empty:
        t_max_model = float(bs_attr.index.to_numpy(dtype=float).max())

    t_hard_upper = min(t_max_eval, t_max_cens_timeline, t_max_model)

    # Find first censoring drop strictly below min_censoring_prob
    below_thresh = np.where(c_vals < min_censoring_prob)[0]
    t_cens_drop = float(c_times[below_thresh[0]]) if len(below_thresh) > 0 else np.inf

    def _is_time_supported(t_val: float) -> Tuple[bool, str]:
        if not np.isfinite(t_val):
            return False, f"time {t_val!r} is not finite."
        if t_val < t_min_allowed - 1e-12:
            return (
                False,
                f"time {t_val:.4g} is below minimum allowed time {t_min_allowed:.4g}.",
            )
        if t_val > t_max_model + 1e-12:
            return (
                False,
                f"time {t_val:.4g} exceeds trained Cox baseline survival horizon "
                f"({t_max_model:.4g}); upper-tail extrapolation is not allowed.",
            )
        if t_val > t_max_eval + 1e-12:
            return (
                False,
                f"time {t_val:.4g} exceeds evaluation follow-up horizon ({t_max_eval:.4g}).",
            )
        if t_val > t_max_cens_timeline + 1e-12:
            return (
                False,
                f"time {t_val:.4g} exceeds censoring reference follow-up horizon "
                f"({t_max_cens_timeline:.4g}).",
            )
        g_val = float(_evaluate_km_survival(kmf_censoring, np.array([t_val]), side="right")[0])
        if not np.isfinite(g_val) or g_val <= 0.0 or g_val < min_censoring_prob:
            return (
                False,
                f"censoring survival probability G(t={t_val:.4g}) = {g_val:.4f} is "
                f"below min_censoring_prob={min_censoring_prob:.4g}.",
            )
        return True, ""

    # Determine upper usable grid endpoint within valid support
    supported_obs_mask = (T <= t_hard_upper + 1e-12) & (T < t_cens_drop)
    G_obs_right = _evaluate_km_survival(kmf_censoring, T, side="right")
    supported_obs_mask &= G_obs_right >= min_censoring_prob

    if np.any(supported_obs_mask):
        t_upper_usable = float(T[supported_obs_mask].max())
    else:
        supported_c_mask = (c_times <= t_hard_upper + 1e-12) & (c_vals >= min_censoring_prob)
        if np.any(supported_c_mask):
            t_upper_usable = float(c_times[supported_c_mask].max())
        else:
            raise BrierSupportError(
                f"No valid evaluation time satisfies G(t) >= {min_censoring_prob:.4g} "
                f"within follow-up support."
            )

    # First observed event within usable support (for default grid lower bound)
    evt_times = T[E == 1]
    evt_in_support = evt_times[evt_times <= t_upper_usable + 1e-12]
    if len(evt_in_support) == 0:
        raise BrierSupportError(
            f"No observed events occur within valid censoring support "
            f"(t <= {t_upper_usable:.4g} with G(t) >= {min_censoring_prob:.4g})."
        )
    t_first_event = float(evt_in_support.min())

    # Validate explicit times grid first (when supplied) so implicit target_time
    # selection stays strictly inside the supplied grid range.
    validated_explicit_times: Optional[np.ndarray] = None
    if times is not None:
        validated_explicit_times = np.asarray(times, dtype=float).ravel()
        if len(validated_explicit_times) == 0:
            raise ValueError("times must contain at least one evaluation time.")
        if not np.all(np.isfinite(validated_explicit_times)):
            raise ValueError("times must contain only finite values.")
        if len(validated_explicit_times) >= 2 and not np.all(np.diff(validated_explicit_times) > 0.0):
            raise ValueError("times must be strictly increasing.")
        for t_val in validated_explicit_times:
            ok, reason = _is_time_supported(float(t_val))
            if not ok:
                raise BrierSupportError(
                    f"Evaluation time t={t_val:.4g} in 'times' is outside valid "
                    f"support [{t_min_allowed:.4g}, {t_upper_usable:.4g}]: {reason}"
                )

    # Resolve target_time (explicit vs default)
    is_explicit = (target_time is not None) and bool(target_time_is_explicit)
    if target_time is None:
        median_t = float(np.median(T))
        if validated_explicit_times is not None:
            t_lo = float(validated_explicit_times[0])
            t_hi = float(validated_explicit_times[-1])
            med_ok, _ = _is_time_supported(median_t)
            if med_ok and (t_lo - 1e-12 <= median_t <= t_hi + 1e-12):
                effective_target_time = median_t
            else:
                # Choose a valid actual knot from the supplied time grid (closest to median_t)
                nearest_knot_idx = int(
                    np.argmin(np.abs(validated_explicit_times - median_t))
                )
                effective_target_time = float(validated_explicit_times[nearest_knot_idx])
        else:
            candidate_target = median_t
            target_ok, target_reason = _is_time_supported(candidate_target)
            if target_ok:
                effective_target_time = candidate_target
            else:
                supported_T = T[supported_obs_mask]
                if len(supported_T) > 0:
                    fallback_cand = float(np.median(supported_T))
                    fb_ok, _ = _is_time_supported(fallback_cand)
                    effective_target_time = fallback_cand if fb_ok else t_upper_usable
                else:
                    effective_target_time = t_upper_usable

                fb_final_ok, fb_reason = _is_time_supported(effective_target_time)
                if not fb_final_ok:
                    raise BrierSupportError(
                        f"Unable to determine a valid effective target_time within support: {fb_reason}"
                    )
                warnings.warn(
                    f"Default target_time={candidate_target:.4g} is outside valid IPCW "
                    f"support ({target_reason}); using effective target_time="
                    f"{effective_target_time:.4g} within [{t_first_event:.4g}, {t_upper_usable:.4g}].",
                    UserWarning,
                    stacklevel=2,
                )
    else:
        try:
            candidate_target = float(target_time)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"target_time must be a finite number. Received: {target_time!r}"
            ) from exc

        target_ok, target_reason = _is_time_supported(candidate_target)
        if target_ok:
            effective_target_time = candidate_target
        elif is_explicit:
            raise BrierSupportError(
                f"Explicit target_time={candidate_target:.4g} is outside valid follow-up "
                f"support [{t_min_allowed:.4g}, {t_upper_usable:.4g}]: {target_reason}"
            )
        else:
            # Default target_time fallback: prefer median of supported durations
            supported_T = T[supported_obs_mask]
            if len(supported_T) > 0:
                fallback_cand = float(np.median(supported_T))
                fb_ok, _ = _is_time_supported(fallback_cand)
                effective_target_time = fallback_cand if fb_ok else t_upper_usable
            else:
                effective_target_time = t_upper_usable

            fb_final_ok, fb_reason = _is_time_supported(effective_target_time)
            if not fb_final_ok:
                raise BrierSupportError(
                    f"Unable to determine a valid effective target_time within support: {fb_reason}"
                )
            warnings.warn(
                f"Default target_time={candidate_target:.4g} is outside valid IPCW "
                f"support ({target_reason}); using effective target_time="
                f"{effective_target_time:.4g} within [{t_first_event:.4g}, {t_upper_usable:.4g}].",
                UserWarning,
                stacklevel=2,
            )

    # Build evaluation time grid
    if validated_explicit_times is not None:
        time_points = validated_explicit_times.copy()
        # When target_time was implicit (None) and median_t lay strictly inside the
        # supplied range between knots, ensure exact target_time inclusion while
        # keeping endpoints and strict monotonicity intact.
        if (
            target_time is None
            and not np.any(np.isclose(time_points, effective_target_time, rtol=0.0, atol=1e-12))
        ):
            time_points = np.sort(np.append(time_points, effective_target_time))
            keep = np.concatenate(([True], np.diff(time_points) > 1e-12))
            time_points = time_points[keep]
            nearest_idx = int(np.argmin(np.abs(time_points - effective_target_time)))
            if abs(time_points[nearest_idx] - effective_target_time) <= 1e-12:
                time_points[nearest_idx] = effective_target_time
    else:
        t_grid_min = min(t_first_event, effective_target_time)
        t_grid_max = max(t_upper_usable, effective_target_time)
        if t_grid_max <= t_grid_min + 1e-12:
            time_points = np.array([effective_target_time], dtype=float)
        else:
            base_grid = np.linspace(t_grid_min, t_grid_max, int(n_points), dtype=float)
            # Ensure exact effective_target_time is present as a grid knot
            if not np.any(np.isclose(base_grid, effective_target_time, rtol=0.0, atol=1e-12)):
                base_grid = np.sort(np.append(base_grid, effective_target_time))
            # Filter any floating-point duplicates while maintaining strict increase
            keep = np.concatenate(([True], np.diff(base_grid) > 1e-12))
            time_points = base_grid[keep]
            # Snap nearest knot to exact effective_target_time
            nearest_idx = int(np.argmin(np.abs(time_points - effective_target_time)))
            if abs(time_points[nearest_idx] - effective_target_time) <= 1e-12:
                time_points[nearest_idx] = effective_target_time

    # Evaluate IPCW weights: left-continuous G(T_i-) for events, right-continuous G(t) for survivors
    G_T_minus = _evaluate_km_survival(kmf_censoring, T, side="left")

    # Compute survival predictions & Brier scores on the grid (+ exact target_time if not in custom times)
    target_matches = np.where(np.isclose(time_points, effective_target_time, rtol=0.0, atol=1e-12))[0]
    if len(target_matches) > 0:
        query_times = time_points
        S_mat = _predict_survival_matrix(fitted_model, eval_df, query_times)
        G_grid = _evaluate_km_survival(kmf_censoring, query_times, side="right")
        brier_scores = _compute_graf_ipcw_brier(T, E, S_mat, query_times, G_T_minus, G_grid)
        brier_at_target = float(brier_scores[target_matches[0]])
    else:
        query_times = np.append(time_points, effective_target_time)
        S_mat_all = _predict_survival_matrix(fitted_model, eval_df, query_times)
        G_grid_all = _evaluate_km_survival(kmf_censoring, query_times, side="right")
        brier_all = _compute_graf_ipcw_brier(T, E, S_mat_all, query_times, G_T_minus, G_grid_all)
        brier_scores = brier_all[:-1]
        brier_at_target = float(brier_all[-1])

    # Integrated Brier Score via normalized trapezoidal rule
    if len(time_points) >= 2 and (time_points[-1] - time_points[0]) > 0.0:
        ibs = float(
            np.trapezoid(brier_scores, time_points)
            / (time_points[-1] - time_points[0])
        )
    else:
        ibs = float("nan")
        warnings.warn(
            "Integrated Brier Score (IBS) is undefined because fewer than two "
            "distinct valid evaluation times exist in follow-up support.",
            UserWarning,
            stacklevel=2,
        )

    return {
        'time_points': time_points,
        'brier_scores': brier_scores,
        'target_time': float(effective_target_time),
        'brier_at_target': float(brier_at_target),
        'brier_score': float(brier_at_target),
        'integrated_brier_score': float(ibs),
        'eval_range': (float(time_points[0]), float(time_points[-1])),
        'censoring_source': str(effective_censoring_source),
    }


def survival_roc(
    fitted_model,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    target_time: float
) -> Dict[str, np.ndarray]:
    """
    Compute time-dependent ROC for survival models.

    Classifies subjects as "event before target_time" (1) or
    "no event by target_time" (0), then computes ROC using partial
    hazard as risk score.

    Args:
        fitted_model: Fitted lifelines CoxPHFitter.
        model_data: DataFrame used for fitting.
        duration_var: Time-to-event column.
        event_var: Event indicator column (1=event, 0=censored).
        target_time: Time point for evaluation.

    Returns:
        Dictionary with 'fpr', 'tpr', 'auc'.

    Raises:
        ValueError: If target_time is not within the follow-up period.
    """
    import warnings
    from sklearn.metrics import roc_curve, roc_auc_score

    T = model_data[duration_var].values
    E = model_data[event_var].values

    max_followup = T.max()
    if target_time > max_followup:
        raise ValueError(
            f"target_time ({target_time}) exceeds maximum follow-up "
            f"({max_followup}). ROC cannot be computed because all "
            f"subjects have the same outcome by that time. "
            f"Choose target_time <= {max_followup:.1f}."
        )

    # Risk scores (partial hazard)
    risk_scores = fitted_model.predict_partial_hazard(model_data).values

    # Mask and true labels
    mask = ((T <= target_time) & (E == 1)) | (T > target_time)
    y_true = ((T <= target_time) & (E == 1)).astype(int)

    # Verifica se y_true[mask] tem duas classes
    y_true_masked = y_true[mask]
    if len(np.unique(y_true_masked)) < 2:
        raise ValueError(
            f"Only one class present in y_true at target_time={target_time}. "
            f"ROC is undefined. Try a different target_time."
        )

    fpr, tpr, _ = roc_curve(y_true_masked, risk_scores[mask])
    auc_val = roc_auc_score(y_true_masked, risk_scores[mask])

    return {
        'fpr': fpr,
        'tpr': tpr,
        'auc': float(auc_val)
    }


def residuals_vs_fitted(
    residuals: np.ndarray,
    fitted_values: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Compute residuals vs fitted values for regression diagnostics.

    Used to assess homoscedasticity (constant variance) and linearity
    assumptions. A random scatter around zero suggests assumptions hold.

    Args:
        residuals: Model residuals (observed - predicted).
        fitted_values: Fitted/predicted values.

    Returns:
        Dictionary with 'residuals' and 'fitted' arrays.
    """
    return {
        'residuals': np.asarray(residuals),
        'fitted': np.asarray(fitted_values)
    }


def qq_plot(
    residuals: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Compute Q-Q plot data for normality assessment.

    Compares the quantiles of residuals against theoretical quantiles
    of a normal distribution. Points following the diagonal line
    indicate normality.

    Args:
        residuals: Model residuals.

    Returns:
        Dictionary with 'theoretical_quantiles' and 'sample_quantiles'.
    """
    theoretical_quantiles, sample_quantiles = stats.probplot(
        residuals, dist="norm"
    )

    return {
        'theoretical_quantiles': theoretical_quantiles[0],
        'sample_quantiles': theoretical_quantiles[1]
    }


def calibration_curve_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 20,
    strategy: str = "quantile",
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict:
    """
    Calibration curve with bootstrap percentile confidence intervals.

    Bins observations by predicted probability (vigintile = 20 bins by
    default, matching paper method). For each bin computes observed
    event rate and CI from bootstrap resamples.

    Args:
        y_true: True binary labels (0/1).
        y_prob: Predicted probabilities.
        n_bins: Number of bins (default 20 — vigintile).
        strategy: Binning strategy: "quantile" (equal frequency, default)
            or "uniform" (equal width).
        n_bootstrap: Number of bootstrap resamples for CI (default 200).
        alpha: Significance level (default 0.05 → 95% CI).
        random_state: Seed for reproducibility.

    Returns:
        Dictionary with:
            - 'mean_predicted': array of mean predicted probability per bin.
            - 'fraction_positive': array of observed event rate per bin.
            - 'ci_lower': array of CI lower bounds per bin.
            - 'ci_upper': array of CI upper bounds per bin.
            - 'n_per_bin': array of observation counts per bin.
            - 'n_bins': actual number of bins returned.
            - 'strategy': binning strategy used.
            - 'n_bootstrap': number of bootstrap resamples.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    rng    = np.random.default_rng(random_state)

    # ── Observed calibration curve ────────────────────────────────────────
    frac_pos, mean_pred = sklearn_calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )

    # Count observations per bin using same binning logic as sklearn
    # (replicate quantile or uniform binning to get counts)
    if strategy == "quantile":
        quantiles = np.percentile(
            y_prob, np.linspace(0, 100, n_bins + 1)
        )
        bin_ids = np.searchsorted(quantiles[1:-1], y_prob)
    else:
        bin_ids = np.digitize(y_prob, np.linspace(0, 1, n_bins + 1)[1:-1])

    n_actual = len(mean_pred)
    n_per_bin = np.array([
        int(np.sum(bin_ids == i)) for i in range(n_actual)
    ])

    # ── Bootstrap CIs per bin ─────────────────────────────────────────────
    n = len(y_true)
    boot_fracs = np.full((n_bootstrap, n_actual), np.nan)

    for b in range(n_bootstrap):
        idx         = rng.integers(0, n, n)
        y_true_b    = y_true[idx]
        y_prob_b    = y_prob[idx]

        if len(np.unique(y_true_b)) < 2:
            continue

        try:
            frac_b, _ = sklearn_calibration_curve(
                y_true_b, y_prob_b,
                n_bins=n_bins, strategy=strategy
            )
            # sklearn may return fewer bins if some are empty
            min_len = min(len(frac_b), n_actual)
            boot_fracs[b, :min_len] = frac_b[:min_len]
        except Exception:
            pass

    lo_pct = (alpha / 2) * 100
    hi_pct = (1 - alpha / 2) * 100

    ci_lower = np.nanpercentile(boot_fracs, lo_pct, axis=0)
    ci_upper = np.nanpercentile(boot_fracs, hi_pct, axis=0)

    return {
        'mean_predicted':    mean_pred,
        'fraction_positive': frac_pos,
        'ci_lower':          ci_lower,
        'ci_upper':          ci_upper,
        'n_per_bin':         n_per_bin,
        'n_bins':            n_actual,
        'strategy':          strategy,
        'n_bootstrap':       n_bootstrap,
    }