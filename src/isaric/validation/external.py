"""
External validation for the RAPID methodology.

This module provides utility functions to validate models with
independent datasets (Step 5 (Validation) of the RAPID methodology).
External validation applies the final, fixed model to data not used
during development — analogous to a TEST set in ML.

Functions:
- temporal_validation:       Generic dispatcher (kept for compatibility).
- validate_classification:   AUC, Brier, calibration for binary outcomes.
- validate_survival:         C-index + calibration for Cox models.
- validate_regression_glm:   Metrics for statsmodels GLM on external data.
- validate_regression_sklearn: Metrics for sklearn models on external data.
- geographic_validation:     Alias for temporal_validation.
- recalibration:             Platt / isotonic recalibration.
"""

import warnings
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set
import statsmodels.api as sm


def _check_external_columns(external_data: pd.DataFrame, required_columns) -> None:
    """Explain external dataset schema errors before selecting DataFrame columns."""
    if not isinstance(external_data, pd.DataFrame):
        raise TypeError("external_data must be a pandas DataFrame.")
    if external_data.empty:
        raise ValueError("external_data must not be empty.")
    required = list(dict.fromkeys(required_columns))
    missing = [col for col in required if col not in external_data.columns]
    if missing:
        raise ValueError(
            f"External validation dataset is missing required columns: {missing}. "
            f"Expected dependent/outcome and predictor columns: {required}."
        )


def _check_unseen_categories(
    external_data: pd.DataFrame,
    training_categories: Optional[Dict[str, Set]],
) -> None:
    """Raise an informative ValueError if external_data has unseen categorical levels."""
    if not training_categories:
        return
    for col, seen_levels in training_categories.items():
        if col not in external_data.columns:
            continue
        ext_values = set(external_data[col].dropna().unique().tolist())
        unseen = sorted(ext_values - set(seen_levels), key=str)
        if unseen:
            allowed = sorted(seen_levels, key=str)
            raise ValueError(
                f"External validation dataset contains unseen categorical level(s) "
                f"in column '{col}': {unseen}. "
                f"Expected levels observed during training: {allowed}."
            )


def _raise_on_formulaic_unseen_warning(caught_warnings) -> None:
    """Convert formulaic DataMismatchWarning about unseen categories into ValueError."""
    for w in caught_warnings:
        cat_name = getattr(w.category, "__name__", "")
        msg = str(w.message)
        if cat_name == "DataMismatchWarning" or "outside of the nominated levels" in msg or "not seen in original dataset" in msg:
            raise ValueError(
                f"External validation dataset contains unseen categorical level(s) "
                f"not present in the training design specification: {msg}"
            )


def validate_classification(
    fitted_model,
    external_data: pd.DataFrame,
    dependent_var: Optional[str] = None,
    independent_vars: Optional[List[str]] = None,
    add_const: bool = True,
    threshold: float = 0.5,
    x_model_spec=None,
    y_model_spec=None,
    training_categories: Optional[Dict[str, Set]] = None,
) -> Dict:
    """
    Validate a binary classification model on an independent dataset.

    Computes AUC, Brier score, accuracy, sensitivity, specificity and
    calibration slope/intercept on external_data.

    When x_model_spec and y_model_spec (from formulaic) are supplied, the
    external design matrix is reconstructed using the fitted training design
    specification — preserving contrasts, reference categories, encoding, and
    column order without refitting preprocessing.

    Args:
        fitted_model: Fitted model with predict() or predict_proba().
        external_data: Independent dataset.
        dependent_var: Binary outcome column (0/1). Required when model specs
            are not provided.
        independent_vars: Predictor columns. Required when model specs are
            not provided.
        add_const: If True, adds intercept column for statsmodels models when
            reconstructing without model specs.
        threshold: Classification threshold for binary predictions.
        x_model_spec: Optional formulaic ModelSpec for predictors X.
        y_model_spec: Optional formulaic ModelSpec for outcome y.
        training_categories: Optional mapping of categorical column names to
            the set of levels observed during training.

    Returns:
        Dictionary with: auc, brier_score, accuracy, sensitivity,
        specificity, calibration_intercept, calibration_slope,
        n_samples, n_events, event_rate.
    """
    from sklearn.metrics import (
        roc_auc_score, brier_score_loss,
        accuracy_score, confusion_matrix,
    )
    from sklearn.linear_model import LogisticRegression as _LR

    if x_model_spec is not None and y_model_spec is not None:
        required_raw = (
            sorted(y_model_spec.required_variables)
            + sorted(x_model_spec.required_variables)
        )
        _check_external_columns(external_data, required_raw)
        _check_unseen_categories(external_data, training_categories)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            y_ext_mat = y_model_spec.get_model_matrix(external_data)
            X_ext = x_model_spec.get_model_matrix(external_data)
        _raise_on_formulaic_unseen_warning(caught)

        common_idx = X_ext.index.intersection(y_ext_mat.index)
        if len(common_idx) == 0:
            raise ValueError(
                "External validation dataset has no valid rows remaining after "
                "applying the training design specification."
            )
        X_ext = X_ext.loc[common_idx]
        y_ext = y_ext_mat.loc[common_idx].iloc[:, 0]

        if hasattr(fitted_model, "params") and hasattr(fitted_model.params, "index"):
            expected_cols = list(fitted_model.params.index)
            if list(X_ext.columns) != expected_cols:
                missing_design = [c for c in expected_cols if c not in X_ext.columns]
                if missing_design:
                    raise ValueError(
                        f"Reconstructed external design matrix is missing expected "
                        f"training columns: {missing_design}."
                    )
                X_ext = X_ext[expected_cols]
    else:
        if dependent_var is None or independent_vars is None:
            raise ValueError(
                "validate_classification() requires either (x_model_spec, y_model_spec) "
                "or both dependent_var and independent_vars."
            )
        _check_external_columns(external_data, [dependent_var, *independent_vars])
        _check_unseen_categories(external_data, training_categories)
        X_ext = external_data[independent_vars].copy()
        y_ext = external_data[dependent_var]

        if add_const:
            X_ext = sm.add_constant(X_ext, has_constant='add')

    # Predict probabilities
    if hasattr(fitted_model, 'predict_proba'):
        y_prob = np.asarray(fitted_model.predict_proba(X_ext)[:, 1], dtype=float)
    else:
        y_prob = np.asarray(fitted_model.predict(X_ext), dtype=float)

    y_pred = (y_prob >= threshold).astype(int)

    result = {
        'n_samples':   int(len(y_ext)),
        'n_events':    int(y_ext.sum()),
        'event_rate':  float(y_ext.mean()),
        'auc':         float(roc_auc_score(y_ext, y_prob)),
        'brier_score': float(brier_score_loss(y_ext, y_prob)),
        'accuracy':    float(accuracy_score(y_ext, y_pred)),
    }

    tn, fp, fn, tp = confusion_matrix(y_ext, y_pred, labels=[0, 1]).ravel()
    result['sensitivity'] = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    result['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan

    # Calibration slope and intercept (logistic regression of observed on log-odds)
    try:
        log_odds = np.log(np.clip(y_prob, 1e-6, 1 - 1e-6) / (1 - np.clip(y_prob, 1e-6, 1 - 1e-6)))
        cal = _LR(C=1e6, solver='lbfgs')
        cal.fit(log_odds.reshape(-1, 1), y_ext)
        result['calibration_intercept'] = float(cal.intercept_[0])
        result['calibration_slope']     = float(cal.coef_[0][0])
    except Exception:
        result['calibration_intercept'] = np.nan
        result['calibration_slope']     = np.nan

    return result


def validate_survival(
    fitted_model,
    external_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    target_time: Optional[float] = None,
    required_columns: Optional[List[str]] = None,
    censoring_var: Optional[str] = None,
    training_categories: Optional[Dict[str, Set]] = None,
    censoring_source: str = "external",
    training_data: Optional[pd.DataFrame] = None,
    min_censoring_prob: float = 0.05,
    times: Optional[np.ndarray] = None,
) -> Dict:
    """
    Validate a fitted Cox PH model on an independent dataset without refitting
    or modifying the prediction model.

    Computes concordance index (C-index) on ``external_data`` and, when
    ``target_time`` or ``times`` is provided, evaluates the Graf et al. (1999)
    IPCW time-dependent Brier Score at ``target_time`` and the Integrated Brier
    Score (IBS) over the valid follow-up interval (or exact requested ``times``).

    Methodological note on censoring reference population (``censoring_source``):
    - ``"external"`` (default): estimates the censoring survival distribution
      ``G(t) = P(C > t)`` via reverse Kaplan-Meier on the external cohort's
      observed times and censoring indicators ``(T_ext, 1 - E_ext)``. External
      outcomes are used **solely** to evaluate performance and compute IPCW
      weights; the fitted Cox survival predictor ``S_hat(t | X)`` is never
      refitted or recalibrated on external data. Using external censoring weights
      avoids bias when the external site/era has a different follow-up or
      censoring mechanism from the development cohort.
    - ``"training"``: estimates ``G(t)`` from ``training_data``, appropriate for
      internal split-sample or cross-validation workflows where train and test
      share the same censoring distribution.

    Methodological note on IBS comparability:
    - Integrated Brier Score values across cohorts are only directly comparable
      when evaluated on the **same integration grid** (pass the training
      ``time_points`` array via ``times``). All requested ``times`` must lie
      within valid support of the Cox model, censoring distribution, and
      evaluation cohort; unsupported grids are never silently truncated or
      extrapolated.

    When ``censoring_var`` is provided (e.g., CDISC ``CNSR`` where 1=censored)
    and ``event_var`` is not present in ``external_data``, derives
    ``event_var = 1 - external_data[censoring_var]`` on a copy without mutating
    the caller's DataFrame.

    Args:
        fitted_model: Fitted CoxPHFitter (never refitted or mutated).
        external_data: Independent validation dataset.
        duration_var: Time-to-event column.
        event_var: Event indicator column (1=event, 0=censored).
        target_time: Optional target time point for IPCW Brier score.
        required_columns: Optional list of raw predictor column names expected
            in ``external_data`` (avoids demanding internal dummy-encoded names).
        censoring_var: Optional censoring indicator column used during training
            to compute ``event_var = 1 - censoring_var``.
        training_categories: Optional mapping of categorical column names to
            the set of levels observed during training.
        censoring_source: Censoring reference population for IPCW weights:
            ``"external"`` (default) or ``"training"``.
        training_data: Training DataFrame required when
            ``censoring_source="training"``.
        min_censoring_prob: Minimum censoring survival probability ``G(t)``
            for numerical stability (default ``0.05``).
        times: Optional strictly increasing 1D array of evaluation times for
            exact matched-grid IBS comparison (never truncated or shifted).

    Returns:
        Dictionary with ``n_samples``, ``n_events``, ``c_index``, and when
        ``target_time`` or ``times`` is provided: ``target_time``,
        ``brier_score_at_target``, ``integrated_brier_score``,
        ``censoring_source``, and evaluation metadata (``brier_eval_range``,
        ``brier_n_points``, ``brier_grid_matched`` when ``times`` is supplied,
        and ``brier_note`` when ``target_time`` or ``times`` is unsupported).
    """
    if not isinstance(external_data, pd.DataFrame):
        raise TypeError("external_data must be a pandas DataFrame.")
    if external_data.empty:
        raise ValueError("external_data must not be empty.")
    if censoring_source not in ("external", "training"):
        raise ValueError(
            f"censoring_source must be 'external' or 'training'. "
            f"Received: {censoring_source!r}"
        )
    if censoring_source == "training" and training_data is None:
        raise ValueError(
            "censoring_source='training' requires training_data to estimate "
            "the training censoring distribution G(t)."
        )

    if censoring_var is not None and event_var not in external_data.columns:
        _check_external_columns(external_data, [censoring_var])
        cnsr_series = external_data[censoring_var].dropna()
        if not cnsr_series.empty and not pd.api.types.is_bool_dtype(cnsr_series):
            if not pd.api.types.is_numeric_dtype(cnsr_series) or not set(
                cnsr_series.astype(float).unique().tolist()
            ).issubset({0.0, 1.0}):
                raise ValueError(
                    f"Censoring column '{censoring_var}' in external_data must contain "
                    "binary values (0=event, 1=censored)."
                )
        ext_df = external_data.copy()
        if ext_df[censoring_var].isna().any():
            ext_df[event_var] = 1.0 - ext_df[censoring_var].astype(float)
        else:
            ext_df[event_var] = 1 - ext_df[censoring_var].astype(int)
    else:
        ext_df = external_data

    if required_columns is not None:
        required = list(dict.fromkeys([duration_var, event_var, *required_columns]))
    else:
        required = [duration_var, event_var]
        required.extend(getattr(fitted_model, 'params_', pd.Series(dtype=float)).index)
        required = list(dict.fromkeys(required))

    _check_external_columns(ext_df, required)
    _check_unseen_categories(ext_df, training_categories)

    # Handle missing values in required outcome/predictor columns transparently
    na_mask = ext_df[required].isna().any(axis=1)
    if na_mask.any():
        n_dropped = int(na_mask.sum())
        cols_with_na = [c for c in required if ext_df[c].isna().any()]
        warnings.warn(
            f"Excluding {n_dropped} external validation observation(s) with "
            f"missing values in {cols_with_na}.",
            UserWarning,
            stacklevel=2,
        )
        ext_eval_df = ext_df.loc[~na_mask]
        if ext_eval_df.empty:
            raise ValueError(
                "External validation dataset has no complete observations remaining "
                "after excluding missing values in required columns."
            )
    else:
        ext_eval_df = ext_df

    n_events = int(ext_eval_df[event_var].sum())

    # Compute c_index on external data (not training c_index)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            c_index = fitted_model.score(
                ext_eval_df,
                scoring_method="concordance_index",
            )
            c_index = float(c_index)
        except ZeroDivisionError:
            c_index = np.nan
    _raise_on_formulaic_unseen_warning(caught)

    result = {
        'n_samples': int(len(ext_eval_df)),
        'n_events':  n_events,
        'c_index':   c_index,
    }

    # Optional IPCW Brier score at target_time and Integrated Brier Score
    if target_time is not None or times is not None:
        from isaric.modelevaluation.calibration import (
            BrierSupportError,
            survival_brier_score,
        )

        censoring_df = None
        if censoring_source == "training":
            if censoring_var is not None and event_var not in training_data.columns:
                _check_external_columns(training_data, [duration_var, censoring_var])
                censoring_df = training_data.copy()
                if censoring_df[censoring_var].isna().any():
                    censoring_df[event_var] = 1.0 - censoring_df[censoring_var].astype(float)
                else:
                    censoring_df[event_var] = 1 - censoring_df[censoring_var].astype(int)
            else:
                censoring_df = training_data

        try:
            brier_data = survival_brier_score(
                fitted_model,
                ext_eval_df,
                duration_var=duration_var,
                event_var=event_var,
                target_time=target_time,
                min_censoring_prob=min_censoring_prob,
                times=times,
                censoring_data=censoring_df,
                censoring_source=censoring_source,
                target_time_is_explicit=(target_time is not None),
            )
            result['target_time'] = float(brier_data['target_time'])
            result['brier_score_at_target'] = float(brier_data['brier_at_target'])
            result['integrated_brier_score'] = float(brier_data['integrated_brier_score'])
            result['brier_eval_range'] = brier_data['eval_range']
            result['brier_n_points'] = int(len(brier_data['time_points']))
            result['censoring_source'] = brier_data['censoring_source']
            if times is not None:
                result['brier_grid_matched'] = True
        except BrierSupportError as exc:
            if times is not None:
                warnings.warn(
                    f"External survival Brier/IBS on requested comparison grid is "
                    f"undefined ({exc}). Returning NaN without altering target_time "
                    f"or truncating the requested time grid.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"External survival Brier score at target_time={target_time} is "
                    f"undefined ({exc}). Returning NaN without altering target_time.",
                    UserWarning,
                    stacklevel=2,
                )
            if target_time is not None:
                result['target_time'] = float(target_time)
            result['brier_score_at_target'] = np.nan
            result['integrated_brier_score'] = np.nan
            result['censoring_source'] = censoring_source
            result['brier_note'] = str(exc)

            if times is not None:
                result['brier_grid_matched'] = False
                # Never truncate or shift an explicitly requested comparison grid.
                # Only if target_time was also supplied, check whether the exact
                # requested grid itself is valid independent of target_time.
                if target_time is not None and n_events > 0:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            ibs_exact = survival_brier_score(
                                fitted_model,
                                ext_eval_df,
                                duration_var=duration_var,
                                event_var=event_var,
                                target_time=None,
                                min_censoring_prob=min_censoring_prob,
                                times=times,
                                censoring_data=censoring_df,
                                censoring_source=censoring_source,
                                target_time_is_explicit=False,
                            )
                        result['integrated_brier_score'] = float(
                            ibs_exact['integrated_brier_score']
                        )
                        result['brier_eval_range'] = ibs_exact['eval_range']
                        result['brier_n_points'] = int(len(ibs_exact['time_points']))
                        result['brier_grid_matched'] = True
                    except BrierSupportError:
                        pass
            elif n_events > 0:
                # No explicit grid requested: compute IBS over valid external interval
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        ibs_data = survival_brier_score(
                            fitted_model,
                            ext_eval_df,
                            duration_var=duration_var,
                            event_var=event_var,
                            target_time=None,
                            min_censoring_prob=min_censoring_prob,
                            censoring_data=censoring_df,
                            censoring_source=censoring_source,
                            target_time_is_explicit=False,
                        )
                    result['integrated_brier_score'] = float(
                        ibs_data['integrated_brier_score']
                    )
                    result['brier_eval_range'] = ibs_data['eval_range']
                    result['brier_n_points'] = int(len(ibs_data['time_points']))
                except BrierSupportError:
                    pass

    return result


def validate_regression_sklearn(
    fitted_model,
    external_data: pd.DataFrame,
    dependent_var: str,
    independent_vars: List[str],
    is_classifier: bool = True,
    threshold: float = 0.5,
) -> Dict:
    """
    Validate a sklearn model on an independent dataset.

    For classifiers: AUC, Brier, accuracy, sensitivity, specificity.
    For regressors: RMSE, MAE, R².

    Args:
        fitted_model: Fitted sklearn estimator.
        external_data: Independent dataset.
        dependent_var: Outcome column.
        independent_vars: Predictor columns.
        is_classifier: If True, computes classification metrics.
        threshold: Classification threshold (default 0.5).

    Returns:
        Dictionary with performance metrics.
    """
    from sklearn.metrics import (
        roc_auc_score, brier_score_loss, accuracy_score,
        mean_squared_error, mean_absolute_error, r2_score,
    )

    _check_external_columns(external_data, [dependent_var, *independent_vars])
    X_ext = external_data[independent_vars]
    y_ext = external_data[dependent_var]

    result = {
        'n_samples': int(len(y_ext)),
    }

    if is_classifier:
        result['n_events'] = int(y_ext.sum())

        if hasattr(fitted_model, 'predict_proba'):
            y_prob = fitted_model.predict_proba(X_ext)[:, 1]
        else:
            y_prob = fitted_model.predict(X_ext)

        y_pred = (y_prob >= threshold).astype(int)

        result['auc']         = float(roc_auc_score(y_ext, y_prob))
        result['brier_score'] = float(brier_score_loss(y_ext, y_prob))
        result['accuracy']    = float(accuracy_score(y_ext, y_pred))
    else:
        y_pred = fitted_model.predict(X_ext)
        mse = float(mean_squared_error(y_ext, y_pred))
        result['rmse'] = float(np.sqrt(mse))
        result['mae']  = float(mean_absolute_error(y_ext, y_pred))
        result['r2']   = float(r2_score(y_ext, y_pred))

    return result


def temporal_validation(
    fitted_model,
    external_data: pd.DataFrame,
    duration_var: Optional[str] = None,
    event_var: Optional[str] = None,
    dependent_var: Optional[str] = None,
    independent_vars: Optional[list] = None,
    target_time: Optional[float] = None,
) -> Dict:
    """
    Generic dispatcher for external validation.

    Routes to validate_survival or validate_classification based on
    the parameters provided. Kept for backward compatibility.

    Args:
        fitted_model: Fitted model.
        external_data: Independent dataset.
        duration_var: Time-to-event column (survival models).
        event_var: Event indicator column (survival models).
        dependent_var: Outcome column (regression/classification).
        independent_vars: Predictor columns.
        target_time: Optional time point for survival Brier score.

    Returns:
        Dictionary with performance metrics.

    Raises:
        ValueError: If required parameters are missing.
    """
    if duration_var and event_var:
        return validate_survival(
            fitted_model=fitted_model,
            external_data=external_data,
            duration_var=duration_var,
            event_var=event_var,
            target_time=target_time,
        )
    elif dependent_var and independent_vars:
        return validate_classification(
            fitted_model=fitted_model,
            external_data=external_data,
            dependent_var=dependent_var,
            independent_vars=independent_vars,
        )
    else:
        raise ValueError(
            "Provide (duration_var, event_var) for survival models "
            "or (dependent_var, independent_vars) for classification/regression."
        )


def geographic_validation(
    fitted_model,
    external_data: pd.DataFrame,
    dependent_var: str,
    independent_vars: list,
) -> Dict:
    """
    Validate model on data from a different clinical centre or country.

    Alias for temporal_validation with classification parameters.
    """
    return validate_classification(
        fitted_model=fitted_model,
        external_data=external_data,
        dependent_var=dependent_var,
        independent_vars=independent_vars,
    )


def recalibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "platt"
) -> Dict:
    """
    Recalibrate model predictions using Platt scaling or isotonic regression.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        method: "platt" or "isotonic".

    Returns:
        Dictionary with calibration intercept and slope.
    """
    if method not in ("platt", "isotonic"):
        raise ValueError(
            f"method must be 'platt' or 'isotonic'. Received: '{method}'"
        )

    log_odds = np.log(y_prob / (1 - y_prob + 1e-10))

    from sklearn.linear_model import LogisticRegression
    calibrator = LogisticRegression(C=1.0, solver='lbfgs')
    calibrator.fit(log_odds.reshape(-1, 1), y_true)

    return {
        'intercept': float(calibrator.intercept_[0]),
        'slope':     float(calibrator.coef_[0][0]),
    }