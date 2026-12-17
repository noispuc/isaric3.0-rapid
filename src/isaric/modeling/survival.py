"""
Survival analysis for the RAPID methodology.

This module provides the unified Survival pipeline (Cox PH + Kaplan-Meier)
and supporting helper functions.

Functions (Configuration):
- create_survival_model:    Configure a Cox PH model (not fitted).
- create_kaplan_meier_model: Configure a Kaplan-Meier model (not fitted).

Subclasses (Pipeline):
- Survival: Unified pipeline — Cox PH + Kaplan-Meier + optional Log-rank.

Helper Functions:
- _prepare_model_data: Prepare data for CoxPHFitter.
- _build_result_df:    Build Hazard Ratios DataFrame from fitted Cox model.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from lifelines import CoxPHFitter, KaplanMeierFitter
from isaric.rapid import RAPID


# ============================================================================
# PUBLIC FUNCTIONS (CONFIGURATION)
# ============================================================================

def create_survival_model(
    data: pd.DataFrame,
    duration_var: str = "AVAL",
    event_var: Optional[str] = None,
    censoring_var: Optional[str] = None,
    independent_vars: Optional[List[str]] = None,
    formula: Optional[str] = None,
    avalu_var: str = "AVALU",
    penalizer: float = 0.1,
    target_time: Optional[float] = None
) -> Tuple[CoxPHFitter, pd.DataFrame, str, Optional[str], str, float]:
    """
    Configure a Cox Proportional Hazards model (not fitted).

    Supports CDISC ADTTE conventions.

    Args:
        data: Input DataFrame.
        duration_var: Time-to-event column (default "AVAL").
        event_var: Column with 1 for an observed event and 0 for censoring.
            If both inputs are given, event_var takes precedence.
        censoring_var: Alternative column with 1 for censoring and 0 for an
            observed event (for example, binary CDISC CNSR). When event_var
            is omitted, RAPID computes the internal event indicator as
            1 minus the values in censoring_var.
        independent_vars: Covariate columns for Cox.
        formula: Patsy formula for Cox. If None, built from independent_vars.
        avalu_var: Time unit column (default "AVALU").
        penalizer: Ridge penalizer for CoxPHFitter (default 0.1).
        target_time: Time point for time-dependent metrics. If None,
            uses median of duration_var.

    Returns:
        Tuple of (model, model_data, time_unit, formula, event_var,
        target_time).
    """
    if penalizer < 0:
        raise ValueError(
            f"penalizer must be non-negative. Received: {penalizer}"
        )

    # Resolve event_var / censoring_var (supports CDISC CNSR default & binary validation)
    data, event_var, _ = _resolve_event_or_censoring_var(
        data, event_var=event_var, censoring_var=censoring_var
    )

    if duration_var is None:
        duration_var = "AVAL"

    # Build formula if not provided
    if formula is None and independent_vars:
        formula = ' + '.join(independent_vars)

    # Extract time unit
    time_unit = "Time"
    if avalu_var and avalu_var in data.columns:
        units = data[avalu_var].dropna().unique()
        if len(units) > 0:
            time_unit = str(units[0])

    # Prepare model_data
    if formula is not None:
        required_cols = [duration_var, event_var]
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
        model_data = data.dropna(subset=required_cols).copy()
    else:
        model_data = _prepare_model_data(
            data, duration_var, event_var, independent_vars or []
        )

    # Derive target_time from median if not provided
    if target_time is None:
        target_time = float(model_data[duration_var].median())

    model = CoxPHFitter(penalizer=penalizer)

    return model, model_data, time_unit, formula, event_var, target_time


def create_kaplan_meier_model(
    data: pd.DataFrame,
    duration_var: str = "AVAL",
    event_var: Optional[str] = None,
    censoring_var: Optional[str] = None,
    avalu_var: str = "AVALU"
) -> Tuple[KaplanMeierFitter, pd.DataFrame, str, str]:
    """
    Configure a Kaplan-Meier model (not fitted).

    Supports CDISC ADTTE conventions.

    Args:
        data: Input DataFrame.
        duration_var: Time-to-event column (default "AVAL").
        event_var: Column with 1 for an observed event and 0 for censoring.
            If both inputs are given, event_var takes precedence.
        censoring_var: Alternative column with 1 for censoring and 0 for an
            observed event (for example, binary CDISC CNSR). When event_var
            is omitted, RAPID computes the internal event indicator as
            1 minus the values in censoring_var.
        avalu_var: Time unit column (default "AVALU").

    Returns:
        Tuple of (model, model_data, time_unit, event_var).
    """
    data, event_var, _ = _resolve_event_or_censoring_var(
        data, event_var=event_var, censoring_var=censoring_var
    )
    if duration_var is None:
        duration_var = "AVAL"
    for col in [duration_var, event_var]:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    time_unit = "Time"
    if avalu_var and avalu_var in data.columns:
        units = data[avalu_var].dropna().unique()
        if len(units) > 0:
            time_unit = str(units[0])

    model_data = data[[duration_var, event_var]].dropna().copy()
    model = KaplanMeierFitter()

    return model, model_data, time_unit, event_var


# ============================================================================
# PRIVATE HELPERS
# ============================================================================

def _check_event_column(data: pd.DataFrame, event_var: Optional[str]) -> None:
    if event_var not in data.columns:
        raise ValueError(
            f"Event column '{event_var}' (event_var) not found. "
            "Provide event_var (1=event) or omit it and pass a binary "
            "censoring_var (1=censored, e.g. 'CNSR'). RAPID converts censoring_var with 1 - value."
        )


def _validate_binary_censoring(data: pd.DataFrame, censoring_var: str) -> None:
    """Validate that censoring_var contains only binary 0/1 indicators (ignoring NaN)."""
    series = data[censoring_var].dropna()
    if series.empty:
        return
    if pd.api.types.is_bool_dtype(series):
        return
    if not pd.api.types.is_numeric_dtype(series):
        bad_vals = sorted(series.unique().tolist(), key=str)
        raise ValueError(
            f"Censoring column '{censoring_var}' must contain binary values "
            f"(0=event, 1=censored). Found non-numeric values: {bad_vals}."
        )
    unique_vals = set(series.astype(float).unique().tolist())
    if not unique_vals.issubset({0.0, 1.0}):
        bad_vals = sorted(unique_vals - {0.0, 1.0})
        raise ValueError(
            f"Censoring column '{censoring_var}' must contain binary values "
            f"(0=event, 1=censored). Found unexpected values: {bad_vals}."
        )


def _resolve_event_or_censoring_var(
    data: pd.DataFrame,
    event_var: Optional[str],
    censoring_var: Optional[str],
) -> Tuple[pd.DataFrame, str, Optional[str]]:
    """
    Resolve event_var / censoring_var with safe CDISC CNSR defaults.

    - If neither is supplied and only 'CNSR' exists, uses censoring_var='CNSR'.
    - If neither is supplied and only 'event' exists, uses event_var='event'.
    - If neither is supplied and both 'CNSR' and 'event' exist, raises ValueError.
    - If event_var='CNSR' is explicitly supplied, warns about CDISC censoring polarity
      without overriding the user's explicit argument.
    - When censoring_var is used (explicitly or via 'CNSR' default), validates binary
      0/1 values and computes internal '_event_computed = 1 - censoring_var'.
    """
    import warnings

    if event_var is None and censoring_var is None:
        has_cnsr = "CNSR" in data.columns
        has_event = "event" in data.columns
        if has_cnsr and has_event:
            raise ValueError(
                "Both 'CNSR' and 'event' columns exist in DataFrame and neither "
                "censoring_var nor event_var was specified. Pass "
                "censoring_var='CNSR' (1=censored) or event_var='event' (1=event) explicitly."
            )
        if has_cnsr:
            censoring_var = "CNSR"
        else:
            event_var = "event"

    if event_var == "CNSR":
        warnings.warn(
            "event_var='CNSR' was explicitly provided. In CDISC ADTTE conventions, "
            "'CNSR' encodes 1=censored and 0=event; pass censoring_var='CNSR' instead "
            "unless your column has already been inverted to 1=event.",
            UserWarning,
            stacklevel=3,
        )

    if censoring_var is not None and event_var is None:
        if censoring_var not in data.columns:
            raise ValueError(
                f"Censoring column '{censoring_var}' (censoring_var) not found. "
                "Provide a binary censoring_var (1=censored) or pass "
                "event_var (1=event). RAPID converts censoring_var with 1 - value."
            )
        _validate_binary_censoring(data, censoring_var)
        event_col = "_event_computed"
        data = data.copy()
        if data[censoring_var].isna().any():
            data[event_col] = 1.0 - data[censoring_var].astype(float)
        else:
            data[event_col] = 1 - data[censoring_var].astype(int)
        return data, event_col, censoring_var

    _check_event_column(data, event_var)
    return data, event_var, None


def _prepare_model_data(
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    independent_vars: List[str],
    formula: Optional[str] = None
) -> pd.DataFrame:
    """Prepare model data for CoxPHFitter."""
    if formula:
        required_cols = [duration_var, event_var]
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
        return data.dropna(subset=required_cols).copy()

    required_cols = [duration_var, event_var] + independent_vars
    for col in required_cols:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    return data[required_cols].dropna().copy()


def _build_result_df(
    fitted_model: CoxPHFitter,
    labels: Optional[Dict[str, str]] = None
) -> pd.DataFrame:
    """
    Build Cox PH parameter table from fitted lifelines CoxPHFitter.summary.

    Retains numeric values (log-hazard Coefficient, HazardRatio, std_error,
    z_value, lifelines' exact 95% HR confidence limits, and numeric p-value);
    display formatting is applied at presentation time in summary() and PDF reports.
    """
    summary = fitted_model.summary.copy()

    result_df = pd.DataFrame({
        'Variable':    summary.index.astype(str),
        'Coefficient': summary['coef'].astype(float).values,
        'HazardRatio': summary['exp(coef)'].astype(float).values,
        'std_error':   summary['se(coef)'].astype(float).values,
        'z_value':     summary['z'].astype(float).values,
        'LowerCI':     summary['exp(coef) lower 95%'].astype(float).values,
        'UpperCI':     summary['exp(coef) upper 95%'].astype(float).values,
        'p-value':     summary['p'].astype(float).values,
    })

    if labels:
        result_df['Variable'] = (
            result_df['Variable'].map(labels).fillna(result_df['Variable'])
        )

    return result_df


def _compute_cox_martingale_and_deviance(
    fitted_model: CoxPHFitter,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
) -> pd.DataFrame:
    """
    Compute Martingale and Deviance residuals aligned to model_data.index.

    Uses lifelines' exact mathematical definitions:
        cox_snell_i  = H_0(T_i) * exp(X_i beta)
        martingale_i = E_i - cox_snell_i
        deviance_i   = sign(martingale_i) * sqrt(-2 * (martingale_i + E_i * log(cox_snell_i)))

    Computed via fitted_model.predict_partial_hazard(model_data) and
    baseline_cumulative_hazard_ so it works identically for both numerical and
    formula/categorical Cox models (avoiding lifelines 0.30.3's double
    formula-transform bug in compute_residuals(..., 'martingale'/'deviance'))
    while preserving exact observation-to-residual row alignment.
    """
    T = model_data[duration_var].to_numpy(dtype=float)
    E = model_data[event_var].to_numpy(dtype=float)
    partial_hazard = np.asarray(
        fitted_model.predict_partial_hazard(model_data), dtype=float
    ).ravel()

    base_cumhaz = fitted_model.baseline_cumulative_hazard_
    strata = getattr(fitted_model, 'strata', None)
    if not strata:
        h0_times = base_cumhaz.index.to_numpy(dtype=float)
        h0_vals = base_cumhaz.iloc[:, 0].to_numpy(dtype=float)
        idx = np.searchsorted(h0_times, T, side='right') - 1
        baseline_at_t = np.where(
            idx >= 0,
            h0_vals[np.clip(idx, 0, max(len(h0_vals) - 1, 0))],
            0.0,
        )
    else:
        baseline_at_t = np.zeros(len(model_data), dtype=float)
        strata_cols = list(strata) if isinstance(strata, (list, tuple)) else [strata]
        h0_times = base_cumhaz.index.to_numpy(dtype=float)
        for key, grp_idx in model_data.groupby(strata_cols).groups.items():
            pos = model_data.index.get_indexer(grp_idx)
            h0_vals = base_cumhaz[key].to_numpy(dtype=float)
            idx = np.searchsorted(h0_times, T[pos], side='right') - 1
            baseline_at_t[pos] = np.where(
                idx >= 0,
                h0_vals[np.clip(idx, 0, max(len(h0_vals) - 1, 0))],
                0.0,
            )

    cox_snell = partial_hazard * baseline_at_t
    martingale = E - cox_snell

    safe_cs = np.where(cox_snell > 0.0, cox_snell, 1.0)
    log_term = np.where(cox_snell <= 0.0, 0.0, E * np.log(safe_cs))
    deviance_arg = np.maximum(-2.0 * (martingale + log_term), 0.0)
    deviance = np.sign(martingale) * np.sqrt(deviance_arg)

    return pd.DataFrame(
        {
            duration_var: T,
            event_var: E,
            'martingale': martingale,
            'deviance': deviance,
        },
        index=model_data.index,
    )


def _compute_cox_snell_residuals(
    fitted_model: CoxPHFitter,
    model_data: pd.DataFrame,
    duration_var: str,
    event_var: str,
) -> pd.DataFrame:
    """
    Compute Cox-Snell residuals aligned to ``model_data.index``:

        cox_snell_i = H_0(T_i) * exp(X_i beta)

    Uses ``fitted_model.predict_partial_hazard(model_data)`` and
    ``fitted_model.baseline_cumulative_hazard_`` so numerical, formula-based,
    categorical, and stratified Cox models preserve exact observation alignment
    without mutating the fitted model.

    Raises:
        ValueError: If ``model_data.index`` contains duplicate observation labels.
    """
    if not model_data.index.is_unique:
        raise ValueError(
            "Cox-Snell residual calculation requires unique observation indices "
            "or subject identifiers to preserve exact observation-level residual "
            "attribution. Prepare the input DataFrame with unique row indices "
            "before fitting the model (for example, via data.reset_index(drop=True) "
            "when appropriate)."
        )

    T = model_data[duration_var].to_numpy(dtype=float)
    E = model_data[event_var].to_numpy(dtype=float)

    ph_raw = fitted_model.predict_partial_hazard(model_data)
    if isinstance(ph_raw, (pd.Series, pd.DataFrame)):
        if not ph_raw.index.is_unique:
            raise ValueError(
                "Partial hazard predictions returned duplicate observation indices; "
                "unique row indices are required for Cox-Snell residual alignment."
            )
        ph_raw = ph_raw.reindex(model_data.index)
    partial_hazard = np.asarray(ph_raw, dtype=float).ravel()

    base_cumhaz = fitted_model.baseline_cumulative_hazard_
    strata = getattr(fitted_model, 'strata', None)
    if not strata:
        h0_times = base_cumhaz.index.to_numpy(dtype=float)
        h0_vals = base_cumhaz.iloc[:, 0].to_numpy(dtype=float)
        valid_t = np.isfinite(T)
        if len(h0_vals) == 0:
            baseline_at_t = np.where(valid_t, 0.0, np.nan)
        else:
            idx = np.searchsorted(h0_times, np.where(valid_t, T, 0.0), side='right') - 1
            baseline_at_t = np.where(
                valid_t,
                np.where(idx >= 0, h0_vals[np.clip(idx, 0, len(h0_vals) - 1)], 0.0),
                np.nan,
            )
    else:
        baseline_at_t = np.full(len(model_data), np.nan, dtype=float)
        strata_cols = list(strata) if isinstance(strata, (list, tuple)) else [strata]
        h0_times = base_cumhaz.index.to_numpy(dtype=float)
        for key, grp_idx in model_data.groupby(strata_cols).groups.items():
            pos = model_data.index.get_indexer(grp_idx)
            h0_vals = base_cumhaz[key].to_numpy(dtype=float)
            t_grp = T[pos]
            valid_t = np.isfinite(t_grp)
            if len(h0_vals) == 0:
                baseline_at_t[pos] = np.where(valid_t, 0.0, np.nan)
            else:
                idx = np.searchsorted(h0_times, np.where(valid_t, t_grp, 0.0), side='right') - 1
                baseline_at_t[pos] = np.where(
                    valid_t,
                    np.where(idx >= 0, h0_vals[np.clip(idx, 0, len(h0_vals) - 1)], 0.0),
                    np.nan,
                )

    cox_snell = partial_hazard * baseline_at_t

    return pd.DataFrame(
        {
            duration_var: T,
            event_var: E,
            'cox_snell': cox_snell,
        },
        index=model_data.index,
    )


def _compute_dfbeta_residuals(
    fitted_model: CoxPHFitter,
    model_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-covariate ``delta_beta`` (dfbeta) influence residuals via
    ``CoxPHFitter.compute_residuals(..., kind="delta_beta")``, preserving
    observation indices and fitted covariate names without mutating the model.

    Raises:
        ValueError: If ``model_data.index`` contains duplicate observation labels.
    """
    if not model_data.index.is_unique:
        raise ValueError(
            "dfbeta residual calculation requires unique observation indices "
            "or subject identifiers to preserve exact observation-level residual "
            "attribution. Prepare the input DataFrame with unique row indices "
            "before fitting the model (for example, via data.reset_index(drop=True) "
            "when appropriate)."
        )

    raw = fitted_model.compute_residuals(model_data, kind="delta_beta")
    if not raw.index.is_unique:
        raise ValueError(
            "dfbeta residuals returned duplicate observation indices; unique row "
            "indices are required to preserve observation-level residual attribution."
        )
    aligned_idx = model_data.index[model_data.index.isin(raw.index)]
    return raw.loc[aligned_idx].copy()


# ============================================================================
# UNIFIED SURVIVAL PIPELINE
# ============================================================================

class Survival(RAPID):
    """
    Unified survival analysis pipeline — Cox PH + Kaplan-Meier.

    Runs both Cox Proportional Hazards and Kaplan-Meier in a single
    pipeline. Optionally runs Log-rank test when group_var is provided.

    Cox is the primary model — fitted_model points to the fitted
    CoxPHFitter. KM is secondary — km_model stores the fitted
    KaplanMeierFitter.

    Usage:
        model = RAPID.create(data, model='survival',
                             duration_var='AVAL',
                             event_var='event',
                             independent_vars=['age', 'sex'])
        model.fit(cross_validation=True, assumptions=True)
        model.summary(plots=['forest_plot', 'survival_curve'])
    """

    _default_assumptions: bool = True

    def __init__(
        self,
        cox_model: CoxPHFitter,
        km_model_config: KaplanMeierFitter,
        model_data: pd.DataFrame,
        duration_var: str,
        event_var: str,
        independent_vars: List[str],
        labels: Optional[Dict[str, str]] = None,
        time_unit: str = "Time",
        formula: Optional[str] = None,
        target_time: Optional[float] = None,
        group_var: Optional[str] = None,
        censoring_var: Optional[str] = None,
        training_categories: Optional[Dict[str, set]] = None,
        target_time_explicit: bool = False,
        **kwargs
    ):
        # Cox (primary)
        self._model         = cox_model
        # KM config (secondary)
        self._km_model_config = km_model_config

        self.model_data       = model_data
        self.duration_var     = duration_var
        self.event_var        = event_var
        self.censoring_var    = censoring_var
        self.independent_vars = independent_vars
        self.labels           = labels
        self.time_unit        = time_unit
        self.formula          = formula
        self.target_time      = target_time
        self._target_time_explicit = bool(target_time_explicit)
        self._effective_target_time = target_time
        self._brier_results   = None
        self._brier_cache_key = None
        self.group_var        = group_var
        self._training_categories = training_categories or {}

        self.model_type = "survival"

        # Data matrices — X includes covariates for Cox
        covariate_cols = [
            c for c in (independent_vars or [])
            if c in model_data.columns
        ]
        self.X = (
            model_data[[duration_var] + covariate_cols]
            if covariate_cols
            else model_data[[duration_var]]
        )
        self.y = model_data[event_var]

        # Results
        self.fitted_model    = None   # Cox (primary)
        self.km_model        = None   # KM (secondary)
        self.result_df       = None   # Cox HRs
        self.km_result_df    = None   # KM summary
        self.metrics         = None
        self.plots_map       = {}
        self.logrank_results = None

        self._setup_plots_map()
        super().__init__()

    @property
    def _summary_default_plots(self) -> Tuple[str, ...]:
        """Default Kaplan-Meier plot displayed by summary() when plots is None."""
        if (
            self.group_var
            and "compare_survival_curves" in self.plots_map
            and self.group_var in self.model_data.columns
            and (self.fitted_model is None or bool(getattr(self, "km_by_group", None)))
        ):
            return ("compare_survival_curves",)
        return ("survival_curve",)

    @property
    def _report_default_plots(self) -> Tuple[str, ...]:
        """Default Kaplan-Meier plot exported by report() when summary() was not called."""
        return self._summary_default_plots

    # ======================================================================
    # PLOTS MAP
    # ======================================================================

    def _setup_plots_map(self):
        """Configure available plots for unified Survival pipeline."""
        self.plots_map = {
            "forest_plot":          self._forest_plot,
            "survival_curve":       self._survival_curve,
            "schoenfeld_residuals": self._schoenfeld_residuals,
            "martingale_residuals": self._martingale_residuals,
            "deviance_residuals":   self._deviance_residuals,
            "log_minus_log":        self._log_minus_log,
            "cox_snell_residuals":  self._cox_snell_residuals,
            "dfbeta":               self._dfbeta,
            "brier_score":          self._brier_score,
            "roc_time_dependent":   self._roc_time_dependent,
            "calibration_plot":     self._calibration_plot,
        }
        if self.group_var:
            self.plots_map["compare_survival_curves"] = \
                self._compare_survival_curves

    # ======================================================================
    # CREATE
    # ======================================================================

    @classmethod
    def create(
        cls,
        data: pd.DataFrame,
        model: str = "survival",
        duration_var: str = "AVAL",
        event_var: Optional[str] = None,
        censoring_var: Optional[str] = None,
        independent_vars: Optional[List[str]] = None,
        formula: Optional[str] = None,
        avalu_var: str = "AVALU",
        penalizer: float = 0.1,
        target_time: Optional[float] = None,
        labels: Optional[Dict[str, str]] = None,
        group_var: Optional[str] = None,
        **params
    ) -> "Survival":
        """
        Create unified Survival pipeline (Cox PH + Kaplan-Meier).

        Args:
            data: Input DataFrame in ARC format.
            model: Must be "survival".
            duration_var: Time-to-event column (default "AVAL").
            event_var: Column with 1 for an observed event and 0 for censoring.
                If both inputs are given, event_var takes precedence.
            censoring_var: Alternative column with 1 for censoring and 0 for an
                observed event (for example, binary CDISC CNSR). When event_var
                is omitted, RAPID computes the internal event indicator as
                1 minus the values in censoring_var.
            independent_vars: Covariate columns for Cox PH model.
            formula: Patsy formula for Cox. If None, built from
                independent_vars.
            avalu_var: Time unit column (CDISC ADTTE, default "AVALU").
            penalizer: Ridge penalizer for CoxPHFitter (default 0.1).
            target_time: Time point for time-dependent metrics. If None,
                uses median of duration_var.
            labels: Optional display labels for variable names.
            group_var: Optional grouping variable for KM group comparison
                and Log-rank test.

        Returns:
            Configured Survival instance ready for fit().
        """
        cox_model, model_data, time_unit, formula_used, event_var_used, \
            target_time_used = create_survival_model(
                data=data,
                duration_var=duration_var,
                event_var=event_var,
                censoring_var=censoring_var,
                independent_vars=independent_vars,
                formula=formula,
                avalu_var=avalu_var,
                penalizer=penalizer,
                target_time=target_time,
            )

        km_model_config = KaplanMeierFitter()

        # Record effective censoring_var (explicit or auto-resolved 'CNSR')
        if censoring_var is not None and event_var is None:
            censoring_var_used = censoring_var
        elif (
            event_var is None
            and censoring_var is None
            and event_var_used == "_event_computed"
            and "CNSR" in data.columns
        ):
            censoring_var_used = "CNSR"
        else:
            censoring_var_used = None

        # Record observed training categories for categorical predictors
        raw_predictors = list(independent_vars or [])
        if not raw_predictors and formula_used:
            from formulaic import Formula
            raw_predictors = sorted(Formula(formula_used).required_variables)
        training_categories = {}
        for col in raw_predictors:
            if col in model_data.columns:
                dtype = model_data[col].dtype
                if (
                    dtype == "object"
                    or isinstance(dtype, pd.CategoricalDtype)
                    or pd.api.types.is_string_dtype(dtype)
                ):
                    training_categories[col] = set(
                        model_data[col].dropna().unique().tolist()
                    )

        return cls(
            cox_model=cox_model,
            km_model_config=km_model_config,
            model_data=model_data,
            duration_var=duration_var or "AVAL",
            event_var=event_var_used,
            independent_vars=independent_vars or [],
            labels=labels,
            time_unit=time_unit,
            formula=formula_used,
            target_time=target_time_used,
            group_var=group_var,
            censoring_var=censoring_var_used,
            training_categories=training_categories,
            target_time_explicit=(target_time is not None),
        )

    # ======================================================================
    # PRIVATE METHODS (CALLED BY fit() AND validation())
    # ======================================================================

    def _train_model(
        self,
        grid_search=False,
        param_grid=None,
        selection_metric="auto"
    ):
        """
        Train Cox PH (primary) and Kaplan-Meier (secondary).

        Optionally runs Log-rank test if group_var was provided.

        Returns:
            Fitted CoxPHFitter (primary fitted_model).
        """
        # ── 1. Fit Cox (primary) ──────────────────────────────────────────
        if self.formula is not None:
            cox_fitted = self._model.fit(
                self.model_data,
                duration_col=self.duration_var,
                formula=self.formula,
                event_col=self.event_var,
            )
        else:
            cox_fitted = self._model.fit(
                self.model_data,
                duration_col=self.duration_var,
                event_col=self.event_var,
            )

        # ── 2. Fit KM overall (secondary) ─────────────────────────────────
        km_fitted = KaplanMeierFitter()
        km_fitted.fit(
            self.model_data[self.duration_var],
            event_observed=self.model_data[self.event_var],
            label="Overall",
        )
        self.km_model = km_fitted

        # ── 3. Auto-detect group_var when not provided ────────────────────
        if self.group_var is None and self.independent_vars:
            for var in self.independent_vars:
                if var in self.model_data.columns:
                    col = self.model_data[var]
                    if (col.dtype == 'object'
                            or str(col.dtype) == 'category'
                            or col.nunique() <= 10):
                        self.group_var = var
                        import warnings
                        warnings.warn(
                            f"[Survival] Auto-detected group_var='{var}' "
                            f"(first categorical covariate in independent_vars). "
                            f"Pass group_var='{var}' to suppress this warning "
                            f"or group_var=None explicitly to disable grouping.",
                            UserWarning,
                            stacklevel=3,
                        )
                        # Register grouped KM plot now that group_var is known
                        self.plots_map["compare_survival_curves"] = \
                            self._compare_survival_curves
                        break

        # ── 4. KM by group (if group_var available) ───────────────────────
        if self.group_var and self.group_var in self.model_data.columns:
            self.km_by_group = {}
            for grp, grp_df in self.model_data.groupby(self.group_var):
                km_grp = KaplanMeierFitter()
                km_grp.fit(
                    grp_df[self.duration_var],
                    event_observed=grp_df[self.event_var],
                    label=str(grp),
                )
                self.km_by_group[str(grp)] = km_grp

        # ── 4. Log-rank test (optional) ───────────────────────────────────
        if self.group_var and self.group_var in self.model_data.columns:
            try:
                from lifelines.statistics import multivariate_logrank_test
                logrank = multivariate_logrank_test(
                    self.model_data[self.duration_var],
                    self.model_data[self.group_var],
                    self.model_data[self.event_var],
                )
                self.logrank_results = {
                    'test_statistic': float(logrank.test_statistic),
                    'p_value':        float(logrank.p_value),
                    'groups': sorted(
                        self.model_data[self.group_var]
                            .dropna().unique().tolist()
                    ),
                }
            except Exception as e:
                self.logrank_results = {'error': str(e)}

        return cox_fitted

    def _build_result_df(self):
        """
        Build Cox HR DataFrame (primary result_df).

        Also populates self.km_result_df with KM summary.
        """
        # Cox HRs (primary)
        result_df = _build_result_df(self.fitted_model, self.labels)

        # KM summary (secondary)
        if self.km_model is not None:
            self.km_result_df = pd.DataFrame([
                {
                    'Variable': 'Median_Survival',
                    'Value':    self.km_model.median_survival_time_,
                },
                {
                    'Variable': 'N_Events',
                    'Value':    int(
                        self.km_model.event_table['observed'].sum()
                    ),
                },
                {
                    'Variable': 'N_Censored',
                    'Value':    int(
                        self.km_model.event_table['censored'].sum()
                    ),
                },
            ])

        return result_df

    def _calculate_metrics(self, metrics=None):
        """
        Calculate Cox and KM metrics.

        Cox (primary): C-index, AIC, partial log-likelihood, LRT.
        KM (secondary): median survival, n_events, n_censored.
        Log-rank (if group_var): test_statistic, p_value.
        """
        from isaric.modelevaluation.metrics import compute_survival_metrics

        result = compute_survival_metrics(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
        )

        # KM metrics
        if self.km_model is not None:
            result['median_survival'] = float(
                self.km_model.median_survival_time_
            )
            result['km_n_events'] = int(
                self.km_model.event_table['observed'].sum()
            )
            result['km_n_censored'] = int(
                self.km_model.event_table['censored'].sum()
            )

        # Log-rank metrics
        if (self.logrank_results
                and 'error' not in self.logrank_results):
            result['logrank_statistic'] = (
                self.logrank_results['test_statistic']
            )
            result['logrank_p_value'] = self.logrank_results['p_value']

        # Apparent / in-sample IPCW Brier Score and Integrated Brier Score
        # (training-data performance; not independent external validation)
        import warnings
        from isaric.modelevaluation.calibration import (
            BrierSupportError,
            survival_brier_score,
        )
        self._brier_results = None
        self._brier_cache_key = None
        self._effective_target_time = self.target_time
        try:
            brier_res = survival_brier_score(
                self.fitted_model,
                self.model_data,
                duration_var=self.duration_var,
                event_var=self.event_var,
                target_time=self.target_time,
                censoring_source="training",
                target_time_is_explicit=self._target_time_explicit,
            )
            result['brier_score'] = float(brier_res['brier_score'])
            result['integrated_brier_score'] = float(
                brier_res['integrated_brier_score']
            )
            self._brier_results = brier_res
            self._brier_cache_key = self._brier_cache_signature()
            self._effective_target_time = float(brier_res['target_time'])
        except BrierSupportError as exc:
            warnings.warn(
                f"Apparent survival Brier score/IBS undefined on training data: {exc}",
                UserWarning,
                stacklevel=2,
            )
            result['brier_score'] = float('nan')
            result['integrated_brier_score'] = float('nan')

        # Model info
        n_events = int(self.y.sum())
        params_info = {
            "duration_var":     self.duration_var,
            "event_var":        self.event_var,
            "censoring_var":    self.censoring_var,
            "independent_vars": self.independent_vars,
            "formula":          self.formula or "(matrix-based)",
            "penalizer":        float(self._model.penalizer)
                                if hasattr(self._model, 'penalizer')
                                else None,
            "target_time":      self.target_time,
            "group_var":        self.group_var,
        }
        if (
            self._effective_target_time is not None
            and self.target_time is not None
            and not np.isclose(
                float(self._effective_target_time),
                float(self.target_time),
                rtol=0.0,
                atol=1e-12,
            )
        ):
            params_info["effective_target_time"] = float(self._effective_target_time)
        if self._brier_results is not None and "eval_range" in self._brier_results:
            params_info["brier_eval_range"] = tuple(
                float(x) for x in self._brier_results["eval_range"]
            )

        self.model_info = {
            "model_type":     self.model_type,
            "framework":      "lifelines",
            "method":         "Cox PH + Kaplan-Meier",
            "random_seed":    self._random_seed,
            "N_observations": len(self.y),
            "N_events":       n_events,
            "N_censored":     len(self.y) - n_events,
            "N_features":     len(self.independent_vars),
            "time_unit":      self.time_unit,
            "parameters":     params_info,
        }

        if 'c_index' in result:
            self.model_info["c_index"] = result['c_index']
        if 'lrt_statistic' in result:
            self.model_info["lrt_statistic"] = result['lrt_statistic']
        if 'lrt_p_value' in result:
            self.model_info["lrt_p_value"] = result['lrt_p_value']

        return result

    def _cross_validate(self, k_folds=5, repetitions=1):
        """
        K-fold cross-validation for Cox using Concordance Index.

        Uses formula-based fitting when formula is available, ensuring
        correct handling of categorical variables. Folds use the internal
        event_var, derived as 1 - censoring_var when censoring_var is supplied
        in place of event_var.
        """
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        cv_c_indices = []

        # Columns needed for each fold
        if self.formula is not None:
            required_cols = [self.duration_var, self.event_var] + \
                            self.independent_vars
            required_cols = [
                c for c in required_cols if c in self.model_data.columns
            ]
        else:
            required_cols = (
                [self.duration_var, self.event_var] + self.independent_vars
            )

        fold_data = self.model_data[required_cols].copy()

        for train_idx, test_idx in kf.split(fold_data):
            train_df = fold_data.iloc[train_idx].reset_index(drop=True)
            test_df  = fold_data.iloc[test_idx].reset_index(drop=True)

            model_fold = CoxPHFitter(penalizer=self._model.penalizer)

            try:
                if self.formula is not None:
                    model_fold.fit(
                        train_df,
                        duration_col=self.duration_var,
                        event_col=self.event_var,
                        formula=self.formula,
                    )
                else:
                    model_fold.fit(
                        train_df,
                        duration_col=self.duration_var,
                        event_col=self.event_var,
                    )

                c_index = model_fold.score(
                    test_df,
                    scoring_method="concordance_index",
                )
                cv_c_indices.append(c_index)
            except Exception:
                pass

        return {
            'scores':     np.array(cv_c_indices),
            'mean_score': float(np.mean(cv_c_indices)),
            'std_score':  float(np.std(cv_c_indices)),
        }

    def _brier_cache_signature(self) -> Tuple:
        """Identity signature validating cached training Brier/IBS results."""
        return (
            id(self.fitted_model),
            id(self.model_data),
            self.duration_var,
            self.event_var,
            self.target_time,
            self._target_time_explicit,
        )

    def _get_training_brier_results(self) -> Dict:
        """
        Return cached training Brier/IBS results when inputs and fitted model
        match; otherwise compute and cache them. Never used for external data.
        """
        sig = self._brier_cache_signature()
        if self._brier_results is not None and self._brier_cache_key == sig:
            return self._brier_results

        from isaric.modelevaluation.calibration import survival_brier_score

        data = survival_brier_score(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            target_time=self.target_time,
            censoring_source="training",
            target_time_is_explicit=self._target_time_explicit,
        )
        self._brier_results = data
        self._brier_cache_key = sig
        self._effective_target_time = float(data['target_time'])
        return data

    def _calibration_curve(self):
        """Survival calibration, Brier Score, and ROC."""
        import warnings
        from isaric.modelevaluation.calibration import (
            survival_calibration,
            survival_roc,
        )

        result = {}

        try:
            result['calibration'] = survival_calibration(
                self.fitted_model,
                self.model_data,
                duration_var=self.duration_var,
                event_var=self.event_var,
                target_time=self.target_time,
                evaluation_type="apparent",
            )
        except Exception as e:
            warnings.warn(f"Calibration failed: {e}")

        try:
            result['brier_score'] = self._get_training_brier_results()
        except Exception as e:
            warnings.warn(f"Brier score failed: {e}")

        try:
            result['roc'] = survival_roc(
                self.fitted_model,
                self.model_data,
                duration_var=self.duration_var,
                event_var=self.event_var,
                target_time=self.target_time,
            )
        except Exception as e:
            warnings.warn(f"ROC failed: {e}")

        return result

    def _check_assumptions(self):
        """Check Proportional Hazards assumption (Schoenfeld residuals)."""
        params = getattr(self.fitted_model, 'params_', None)
        if (
            self.fitted_model is None
            or not isinstance(self.fitted_model, CoxPHFitter)
            or params is None
            or len(params) == 0
        ):
            return None

        from isaric.modelevaluation.assumptions import test_proportional_hazards
        return {
            'proportional_hazards': test_proportional_hazards(
                self.fitted_model,
                self.model_data,
            )
        }

    def _train_test_split(self, test_size=0.2):
        """Temporal holdout validation for Cox."""
        from isaric.modelevaluation.traintest import temporal_holdout
        return temporal_holdout(
            self.model_data,
            date_col=self.duration_var,
            test_size=test_size,
        )

    def _validate_external(
        self,
        external_data,
        censoring_source: str = "external",
        times: Optional[np.ndarray] = None,
    ):
        """Validate Cox model on external independent dataset."""
        from isaric.validation.external import validate_survival

        raw_predictors = list(self.independent_vars or [])
        if not raw_predictors and self.formula:
            from formulaic import Formula
            raw_predictors = sorted(Formula(self.formula).required_variables)

        return validate_survival(
            fitted_model=self.fitted_model,
            external_data=external_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            target_time=self.target_time,
            required_columns=raw_predictors,
            censoring_var=getattr(self, "censoring_var", None),
            training_categories=getattr(self, "_training_categories", None),
            censoring_source=censoring_source,
            training_data=self.model_data,
            times=times,
        )

    def _validate_bootstrap(self, n_iterations=1000):
        """
        Bootstrap CIs for Cox hazard ratios.

        Passes formula to bootstrap_hazard_ratios() so formula-based
        models are handled in each bootstrap iteration. Bootstrap uses the
        internal event_var, derived as 1 - censoring_var when censoring_var
        is supplied in place of event_var.

        Returns:
            Dictionary with hazard_ratios DataFrame, bootstrap_type,
            n_iterations.
        """
        from isaric.modelevaluation.bootstrap import bootstrap_hazard_ratios

        bootstrap_type = getattr(self, '_bootstrap_type', 'auto')
        if bootstrap_type == 'auto':
            bootstrap_type = 'bias_corrected'

        penalizer = (
            float(self._model.penalizer)
            if hasattr(self._model, 'penalizer') else 0.0
        )

        df = bootstrap_hazard_ratios(
            data=self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            covariates=self.independent_vars,
            n_iterations=n_iterations,
            bootstrap_type=bootstrap_type,
            random_state=getattr(self, '_random_seed', 42),
            penalizer=penalizer,
            formula=self.formula,
        )

        return {
            'hazard_ratios':  df,
            'bootstrap_type': bootstrap_type,
            'n_iterations':   n_iterations,
        }

    def _validate_sensitivity(self):
        """Sensitivity analysis."""
        try:
            from isaric.validation.sensitivity import (
                alternative_missing_handling,
            )
            return alternative_missing_handling(
                self.model_data,
                self.event_var,
                self.independent_vars,
            )
        except Exception:
            return None

    def _validate_subgroups(self, subgroups):
        """Subgroup analysis."""
        try:
            from isaric.validation.subgroup import stratified_metrics
            return stratified_metrics(
                self.fitted_model,
                self.X,
                self.y,
                subgroups,
            )
        except Exception:
            return None

    def _validate_net_benefit(self):
        """Not applicable for survival."""
        return None

    # ======================================================================
    # PLOT METHODS (CALLED BY plots_map)
    # ======================================================================

    def _forest_plot(self, backend="plotly"):
        """Forest plot of Cox hazard ratios."""
        from isaric.visualization.forestplots import hazard_ratio_plot
        return hazard_ratio_plot(
            self.result_df,
            effect_col='HazardRatio',
            lower_col='LowerCI',
            upper_col='UpperCI',
            title="Forest Plot — Hazard Ratios (Cox PH)",
            backend=backend,
        )

    def _survival_curve(self, backend="plotly"):
        """Overall Kaplan-Meier survival curve with 95% CI."""
        from isaric.visualization.survivalcurves import kaplan_meier_curve
        return kaplan_meier_curve(
            data=self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            title="Kaplan-Meier Survival Curve",
            xaxis_title=f"Time ({self.time_unit})",
            backend=backend,
            kmf=self.km_model,   # use pre-fitted model — avoids refitting
        )
    def _compare_survival_curves(self, backend="plotly"):
        """KM survival curves by group with 95% CIs, risk table, and log-rank p-value."""
        from isaric.visualization.survivalcurves import compare_survival_curves

        logrank_p = None
        if (
            self.logrank_results
            and isinstance(self.logrank_results, dict)
            and 'error' not in self.logrank_results
            and 'p_value' in self.logrank_results
        ):
            logrank_p = self.logrank_results['p_value']

        return compare_survival_curves(
            data=self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            group_col=self.group_var,
            title=f"Survival by {self.group_var}",
            xaxis_title=f"Time ({self.time_unit})",
            backend=backend,
            kmf_dict=getattr(self, "km_by_group", None),
            logrank_p_value=logrank_p,
        )

    def _resolve_raw_covariates(self) -> List[str]:
        """Resolve raw predictor column names from independent_vars or formula."""
        cols = [
            c for c in (self.independent_vars or [])
            if c in self.model_data.columns
        ]
        if not cols and self.formula:
            from formulaic import Formula
            cols = [
                c for c in sorted(Formula(self.formula).required_variables)
                if c in self.model_data.columns
            ]
        return cols

    def _schoenfeld_residuals(self, backend="plotly"):
        """Schoenfeld residuals vs actual event time for PH assumption check."""
        from isaric.visualization.survivalcurves import schoenfeld_residuals_plot

        residuals = self.fitted_model.compute_residuals(
            self.model_data, 'schoenfeld'
        )
        # lifelines indexes schoenfeld residuals by original observation row IDs;
        # map them back to actual event durations while preserving alignment.
        event_times = self.model_data.loc[
            residuals.index, self.duration_var
        ].to_numpy(dtype=float)
        order = np.argsort(event_times, kind='mergesort')
        sorted_times = event_times[order]

        # Lookup per-covariate PH test p-values if already computed
        p_by_var = {}
        ph_res = (
            self.assumptions.get('proportional_hazards')
            if isinstance(getattr(self, 'assumptions', None), dict)
            else None
        )
        if isinstance(ph_res, dict) and ph_res.get('per_covariate'):
            for rec in ph_res['per_covariate']:
                p_by_var[str(rec['variable'])] = rec.get('p_value')

        figs = []
        for col in residuals.columns:
            res_vals = residuals[col].to_numpy(dtype=float)[order]
            pval = p_by_var.get(str(col))
            if pval is not None and np.isfinite(pval):
                p_str = f"{pval:.2e}" if pval < 0.001 else f"{pval:.4f}"
                plot_title = f"Schoenfeld Residuals — {col} (PH test p = {p_str})"
            else:
                plot_title = f"Schoenfeld Residuals — {col}"

            fig = schoenfeld_residuals_plot(
                residuals=res_vals,
                times=sorted_times,
                covariate_name=str(col),
                title=plot_title,
                xaxis_title=f"Time ({self.time_unit})",
                backend=backend,
            )
            figs.append(fig)
        return figs

    def _martingale_residuals(self, backend="plotly"):
        """
        Martingale residuals vs continuous covariates (with LOWESS smoother)
        to assess functional form / linearity in Cox PH models.
        """
        from isaric.visualization.survivalcurves import martingale_residuals_plot

        residuals = _compute_cox_martingale_and_deviance(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
        )
        raw_cols = self._resolve_raw_covariates()
        continuous_cols = [
            c for c in raw_cols
            if pd.api.types.is_numeric_dtype(self.model_data[c])
            and not pd.api.types.is_bool_dtype(self.model_data[c])
            and self.model_data[c].dropna().nunique() > 2
        ]

        figs = []
        if continuous_cols:
            for col in continuous_cols:
                pair = pd.DataFrame({
                    'x': self.model_data.loc[residuals.index, col],
                    'r': residuals['martingale'],
                }).dropna()
                fig = martingale_residuals_plot(
                    residuals=pair['r'].to_numpy(dtype=float),
                    covariate=pair['x'].to_numpy(dtype=float),
                    covariate_name=col,
                    add_smoother=True,
                    backend=backend,
                )
                figs.append(fig)
        else:
            # No continuous predictors (e.g., categorical/binary-only model):
            # plot against log partial hazard (linear predictor) with exact alignment.
            lp = np.asarray(
                self.fitted_model.predict_log_partial_hazard(self.model_data),
                dtype=float,
            ).ravel()
            fig = martingale_residuals_plot(
                residuals=residuals['martingale'].to_numpy(dtype=float),
                covariate=lp,
                covariate_name="Linear Predictor (log partial hazard)",
                add_smoother=True,
                backend=backend,
            )
            figs.append(fig)
        return figs

    def _deviance_residuals(self, backend="plotly"):
        """Deviance residuals aligned to observations for outlier detection."""
        from isaric.visualization.survivalcurves import deviance_residuals_plot

        residuals = _compute_cox_martingale_and_deviance(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
        )
        cols_to_plot = self._resolve_raw_covariates()

        figs = []
        if cols_to_plot:
            for col in cols_to_plot:
                pair = pd.DataFrame({
                    'x': self.model_data.loc[residuals.index, col],
                    'r': residuals['deviance'],
                }).dropna()
                fig = deviance_residuals_plot(
                    residuals=pair['r'].to_numpy(dtype=float),
                    covariate=pair['x'].to_numpy(),
                    covariate_name=col,
                    backend=backend,
                )
                figs.append(fig)
        else:
            lp = np.asarray(
                self.fitted_model.predict_log_partial_hazard(self.model_data),
                dtype=float,
            ).ravel()
            fig = deviance_residuals_plot(
                residuals=residuals['deviance'].to_numpy(dtype=float),
                covariate=lp,
                covariate_name="Linear Predictor (log partial hazard)",
                backend=backend,
            )
            figs.append(fig)
        return figs

    def _log_minus_log(self, backend="plotly"):
        """
        Log-minus-log survival plot (-ln(-ln(S(t))) vs raw time) using
        already-fitted Kaplan-Meier models (visual PH diagnostic only;
        does not replace the formal Schoenfeld residual test).
        """
        from isaric.visualization.survivalcurves import log_minus_log_plot

        if self.group_var and getattr(self, "km_by_group", None):
            kmf_dict = self.km_by_group
            title = f"Log-Minus-Log Survival by {self.group_var}"
        elif self.km_model is not None:
            kmf_dict = {"Overall": self.km_model}
            title = "Log-Minus-Log Survival Plot"
        else:
            raise ValueError(
                "Kaplan-Meier model must be fitted before plotting log_minus_log."
            )

        return log_minus_log_plot(
            kmf_dict=kmf_dict,
            title=title,
            xaxis_title=f"Time ({self.time_unit})",
            backend=backend,
        )

    def _cox_snell_residuals(self, backend="plotly"):
        """
        Cox-Snell residual diagnostic: Nelson-Aalen cumulative hazard of
        Cox-Snell residuals plotted against the 45-degree Exp(1) reference line.
        """
        from isaric.visualization.survivalcurves import cox_snell_residuals_plot

        cs_df = _compute_cox_snell_residuals(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
        )
        return cox_snell_residuals_plot(
            residuals=cs_df['cox_snell'].to_numpy(dtype=float),
            events=cs_df[self.event_var].to_numpy(dtype=float),
            backend=backend,
        )

    def _dfbeta(self, backend="plotly"):
        """
        dfbeta (delta_beta) influence diagnostic per fitted Cox covariate.

        Uses CoxPHFitter.compute_residuals(..., kind='delta_beta') without
        mutating the fitted model. Exploratory influence diagnostic only.
        """
        from isaric.visualization.survivalcurves import dfbeta_plot

        dfbeta_df = _compute_dfbeta_residuals(
            self.fitted_model,
            self.model_data,
        )
        return dfbeta_plot(
            dfbeta_df=dfbeta_df,
            backend=backend,
        )

    def _brier_score(self, backend="plotly"):
        """Time-dependent IPCW Brier score plot (on-demand; reuses cached training curve)."""
        from isaric.visualization.survivalcurves import brier_score_plot

        data = self._get_training_brier_results()
        return brier_score_plot(
            time_points=data['time_points'],
            brier_scores=data['brier_scores'],
            target_time=data['target_time'],
            xaxis_title=f"Time ({self.time_unit})",
            time_unit=self.time_unit,
            brier_at_target=data['brier_at_target'],
            integrated_brier_score=data['integrated_brier_score'],
            eval_range=data['eval_range'],
            backend=backend,
        )

    def _roc_time_dependent(self, backend="plotly"):
        """Time-dependent ROC curve."""
        from isaric.visualization.survivalcurves import roc_time_dependent_plot
        from isaric.modelevaluation.calibration import survival_roc

        data = survival_roc(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            target_time=self.target_time,
        )
        return roc_time_dependent_plot(
            fpr=data['fpr'],
            tpr=data['tpr'],
            auc=data['auc'],
            target_time=self.target_time,
            backend=backend,
        )

    def _calibration_plot(self, backend="plotly"):
        """Grouped Kaplan-Meier apparent calibration plot for Cox at target_time."""
        from isaric.visualization.survivalcurves import calibration_plot
        from isaric.modelevaluation.calibration import survival_calibration

        data = survival_calibration(
            self.fitted_model,
            self.model_data,
            duration_var=self.duration_var,
            event_var=self.event_var,
            target_time=self.target_time,
            evaluation_type="apparent",
        )
        return calibration_plot(
            predicted_survival=data['predicted'],
            observed_survival=data['observed'],
            target_time=data['target_time'],
            backend=backend,
            observed_ci_lower=data['ci_lower'],
            observed_ci_upper=data['ci_upper'],
            group_sizes=data['group_sizes'],
            scale=data['scale'],
            evaluation_type=data['evaluation_type'],
            n_groups_requested=data['n_groups_requested'],
            time_unit=getattr(self, 'time_unit', None),
        )