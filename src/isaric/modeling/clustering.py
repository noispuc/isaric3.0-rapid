"""
Clustering models for the RAPID methodology.

This module provides functions to configure clustering models and
concrete pipeline classes for Latent Class Analysis (LCA) and
K-Means clustering.

Functions (Configuration):
- create_lca_model: Configure Latent Class Analysis (LCA).
- create_kmeans_model: Configure K-Means clustering.

Subclasses (Pipelines):
- LCA: Concrete pipeline for Latent Class Analysis.
- KMeans: Concrete pipeline for K-Means clustering.

Helper Functions:
- _build_result_df: Build class profiles DataFrame for LCA.
- _validate_binary_columns: Validate that columns are binary (0/1).
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from sklearn.cluster import KMeans as SklearnKMeans
from stepmix.stepmix import StepMix
from isaric.rapid import RAPID


# ============================================================================
# PUBLIC FUNCTIONS (CONFIGURATION)
# ============================================================================

def create_lca_model(
    data: pd.DataFrame,
    measurement_vars: List[str],
    n_clusters: int = 3,
    n_init: int = 5,
    max_iter: int = 500,
    random_seed: int = 42,
    outcome: Optional[str] = None
) -> Tuple[StepMix, pd.DataFrame, Optional[pd.Series]]:
    """
    Configure a Latent Class Analysis (LCA) model (not fitted).

    Args:
        data: Input DataFrame in ARC format.
        measurement_vars: List of binary variables.
        n_clusters: Number of latent classes (default 3).
        n_init: Number of random initializations.
        max_iter: Maximum EM iterations.
        random_seed: Seed for reproducibility.
        outcome: Optional name of an outcome column for post-hoc
            analysis (crosstab with classes).

    Returns:
        Tuple of (model, X, outcome_series):
            - model: StepMix instance.
            - X: Binary matrix.
            - outcome_series: Series with outcome values (or None).

    Raises:
        ValueError: If columns are not binary or missing.
    """
    _validate_binary_columns(data, measurement_vars)

    X = data[measurement_vars].copy()

    outcome_series = None
    if outcome is not None:
        if outcome not in data.columns:
            raise ValueError(f"Outcome column '{outcome}' not found in DataFrame.")
        if outcome in measurement_vars:
            raise ValueError(
                f"Outcome column '{outcome}' cannot also be a measurement_var."
            )
        outcome_series = data[outcome].copy()

    model = StepMix(
        n_components=n_clusters,
        measurement="bernoulli",
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_seed,
        verbose=0,
    )

    return model, X, outcome_series


def create_kmeans_model(
    data: pd.DataFrame,
    predictors: List[str],
    n_clusters: int = 3,
    random_seed=42
) -> Tuple[SklearnKMeans, pd.DataFrame]:
    """
    Configure a K-Means clustering model (not fitted).

    Args:
        data: Input DataFrame in ARC format.
        predictors: List of numeric variables.
        n_clusters: Number of clusters (default 3).
        random_seed: Seed for reproducibility.

    Returns:
        Tuple of (model, X).

    Raises:
        ValueError: If columns are not numeric or missing.
    """
    for col in predictors:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
        if not pd.api.types.is_numeric_dtype(data[col]):
            raise ValueError(f"Column '{col}' must be numeric for K-Means.")

    if n_clusters < 1:
        raise ValueError(f"n_clusters must be at least 1. Received: {n_clusters}")

    X = data[predictors].copy()

    model = SklearnKMeans(
        n_clusters=n_clusters,
        random_state=random_seed,
        n_init=10
    )

    return model, X


# ============================================================================
# PRIVATE HELPERS
# ============================================================================

def _build_result_df(
    model: StepMix,
    X: pd.DataFrame,
    feature_names: List[str],
    class_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Build class profiles DataFrame from fitted LCA model.

    Args:
        model: Fitted StepMix model.
        X: Binary matrix used for fitting.
        feature_names: Variable names.
        class_names: Optional display names for classes.

    Returns:
        DataFrame with shape (n_classes, n_variables).
    """
    X_values = X.values if isinstance(X, pd.DataFrame) else X
    posteriors = model.predict_proba(X_values)

    n_samples, n_features = X_values.shape
    n_classes = posteriors.shape[1]
    profiles = np.zeros((n_classes, n_features), dtype=float)

    for c in range(n_classes):
        w = posteriors[:, c].reshape(-1, 1)
        denom = w.sum()
        if denom <= 0:
            profiles[c, :] = np.nan
        else:
            profiles[c, :] = (w * X_values).sum(axis=0) / denom

    prof_df = pd.DataFrame(profiles, columns=feature_names)

    # Index: usa class_names se fornecido, senão Class_1, Class_2, ...
    if class_names is not None and len(class_names) == n_classes:
        prof_df.index = list(class_names)
    else:
        prof_df.index = [f"Class_{i+1}" for i in range(n_classes)]

    return prof_df


def _validate_binary_columns(
    data: pd.DataFrame,
    columns: List[str]
) -> None:
    """
    Validate that columns are binary (0/1).

    Args:
        data: Input DataFrame.
        columns: Column names to validate.

    Raises:
        ValueError: If columns are not found or not binary.
    """
    for col in columns:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

        unique_values = data[col].dropna().unique()
        valid_binary = {0, 1, 0.0, 1.0, True, False}

        if not set(unique_values).issubset(valid_binary):
            raise ValueError(
                f"Column '{col}' must be binary (0/1). "
                f"Found: {unique_values}"
            )


# ============================================================================
# SUBCLASSES (INHERIT FROM RAPID)
# ============================================================================

class LCA(RAPID):
    """
    Concrete pipeline for Latent Class Analysis.

    Implements create() (abstract from RAPID). Inherits concrete methods:
    fit(), summary(), save(), validation(), report(), decide().
    """

    # LCA-specific default for bootstrap iterations (Phase 3B.1).
    # Set to 100 for reasonable BLRT resolution (p_min = 1/101 = 0.0099).
    # Users can override with fit(n_iterations=N); B >= 500 is recommended
    # for more demanding inferential analyses.
    _LCA_DEFAULT_N_ITERATIONS = 100
    _DEFAULT_N_ITERATIONS = _LCA_DEFAULT_N_ITERATIONS

    def __init__(
        self,
        model: StepMix,
        X: pd.DataFrame,
        measurement_vars: List[str],
        n_clusters: int = 3,
        class_names: Optional[List[str]] = None,
        outcome: Optional[str] = None,
        outcome_data: Optional[pd.Series] = None,
        **kwargs
    ):
        """
        Initialize LCA with configured model and data.

        Args:
            model: Configured StepMix (from create_lca_model).
            X: Binary matrix for training.
            measurement_vars: Binary variable names.
            n_clusters: Number of latent classes.
            class_names: Optional display names for classes.
            outcome: Optional name of outcome column for crosstab.
            outcome_data: Optional Series with outcome values.
        """
        self._model = model
        self.X = X
        self.measurement_vars = measurement_vars
        self.n_clusters = n_clusters
        self.class_names = class_names
        self.outcome = outcome
        self.outcome_data = outcome_data
        self.model_type = "lca"
        self.y = None
        self.fitted_model = None
        self.result_df = None
        self.metrics = None
        self.plots_map = {}
        self._auto_display_default_plots = True

        self._setup_plots_map()

        super().__init__()


    def _setup_plots_map(self):
        """
        Configure base plots available for LCA.

        Bootstrap plots are excluded here — they are added by
        _update_plots_map_after_fit() only when bootstrap data is available.

        _default_plots defines which plots are displayed by summary() when
        called without explicit plots= argument and included in report().
        Information criteria curves and the reference class profile radar plot
        are the essential defaults for LCA.
        """
        self.plots_map = {
            "profile_heatmap":      self._profile_heatmap,
            "cluster_distribution": self._cluster_distribution,
            "radar_plot":           self._radar_plot,
            "information_criteria": self._information_criteria,
            "ll_curve":             self._ll_curve,
            "entropy_curve":        self._entropy_curve,
            "relative_entropy_curve": self._relative_entropy_curve,
            "crosstab":             self._crosstab,
        }

        # Default plots for summary() and report() when plots= is not specified
        self._default_plots = [
            "information_criteria",
            "ll_curve",
            "entropy_curve",
            "relative_entropy_curve",
            "radar_plot",
        ]

    def _update_plots_map_after_fit(self):
        """
        Extend plots_map after fit() based on what was executed.

        Called at the end of _calculate_metrics() so the state is known.
        - crosstab: only when outcome was provided in create().
        - bootstrap_metrics_ic & bootstrap_metrics_entropy: available
          when bootstrap CI data is present.
        - selection_rate: available when bootstrap selection_rate data is present.

        Also updates _default_plots to include bootstrap plots when
        bootstrap data is available.
        """
        # Reset base plots_map and _default_plots so re-fit reflects only current training
        self._setup_plots_map()

        # Crosstab only when outcome was provided
        if self.outcome is None or self.outcome_data is None:
            self.plots_map.pop("crosstab", None)

        # Check bootstrap availability (from bootstrap=True OR bootstrap_likelihood=True)
        ci_bootstrap = None
        sel_rate = None
        if hasattr(self, 'lrt_results') and self.lrt_results is not None:
            ci_bootstrap = self.lrt_results.get('ci_bootstrap')
            sel_rate = self.lrt_results.get('selection_rate')

        bootstrap_available = (
            ci_bootstrap is not None
            and not (hasattr(ci_bootstrap, 'empty') and ci_bootstrap.empty)
        )
        selection_rate_available = (
            sel_rate is not None
            and not (hasattr(sel_rate, 'empty') and sel_rate.empty)
        )

        if bootstrap_available:
            # Separate bootstrap CI plots by metric family (LCA-04):
            # - bootstrap_metrics_ic: AIC, BIC, CAIC, SABIC
            # - bootstrap_metrics_entropy: two-panel entropy & relative_entropy
            self.plots_map["bootstrap_metrics_ic"]      = self._bootstrap_metrics_ic
            self.plots_map["bootstrap_metrics_entropy"] = self._bootstrap_metrics_entropy

            for plot_key in ("bootstrap_metrics_ic", "bootstrap_metrics_entropy"):
                if plot_key not in self._default_plots:
                    self._default_plots.append(plot_key)

        if selection_rate_available:
            self.plots_map["selection_rate"] = self._selection_rate
            if "selection_rate" not in self._default_plots:
                self._default_plots.append("selection_rate")

    @classmethod
    def create(
        cls,
        data: pd.DataFrame,
        model: str = "lca",
        measurement_vars: Optional[List[str]] = None,
        n_clusters: int = 3,
        n_init: int = 5,
        max_iter: int = 500,
        random_seed: int = 42,
        outcome: Optional[str] = None,
        **params
    ) -> "LCA":
        """
        Configure and instantiate the LCA pipeline.

        class_names is not accepted at create() — class order is not
        guaranteed across runs, computers, or package versions. Set
        class_names after fit() when classes are determined:
            model.class_names = ["Mild", "Moderate", "Severe"]

        Args:
            data: Input DataFrame in ARC format.
            model: Model type identifier (must be "lca").
            measurement_vars: Binary variable names.
            n_clusters: Reference number of latent classes. Used as
                fitted_model pointer after enumeration. Actual range
                tested is defined via param_grid in fit().
            n_init: Number of random initializations (default 5).
            max_iter: Maximum EM iterations (default 500).
            random_seed: Seed for reproducibility (default 42).
            outcome: Optional outcome column for post-hoc crosstab
                with latent classes.

        Returns:
            LCA instance ready for fit().
        """
        model_config, X, outcome_series = create_lca_model(
            data=data,
            measurement_vars=measurement_vars,
            n_clusters=n_clusters,
            n_init=n_init,
            max_iter=max_iter,
            random_seed=random_seed,
            outcome=outcome
        )

        instance = cls(
            model=model_config,
            X=X,
            measurement_vars=measurement_vars,
            n_clusters=n_clusters,
            outcome=outcome,
            outcome_data=outcome_series,
            **params
        )
        instance._random_seed = random_seed
        instance._n_init = n_init
        instance._max_iter = max_iter
        
        return instance

    # ======================================================================
    # PRIVATE METHODS (CALLED BY fit() AND validation())
    # ======================================================================

    def _train_model(self, grid_search=False, param_grid=None, selection_metric="auto"):
        """
        Train LCA model with class enumeration over all k in param_grid.

        Always runs class enumeration regardless of grid_search value.
        AIC, BIC, CAIC, SABIC, entropy, relative_entropy are always computed
        for every k tested. No automatic k selection is performed — the user
        decides k after reviewing grid_results.

        The Bootstrapped LRT (BLRT) + CI bootstrap + selection rate run in
        a single pass when bootstrap=True is passed to fit().
        The nested LRT (chi-square approximation) always runs.

        Args:
            grid_search: Ignored for LCA — class enumeration always runs.
            param_grid: {"n_clusters": [1, 2, 3, ...]}.
                If None, defaults to range [1 .. n_clusters] where n_clusters
                is the value from create(). A warning is emitted.
            selection_metric: Metric used only to set the reference pointer
                for fitted_model. Does NOT select the final model.
                Options: "BIC" (default), "AIC", "CAIC", "SABIC".

        Returns:
            Fitted StepMix for the reference k (n_clusters from create()).
        """
        import warnings
        from scipy import stats

        # Read flags set by create() and fit()
        bootstrap = getattr(self, '_bootstrap', False)
        n_init    = getattr(self, '_n_init', 5)
        max_iter  = getattr(self, '_max_iter', 500)

        # LCA bootstrap default: 100 iterations when n_iterations is omitted in fit().
        # Explicit integer overrides (including 1000) are preserved verbatim.
        n_iterations = getattr(self, '_n_iterations', self._LCA_DEFAULT_N_ITERATIONS)
        n_iterations_explicit = getattr(self, '_n_iterations_explicit', False)
        if bootstrap and not n_iterations_explicit:
            warnings.warn(
                f"[LCA] Using n_iterations={n_iterations} for bootstrap "
                f"(LCA-specific default — global default of 1000 would be "
                f"very slow). Pass fit(n_iterations=N) explicitly to adjust "
                f"(n_iterations >= 500 recommended for demanding inferential analyses).",
                UserWarning,
                stacklevel=3,
            )
        elif bootstrap and n_iterations < 100:
            warnings.warn(
                f"[LCA] n_iterations={n_iterations} is below 100 "
                f"(minimum attainable BLRT p-value is 1/{n_iterations + 1} = "
                f"{1.0 / (n_iterations + 1):.4f}). Use n_iterations >= 100 for "
                f"standard inference and n_iterations >= 500 for demanding "
                f"inferential analyses.",
                UserWarning,
                stacklevel=3,
            )

        # ── Default param_grid ────────────────────────────────────────────
        if param_grid is None:
            k_max = max(self.n_clusters, 2)
            param_grid = {"n_clusters": list(range(1, k_max + 1))}
            warnings.warn(
                f"[LCA] No param_grid specified. "
                f"Testing k = 1 to {k_max} (n_clusters from create()). "
                f"Pass param_grid={{'n_clusters': [1, 2, ...]}} to customize the range.",
                UserWarning,
                stacklevel=3,
            )

        # ── Parameter transparency ────────────────────────────────────────
        k_values = param_grid.get("n_clusters", [self.n_clusters])
        bootstrap_note = (
            " Bootstrap (BLRT + CIs) will run after enumeration."
            if bootstrap else ""
        )
        warnings.warn(
            f"[LCA] Class enumeration: k = {k_values}. "
            f"Parameters: n_init={n_init}, max_iter={max_iter}, "
            f"random_state={self._random_seed}.{bootstrap_note} "
            f"Adjust via create(n_init=..., max_iter=..., random_seed=...).",
            UserWarning,
            stacklevel=3,
        )

        if selection_metric == "auto":
            selection_metric = "BIC"

        self._effective_n_iterations = int(n_iterations) if bootstrap else None
        self._selection_metric = selection_metric

        n_samples = self.X.shape[0]
        n_col = self.X.shape[1]

        results = []
        model_objects = {}

        # Buffers for diagnostics
        post_prob_dict = {}
        ave_pp_dict = {}
        occ_ratios_dict = {}
        var_relevance_dict = {}

        # Stop criterion counter
        _MAX_CONSECUTIVE_FAILURES = 5
        _consecutive_failures     = 0

        # ── Class enumeration loop ────────────────────────────────────────
        for k in k_values:
            model = StepMix(
                n_components=k,
                measurement="bernoulli",
                n_init=n_init,
                max_iter=max_iter,
                random_state=self._random_seed,
                verbose=0,
            )
            model.fit(self.X)

            converged = bool(model.converged_)
            if not converged:
                _consecutive_failures += 1
            else:
                _consecutive_failures = 0

            avg_ll = model.score(self.X)
            ll = avg_ll * n_samples
            npar = model.n_parameters
            bic = -2 * ll + npar * np.log(n_samples)
            aic = -2 * ll + 2 * npar
            caic = -2 * ll + npar * (np.log(n_samples) + 1)
            sabic = -2 * ll + npar * np.log(n_samples * ((n_samples + 2) / 24))
            entropy = model.entropy(self.X)

            relentropy = (
                1 - entropy / (n_samples * np.log(k))
                if k > 1 else np.nan
            )

            dof = (2 ** n_col) - ((k - 1) + n_col * 2)

            # Diagnostics: AvePP, OCC
            post_probs = model.predict_proba(self.X)
            post_probs_df = pd.DataFrame(
                post_probs,
                columns=[f"Class_{i}" for i in range(k)],
                index=self.X.index
            )
            post_prob_dict[k] = post_probs_df

            modal_classes = model.predict(self.X)

            ave_pp = []
            for i in range(k):
                mask = (modal_classes == i)
                if mask.sum() > 0:
                    ave_pp.append(float(post_probs[mask, i].mean()))
                else:
                    ave_pp.append(np.nan)
            ave_pp_dict[k] = ave_pp

            pi = model.weights_
            occ_ratios = []
            for i in range(k):
                if np.isnan(ave_pp[i]) or ave_pp[i] >= 1:
                    occ_ratios.append(np.nan)
                    continue
                odds_correct = ave_pp[i] / (1 - ave_pp[i])
                if pi[i] >= 1 or pi[i] <= 0:
                    occ_ratios.append(np.nan)
                    continue
                odds_prior = pi[i] / (1 - pi[i])
                occ_ratios.append(odds_correct / odds_prior)
            occ_ratios_dict[k] = occ_ratios

            try:
                mmdf = model.get_mm_df()
                var_max = mmdf.max(axis=1)
                var_relevance_dict[k] = var_max
                min_mm_f = float(var_max.min())
            except Exception:
                min_mm_f = np.nan

            min_class_perc = float(model.weights_.min() * 100)

            results.append({
                'n_clusters':       k,
                'LL':               ll,
                'AIC':              aic,
                'BIC':              bic,
                'CAIC':             caic,
                'SABIC':            sabic,
                'entropy':          entropy,
                'relative_entropy': relentropy,
                'ave_pp_min':       float(np.nanmin(ave_pp)) if len(ave_pp) > 0 else np.nan,
                'occ_k_min':        float(np.nanmin(occ_ratios)) if len(occ_ratios) > 0 else np.nan,
                'min_mm_f':         min_mm_f,
                'min_class_perc':   min_class_perc,
                'n_par':            int(npar),
                'dof':              int(dof),
                'converged':        converged,
                'convergence_rate': None,
            })

            model_objects[k] = model

            # Stop criterion: halt after N consecutive non-convergences
            if _consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                warnings.warn(
                    f"[LCA] Stopping enumeration at k={k}: "
                    f"{_MAX_CONSECUTIVE_FAILURES} consecutive non-convergences. "
                    f"Models for non-converged k values are included in "
                    f"grid_results for diagnostics. Consider reducing n_clusters "
                    f"or increasing n_init/max_iter in create().",
                    UserWarning,
                    stacklevel=3,
                )
                break

        # ── Store grid results ────────────────────────────────────────────
        self.grid_results = pd.DataFrame(results)
        self.model_objects = model_objects

        # ── Reference model: n_clusters from create(), NOT auto-selected ─
        # The user decides k after reviewing grid_results and the plots.
        ref_k = self.n_clusters
        if ref_k not in model_objects:
            ref_k = min(model_objects.keys())
            warnings.warn(
                f"[LCA] n_clusters={self.n_clusters} (from create()) is not in "
                f"the tested range {sorted(model_objects.keys())}. "
                f"Using k={ref_k} as the reference model. "
                f"Review grid_results to select the appropriate k.",
                UserWarning,
                stacklevel=3,
            )

        # ── Diagnostics DataFrames ────────────────────────────────────────
        var_relevance_df = pd.DataFrame(var_relevance_dict).T
        var_relevance_df.index.name = "n_clusters"

        max_k = max(len(v) for v in ave_pp_dict.values()) if ave_pp_dict else 0
        ave_pp_rows, ave_pp_index = [], []
        for k, vals in ave_pp_dict.items():
            ave_pp_rows.append(list(vals) + [np.nan] * (max_k - len(vals)))
            ave_pp_index.append(k)
        ave_pp_df = pd.DataFrame(
            ave_pp_rows,
            index=ave_pp_index,
            columns=[f"Class_{i+1}" for i in range(max_k)]
        )
        ave_pp_df.index.name = "n_clusters"

        occ_rows, occ_index = [], []
        for k, vals in occ_ratios_dict.items():
            occ_rows.append(list(vals) + [np.nan] * (max_k - len(vals)))
            occ_index.append(k)
        occ_df = pd.DataFrame(
            occ_rows,
            index=occ_index,
            columns=[f"Class_{i+1}" for i in range(max_k)]
        )
        occ_df.index.name = "n_clusters"

        self.DiagClass = {
            'posterior_prob': pd.concat(post_prob_dict, axis=1),
            'ave_pp': ave_pp_df,
            'occ_ratios': occ_df,
            'var_relevance': var_relevance_df,
        }

        # ── Nested LRT (always computed) ──────────────────────────────────
        nested_rows = []
        df_grid = self.grid_results.sort_values('n_clusters').reset_index(drop=True)
        for i in range(1, len(df_grid)):
            k_curr = int(df_grid.loc[i, 'n_clusters'])
            k_prev = int(df_grid.loc[i - 1, 'n_clusters'])
            if k_curr - k_prev != 1:
                continue
            ll_curr = float(df_grid.loc[i, 'LL'])
            ll_prev = float(df_grid.loc[i - 1, 'LL'])
            npar_curr = int(df_grid.loc[i, 'n_par'])
            npar_prev = int(df_grid.loc[i - 1, 'n_par'])
            dof_diff = npar_curr - npar_prev
            lr_stat = max(0.0, 2 * (ll_curr - ll_prev))
            p_value = float(stats.chi2.sf(lr_stat, dof_diff)) if dof_diff > 0 else np.nan

            nested_rows.append({
                'n_clusters': k_curr,
                'LL_k': ll_curr,
                'LL_k_prev': ll_prev,
                'lr_statistic': lr_stat,
                'dof_diff': dof_diff,
                'p_value': p_value,
            })

        self.nested_models_lrt = (
            pd.DataFrame(nested_rows) if nested_rows else pd.DataFrame()
        )

        # Integrate Nested LRT into grid_results by n_clusters (LCA-01)
        if not self.nested_models_lrt.empty:
            lrt_by_k = self.nested_models_lrt.set_index('n_clusters')
            self.grid_results['lrt_statistic'] = self.grid_results['n_clusters'].map(
                lrt_by_k['lr_statistic']
            )
            self.grid_results['lrt_dof_diff'] = self.grid_results['n_clusters'].map(
                lrt_by_k['dof_diff']
            )
            self.grid_results['lrt_p_value'] = self.grid_results['n_clusters'].map(
                lrt_by_k['p_value']
            )
        else:
            self.grid_results['lrt_statistic'] = np.nan
            self.grid_results['lrt_dof_diff'] = np.nan
            self.grid_results['lrt_p_value'] = np.nan

        # ── Bootstrapped LRT (only if bootstrap=True in fit()) ────────────
        # When bootstrap=True, _run_lrt() runs in a single pass:
        # BLRT + CI bootstrap + selection rate. _validate_bootstrap()
        # will reuse these results without re-computing.
        if bootstrap:
            self.lrt_results = self._run_lrt(
                k_values=k_values,
                n_bootstraps=n_iterations,   # LCA-specific value computed above
            )
            if not self.nested_models_lrt.empty:
                self.lrt_results['nested'] = self.nested_models_lrt

            # Integrate BLRT p-values into grid_results by n_clusters (LCA-01)
            blrt_df = self.lrt_results.get('blrt')
            if (
                blrt_df is not None
                and not blrt_df.empty
                and 'blrt_p_value' in blrt_df.columns
            ):
                tested_ks = set(self.model_objects.keys())
                blrt_valid = blrt_df[
                    blrt_df['n_clusters'].apply(lambda k: (int(k) - 1) in tested_ks)
                ]
                blrt_by_k = blrt_valid.set_index('n_clusters')['blrt_p_value']
                self.grid_results['blrt_p_value'] = self.grid_results['n_clusters'].map(
                    blrt_by_k
                )
            else:
                self.grid_results['blrt_p_value'] = np.nan

            # Populate replication convergence_rate from bootstrap_stats when available (LCA-02)
            boot_stats = self.lrt_results.get('bootstrap_stats')
            if (
                boot_stats is not None
                and not boot_stats.empty
                and 'converged' in boot_stats.columns
            ):
                conv_by_k = (
                    boot_stats.groupby('n_clusters')['converged']
                    .mean()
                    .astype(float)
                )
                self.grid_results['convergence_rate'] = self.grid_results['n_clusters'].map(
                    conv_by_k
                )
        else:
            self.lrt_results = {
                'nested':          self.nested_models_lrt,
                'blrt':            None,
                'ci_bootstrap':    None,
                'bootstrap_stats': None,
                'selection_rate':  None,
            }

        return model_objects[ref_k]

    def _build_result_df(self):
        """Build class profiles DataFrame."""
        return _build_result_df(
            model=self.fitted_model,
            X=self.X,
            feature_names=self.measurement_vars,
            class_names=self.class_names  
        )

    def _calculate_metrics(self, metrics=None):
        """Calculate clustering metrics."""
        from isaric.modelevaluation.metrics import compute_clustering_metrics

        result = compute_clustering_metrics(
            self.fitted_model,
            self.X,
            None
        )

        # ============ MODEL INFO ============
        if hasattr(self, "_capture_core_runtime_versions") and callable(self._capture_core_runtime_versions):
            pkg_versions = self._capture_core_runtime_versions(overwrite=False)
        else:
            pkg_versions = dict(getattr(self, "_libraries_used", {}))

        effective_boot = bool(getattr(self, '_bootstrap', False))
        effective_n_iter = (
            getattr(self, '_effective_n_iterations', self._LCA_DEFAULT_N_ITERATIONS)
            if effective_boot
            else None
        )
        info = {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "framework": "stepmix",
            "method": "Latent Class Analysis",
            "fit_at": getattr(self, '_fit_at', None),
            "random_seed": self._random_seed,
            "N_observations": len(self.X),
            "N_variables": self.X.shape[1],
            "N_missing_values": int(self.X.isna().sum().sum()) if self.X is not None else 0,
            "missing_data_strategy": (
                "none (complete-case preprocessing required from caller; "
                "stepmix measurement='bernoulli' rejects NaN)"
            ),
            "package_versions": {
                k: pkg_versions.get(k, "not_installed")
                for k in ["rapid", "python", "stepmix", "scikit-learn", "statsmodels"]
            },
            "parameters": {
                "measurement": getattr(self.fitted_model, 'measurement', 'bernoulli'),
                "n_init": getattr(self, '_n_init', 5),
                "max_iter": getattr(self, '_max_iter', 500),
                "abs_tol": float(getattr(self.fitted_model, 'abs_tol', 1e-10)),
                "rel_tol": float(getattr(self.fitted_model, 'rel_tol', 0.0)),
                "n_clusters_requested": self.n_clusters,
                "n_clusters_tested": sorted(self.model_objects.keys()) if hasattr(self, 'model_objects') else [self.n_clusters],
                "n_clusters_reference": self.fitted_model.n_components,
                "selection_metric": getattr(self, '_selection_metric', 'BIC'),
                "bootstrap": effective_boot,
                "n_iterations": effective_n_iter,
            },
        }
        if hasattr(self.fitted_model, 'n_iter_'):
            info["reference_n_iter"] = int(self.fitted_model.n_iter_)

        # Diagnósticos do k de referência (fitted_model)
        if hasattr(self, 'grid_results') and self.grid_results is not None:
            ref_k = self.fitted_model.n_components
            row = self.grid_results[
                self.grid_results['n_clusters'] == ref_k
            ]
            if len(row) > 0:
                row = row.iloc[0]
                for col in ['relative_entropy', 'ave_pp_min',
                            'occ_k_min', 'min_mm_f', 'min_class_perc',
                            'n_par', 'dof']:
                    if col in row.index and pd.notna(row[col]):
                        info[col] = (
                            float(row[col]) if isinstance(row[col], (int, float, np.floating))
                            else row[col]
                        )

        # ── Outcome crosstab (when outcome was provided in create()) ───────
        self.outcome_crosstab_df = None
        self.outcome_test_result = None

        if self.outcome is not None and self.outcome_data is not None:
            try:
                ct, test_result = self._compute_outcome_for_solution(
                    model_k=self.fitted_model,
                    class_names=getattr(self, 'class_names', None),
                )
                self.outcome_crosstab_df = ct
                self.outcome_test_result = test_result

                if test_result is not None:
                    info["outcome_test"] = (
                        f"{test_result['test']}: "
                        f"stat={test_result['statistic']:.4f}, "
                        f"p={test_result['p_value']:.4f}"
                    )

            except Exception as e:
                info["outcome_error"] = str(e)

        if hasattr(self.fitted_model, 'converged_'):
            info["converged"] = bool(self.fitted_model.converged_)
        if 'aic' in result and result['aic'] is not None:
            info["aic"] = result['aic']
        if 'bic' in result and result['bic'] is not None:
            info["bic"] = result['bic']
        if 'entropy' in result and result['entropy'] is not None:
            info["entropy"] = result['entropy']

        # Referência: k do fitted_model (não selecionado automaticamente)
        info["reference_k"] = self.fitted_model.n_components
        info["note"] = (
            "No automatic k selection. Review grid_results and plots "
            "to decide the appropriate number of classes."
        )

        self.model_info = info

        # Atualiza plots_map com base no que foi executado
        self._update_plots_map_after_fit()

        return result

    def _cross_validate(self, k_folds=5, repetitions=1):
        """Not applicable for LCA."""
        return None

    def _calibration_curve(self):
        """Not applicable for LCA."""
        return None

    def _check_assumptions(self):
        """Not applicable for LCA."""
        return None

    def _train_test_split(self, test_size=0.2):
        """Not applicable for LCA."""
        return None

    def _validate_external(self, external_data):
        """Not applicable for LCA."""
        return None

    def _validate_bootstrap(self, n_iterations=1000):
        """
        Bootstrap confidence intervals for LCA metrics by k.

        When bootstrap=True was passed to fit(), _run_lrt() already
        computed BLRT + CIs + selection rate in a single pass inside
        _train_model(). This method reuses those results without
        re-computing to avoid redundant computation.

        If for any reason lrt_results is missing or incomplete, falls
        back to running bootstrap_stepmix per k.

        Args:
            n_iterations: Number of bootstrap samples. Only used as
                fallback when lrt_results is not already available.

        Returns:
            Dictionary with ci_by_k, selection_rate, bootstrap_stats,
            n_bootstraps, bootstrap_type. None if model_objects not found.
        """
        if not hasattr(self, 'model_objects') or not self.model_objects:
            return None

        # Reuse results already computed by _run_lrt() in _train_model()
        # when bootstrap=True — no re-computation needed
        if (hasattr(self, 'lrt_results')
                and self.lrt_results is not None
                and self.lrt_results.get('ci_bootstrap') is not None):

            ci_df    = self.lrt_results.get('ci_bootstrap')
            sel_rate = self.lrt_results.get('selection_rate')
            stats_df = self.lrt_results.get('bootstrap_stats')

            self._update_plots_map_after_fit()

            return {
                'ci_by_k':          ci_df,
                'selection_rate':   sel_rate,
                'bootstrap_stats':  stats_df,
                'n_bootstraps':     n_iterations,
                'bootstrap_type':   'parametric',
                'ci_method':        'percentile',
                'source':           'lrt_results',
            }

        # Fallback: run bootstrap independently (e.g. if called directly)
        from isaric.modelevaluation.gridsearch import (
            bootstrap_stepmix,
            bootstrap_ci_stepmix,
            bootstrap_selection_rate,
            _make_seed_sequence,
        )

        X_arr = self.X.values if isinstance(self.X, pd.DataFrame) else self.X
        k_list = sorted(self.model_objects.keys())
        k_seeds = _make_seed_sequence(self._random_seed).spawn(max(len(k_list), 1))

        bootstrap_stats_by_k = {}
        ci_rows = []

        for idx_k, k in enumerate(k_list):
            model_k = self.model_objects[k]

            # Parametric bootstrap for this k
            try:
                stats_k = bootstrap_stepmix(
                    fitted_estimator=model_k,
                    X=X_arr,
                    Y=None,
                    n_bootstrap=n_iterations,
                    parametric=True,
                    random_state=k_seeds[idx_k],
                )
                stats_k['n_clusters'] = k
                stats_k['rep'] = range(len(stats_k))
                bootstrap_stats_by_k[k] = stats_k
            except Exception:
                bootstrap_stats_by_k[k] = None

            # CI for this k
            stats_k_data = bootstrap_stats_by_k.get(k)
            if stats_k_data is not None:
                try:
                    ci_k = bootstrap_ci_stepmix(
                        fitted_estimator=model_k,
                        stats_bootstrap=stats_k_data,
                        X=X_arr,
                    )
                    ci_k['n_clusters'] = k
                    ci_rows.append(ci_k)
                except Exception:
                    pass

        # Concatenate all bootstrap stats
        valid_stats = [s for s in bootstrap_stats_by_k.values() if s is not None]
        stats_concat = (
            pd.concat(valid_stats, ignore_index=True) if valid_stats else None
        )

        ci_df = (
            pd.concat(ci_rows, ignore_index=True) if ci_rows else None
        )

        # Selection rate
        sel_rate = None
        if stats_concat is not None:
            try:
                sel_rate = bootstrap_selection_rate(
                    bootstrap_stats=stats_concat,
                    k_col='n_clusters',
                    rep_col='rep',
                )
            except Exception:
                pass

        # Update lrt_results so CI plots are available in summary()
        if not hasattr(self, 'lrt_results') or self.lrt_results is None:
            self.lrt_results = {}

        if ci_df is not None and self.lrt_results.get('ci_bootstrap') is None:
            self.lrt_results['ci_bootstrap'] = ci_df
        if sel_rate is not None and self.lrt_results.get('selection_rate') is None:
            self.lrt_results['selection_rate'] = sel_rate

        # Re-register bootstrap plots now that data is available
        self._update_plots_map_after_fit()

        return {
            'ci_by_k': ci_df,
            'selection_rate': sel_rate,
            'bootstrap_stats': stats_concat,
            'n_bootstraps': n_iterations,
            'bootstrap_type': 'parametric',
            'ci_method': 'percentile',
        }

    def _validate_sensitivity(self):
        """Not applicable for LCA."""
        return None

    def _validate_subgroups(self, subgroups):
        """Not applicable for LCA."""
        return None

    def _validate_net_benefit(self):
        """Not applicable for LCA."""
        return None

    def _run_lrt(self, k_values, n_bootstraps=100):
        """
        Run Nested LRT, paired-H0 Bootstrapped LRT (BLRT), and bootstrap CIs.

        For each k in the enumeration grid, runs isolated parametric bootstrap
        (`bootstrap_stepmix`) for CIs and selection rate. Independently, for each
        consecutive pair `(k-1, k)`, runs the paired same-sample H0 BLRT
        (`bootstrap_lrt_stepmix`), generating every bootstrap dataset exclusively
        under `model_{k-1}` and fitting fresh H0 and H1 clones to the exact same
        sample using isolated NumPy SeedSequence streams.

        Args:
            k_values: List of k tested during grid search.
            n_bootstraps: Number of bootstrap samples (default 100).

        Returns:
            Dictionary with:
            - 'nested' (DataFrame): LRT vs k-1 (chi-square).
            - 'blrt' (DataFrame): Paired-H0 BLRT p-values and replicate diagnostics.
            - 'ci_bootstrap' (DataFrame): Bootstrap CIs per k.
            - 'bootstrap_stats' (DataFrame): Full bootstrap stats per k.
            - 'selection_rate' (DataFrame): Bootstrap selection rate per metric and k.
        """
        from isaric.modelevaluation.gridsearch import (
            bootstrap_stepmix,
            bootstrap_lrt_stepmix,
            bootstrap_ci_stepmix,
            _make_seed_sequence,
        )

        results = {
            'nested': None,
            'blrt': None,
            'ci_bootstrap': None,
            'bootstrap_stats': None,
        }

        # === Nested LRT (already computed in _train_model) ===
        if hasattr(self, 'nested_models_lrt') and self.nested_models_lrt is not None:
            results['nested'] = self.nested_models_lrt

        # === Prepare data ===
        X_arr = self.X.values if isinstance(self.X, pd.DataFrame) else self.X
        k_list = sorted(self.model_objects.keys())

        if not k_list:
            return results

        # Deterministic, independent SeedSequence streams:
        # stream 0 -> per-k parametric bootstrap (CI & selection rate)
        # stream 1 -> per-pair paired-H0 BLRT
        master_ss = _make_seed_sequence(self._random_seed)
        ci_stream, blrt_stream = master_ss.spawn(2)
        ci_k_seeds = ci_stream.spawn(len(k_list))

        # === Parametric bootstrap per k (for CIs & selection_rate) ===
        bootstrap_stats_by_k = {}
        blrt_rows = []
        ci_rows = []

        for idx_k, k in enumerate(k_list):
            model_k = self.model_objects[k]
            try:
                stats_k = bootstrap_stepmix(
                    fitted_estimator=model_k,
                    X=X_arr,
                    Y=None,
                    n_bootstrap=n_bootstraps,
                    parametric=True,
                    random_state=ci_k_seeds[idx_k],
                )
                stats_k['n_clusters'] = k
                stats_k['rep'] = range(len(stats_k))
                bootstrap_stats_by_k[k] = stats_k
            except Exception:
                bootstrap_stats_by_k[k] = None

        stats_concat = pd.concat(
            [s for s in bootstrap_stats_by_k.values() if s is not None],
            ignore_index=True
        ) if any(s is not None for s in bootstrap_stats_by_k.values()) else None
        results['bootstrap_stats'] = stats_concat

        # === Bootstrap CIs per k (independent of BLRT — LCA-05) ===
        for k in k_list:
            stats_k = bootstrap_stats_by_k.get(k)
            if stats_k is None:
                continue
            model_k = self.model_objects[k]
            try:
                ci_k = bootstrap_ci_stepmix(
                    fitted_estimator=model_k,
                    stats_bootstrap=stats_k,
                    X=X_arr,
                )
                if ci_k is not None and not ci_k.empty:
                    ci_k['n_clusters'] = k
                    ci_rows.append(ci_k)
            except Exception as e:
                import warnings
                warnings.warn(
                    f"[LCA] Bootstrap CI computation failed for k={k}: {e}",
                    UserWarning,
                    stacklevel=2,
                )

        # === Paired-H0 BLRT: consecutive (k-1, k) pairs ===
        consecutive_pairs = [
            (k_list[i - 1], k_list[i])
            for i in range(1, len(k_list))
            if k_list[i] - k_list[i - 1] == 1
        ]
        blrt_pair_seeds = (
            blrt_stream.spawn(len(consecutive_pairs))
            if consecutive_pairs
            else []
        )

        for pair_idx, (k_prev, k_curr) in enumerate(consecutive_pairs):
            model_prev = self.model_objects[k_prev]
            model_curr = self.model_objects[k_curr]
            try:
                blrt_detail = bootstrap_lrt_stepmix(
                    null_model=model_prev,
                    alt_model=model_curr,
                    X=X_arr,
                    Y=None,
                    n_bootstrap=n_bootstraps,
                    random_state=blrt_pair_seeds[pair_idx],
                    return_details=True,
                    _warn_low_b=False,
                )
                blrt_rows.append({
                    'n_clusters':       k_curr,
                    'k_null':           k_prev,
                    'lr_observed':      blrt_detail['lr_observed'],
                    'blrt_p_value':     blrt_detail['p_value'],
                    'n_bootstraps':     blrt_detail['n_requested'],
                    'n_requested':      blrt_detail['n_requested'],
                    'n_valid':          blrt_detail['n_valid'],
                    'n_failed':         blrt_detail['n_failed'],
                    'n_converged_null': blrt_detail['n_converged_null'],
                    'n_converged_alt':  blrt_detail['n_converged_alt'],
                    'n_negative_lr':    blrt_detail['n_negative_lr'],
                    'conv_rate_null':   blrt_detail['conv_rate_null'],
                    'conv_rate_alt':    blrt_detail['conv_rate_alt'],
                })
            except Exception as e:
                blrt_rows.append({
                    'n_clusters':       k_curr,
                    'k_null':           k_prev,
                    'lr_observed':      np.nan,
                    'blrt_p_value':     np.nan,
                    'n_bootstraps':     n_bootstraps,
                    'n_requested':      n_bootstraps,
                    'n_valid':          0,
                    'n_failed':         n_bootstraps,
                    'n_converged_null': 0,
                    'n_converged_alt':  0,
                    'n_negative_lr':    0,
                    'conv_rate_null':   0.0,
                    'conv_rate_alt':    0.0,
                    'error':            str(e),
                })

        if blrt_rows:
            results['blrt'] = pd.DataFrame(blrt_rows)
        if ci_rows:
            results['ci_bootstrap'] = pd.concat(ci_rows, ignore_index=True)

        if results.get('bootstrap_stats') is not None:
            try:
                from isaric.modelevaluation.gridsearch import bootstrap_selection_rate
                sel_rate = bootstrap_selection_rate(
                    bootstrap_stats=results['bootstrap_stats'],
                    k_col='n_clusters',
                    rep_col='rep',
                )
                results['selection_rate'] = sel_rate
            except Exception:
                results['selection_rate'] = None

        return results

    def _get_bootstrap_ci_context(self):
        """Return (ci_df, type_label, reorder) for bootstrap CI plots."""
        if not hasattr(self, 'lrt_results') or not self.lrt_results:
            raise ValueError(
                "No bootstrap results available. "
                "Run fit(bootstrap=True) or fit(bootstrap_likelihood=True)."
            )

        ci_df = self.lrt_results.get('ci_bootstrap')
        if ci_df is None or (hasattr(ci_df, 'empty') and ci_df.empty):
            raise ValueError(
                "No bootstrap CI data found in lrt_results. "
                "Run fit(bootstrap=True) or fit(bootstrap_likelihood=True)."
            )

        ci_method = None
        if 'ci_method' in ci_df.columns:
            methods = ci_df['ci_method'].dropna().unique().tolist()
            if len(methods) == 1:
                ci_method = str(methods[0]).strip().lower()

        if ci_method == 'percentile' or ci_method is None:
            type_label = 'Parametric Percentile'
        else:
            type_label = f"Parametric {ci_method.replace('_', ' ').title()}"

        reorder = getattr(self, '_display_reorder', None)
        return ci_df, type_label, reorder

    def _bootstrap_metrics_ic(self, backend="plotly", k: Optional[int] = None):
        """
        Bootstrap CI plot for LCA Information Criteria (AIC, BIC, CAIC, SABIC).

        Requires bootstrap=True in fit(). Always displays the full enumeration.
        """
        from isaric.visualization.lineplots import bootstrap_metrics_ic_plot

        ci_df, type_label, reorder = self._get_bootstrap_ci_context()
        return bootstrap_metrics_ic_plot(
            ci_df=ci_df,
            x_col='n_clusters',
            xaxis_title='Number of Classes (k)',
            bootstrap_type_label=type_label,
            reorder=reorder,
            backend=backend,
        )

    def _bootstrap_metrics_entropy(self, backend="plotly", k: Optional[int] = None):
        """
        Two-panel bootstrap CI plot for LCA Entropy and Relative Entropy.

        Requires bootstrap=True in fit(). Always displays the full enumeration.
        """
        from isaric.visualization.lineplots import bootstrap_metrics_entropy_plot

        ci_df, type_label, reorder = self._get_bootstrap_ci_context()
        return bootstrap_metrics_entropy_plot(
            ci_df=ci_df,
            x_col='n_clusters',
            xaxis_title='Number of Classes (k)',
            bootstrap_type_label=type_label,
            reorder=reorder,
            backend=backend,
        )

    def _selection_rate(self, backend="plotly", k: Optional[int] = None):
        """Plot bootstrap selection rate per metric and k (full enumeration)."""
        from isaric.visualization.lineplots import selection_rate_plot

        if not hasattr(self, 'lrt_results') or not self.lrt_results:
            raise ValueError("Run fit(grid_search=True) first.")

        sel_rate = self.lrt_results.get('selection_rate')
        if sel_rate is None or sel_rate.empty:
            raise ValueError("No selection rate results available.")

        return selection_rate_plot(
            selection_rate_df=sel_rate,
            x_col="n_clusters",
            title="Bootstrap Selection Rate by Number of Classes",
            xaxis_title="Number of Classes (k)",
            yaxis_title="Selection Rate (%)",
            backend=backend
        )

    def _crosstab(
        self,
        backend: str = "plotly",
        k: Optional[int] = None,
        mode: str = "exploratory",
    ):
        """Generate crosstab heatmap between classes and outcome for reference, exploratory, or selected k."""
        from isaric.visualization.heatmaps import crosstab_heatmap

        if self.outcome is None or self.outcome_data is None:
            raise ValueError(
                "No outcome column was provided. "
                "Pass `outcome=<column_name>` in create()."
            )

        sol = self._resolve_k_solution(k, mode=mode)
        pred = sol["model"].predict(self.X)
        class_names = sol["class_names"]
        target_k = sol["k"]

        if class_names and len(class_names) == target_k:
            class_labels = [class_names[int(c)] for c in pred]
        else:
            class_labels = [f"Class_{int(c)+1}" for c in pred]

        df = pd.DataFrame({
            'class':   class_labels,
            'outcome': self.outcome_data.values,
        })
        ct = pd.crosstab(df['class'], df['outcome']).sort_index()

        return crosstab_heatmap(
            crosstab=ct,
            title=f"Crosstab: Classes vs {self.outcome} ({sol['label_tag']})",
            normalize=True,
            backend=backend
        )

    # ======================================================================
    # LCA-SPECIFIC SUMMARY & K-RESOLUTION HELPERS (GEN-03, LCA-06, LCA-07, LCA-08)
    # ======================================================================

    def _resolve_k_solution(
        self,
        k: Optional[int] = None,
        mode: str = "exploratory",
    ) -> dict:
        """
        Resolve and validate a fitted LCA class solution without mutating model state.

        When k is None, resolves the active reference solution (self.fitted_model).
        When k is an integer, validates that k was fitted during enumeration and
        retrieves the corresponding StepMix estimator from self.model_objects.

        Args:
            k: Optional integer number of latent classes to inspect or select.
            mode: Resolution role when k is provided:
                - 'exploratory' (default): temporary exploration via summary(k=N).
                - 'selected': formal scientific selection via decide(selected=True, k=N).
                - 'reference': reference solution (used when k is None).

        Returns:
            Dictionary containing the immutable presentation context for k:
            - k (int): Resolved number of classes.
            - ref_k (int): Reference model number of classes.
            - available_ks (List[int]): Sorted list of all fitted k values.
            - is_exploratory (bool): True when exploring k via summary(k=N).
            - is_selected (bool): True when resolved from a formal decision.
            - solution_role (str): 'reference', 'exploratory', or 'selected'.
            - model (StepMix): Fitted StepMix estimator for k.
            - class_names (Optional[List[str]]): Display names if applicable to k.
            - profiles_df (pd.DataFrame): Class profile table of shape (k, n_vars).
            - grid_row (Optional[pd.Series]): Row from grid_results for k.
            - metrics (dict): Fit metrics for k extracted from grid_results.
            - ave_pp_row (Optional[pd.Series]): Row from DiagClass['ave_pp'] for k.
            - occ_row (Optional[pd.Series]): Row from DiagClass['occ_ratios'] for k.
            - label_tag (str): Human-readable label ('Reference k=...', 'Exploratory k=...', or 'Selected k=...').

        Raises:
            ValueError: If model is not fitted, k is not a valid integer (or is bool),
                or k is not in self.model_objects.
        """
        caller_name = "decide" if mode == "selected" else "summary"
        self._check_state(self._STATE_FITTED, caller_name)
        if (
            self.fitted_model is None
            or not hasattr(self, "model_objects")
            or not self.model_objects
        ):
            raise ValueError(
                f"LCA model has no fitted class solutions. Call fit() before {caller_name}()."
            )

        ref_k = int(self.fitted_model.n_components)
        available_ks = sorted(int(kk) for kk in self.model_objects.keys())

        if k is not None:
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                raise ValueError(
                    f"Parameter 'k' must be an integer (not {type(k).__name__}). "
                    f"Received: {k!r}. Available fitted k values: {available_ks}."
                )
            target_k = int(k)
            if target_k < 1 or target_k not in self.model_objects:
                raise ValueError(
                    f"Requested k={target_k} is not available in the fitted LCA solutions. "
                    f"Available fitted k values: {available_ks}."
                )
            is_selected = (mode == "selected")
            is_exploratory = not is_selected
            solution_role = "selected" if is_selected else "exploratory"
            model_k = self.model_objects[target_k]
        else:
            target_k = ref_k
            is_selected = False
            is_exploratory = False
            solution_role = "reference"
            model_k = self.fitted_model

        # Apply custom class_names only when length matches target_k and solution is reference or selected
        effective_class_names = (
            list(self.class_names)
            if (
                (target_k == ref_k or is_selected)
                and self.class_names is not None
                and len(self.class_names) == target_k
            )
            else None
        )

        if (
            solution_role == "reference"
            and self.result_df is not None
            and len(self.result_df) == target_k
            and (
                effective_class_names is None
                or list(self.result_df.index) == effective_class_names
            )
        ):
            profiles_df = self.result_df
        else:
            profiles_df = _build_result_df(
                model=model_k,
                X=self.X,
                feature_names=self.measurement_vars,
                class_names=effective_class_names,
            )

        grid_row = None
        if hasattr(self, "grid_results") and self.grid_results is not None:
            matched = self.grid_results[self.grid_results["n_clusters"] == target_k]
            if not matched.empty:
                grid_row = matched.iloc[0]

        metrics_dict = {}
        if grid_row is not None:
            for col_key, out_key in [
                ("n_clusters", "n_clusters"),
                ("LL", "ll"),
                ("AIC", "aic"),
                ("BIC", "bic"),
                ("CAIC", "caic"),
                ("SABIC", "sabic"),
                ("entropy", "entropy"),
                ("relative_entropy", "relative_entropy"),
                ("ave_pp_min", "ave_pp_min"),
                ("occ_k_min", "occ_k_min"),
                ("min_mm_f", "min_mm_f"),
                ("min_class_perc", "min_class_perc"),
                ("n_par", "n_par"),
                ("dof", "dof"),
                ("converged", "converged"),
                ("lrt_statistic", "lrt_statistic"),
                ("lrt_dof_diff", "lrt_dof_diff"),
                ("lrt_p_value", "lrt_p_value"),
                ("blrt_p_value", "blrt_p_value"),
            ]:
                if col_key in grid_row.index and pd.notna(grid_row[col_key]):
                    val = grid_row[col_key]
                    if isinstance(val, (bool, np.bool_)):
                        metrics_dict[out_key] = bool(val)
                    elif isinstance(val, (int, np.integer)):
                        metrics_dict[out_key] = int(val)
                    elif isinstance(val, (float, np.floating)):
                        metrics_dict[out_key] = float(val)
                    else:
                        metrics_dict[out_key] = val
        elif self.metrics:
            metrics_dict = dict(self.metrics)

        ave_pp_row = None
        occ_row = None
        if hasattr(self, "DiagClass") and self.DiagClass:
            ave_df = self.DiagClass.get("ave_pp")
            if ave_df is not None and target_k in ave_df.index:
                ave_pp_row = ave_df.loc[target_k]
            occ_df = self.DiagClass.get("occ_ratios")
            if occ_df is not None and target_k in occ_df.index:
                occ_row = occ_df.loc[target_k]

        if is_selected:
            label_tag = f"Selected k={target_k}"
        elif is_exploratory:
            label_tag = f"Exploratory k={target_k}"
        else:
            label_tag = f"Reference k={ref_k}"

        return {
            "k": target_k,
            "ref_k": ref_k,
            "available_ks": available_ks,
            "is_exploratory": is_exploratory,
            "is_selected": is_selected,
            "solution_role": solution_role,
            "model": model_k,
            "class_names": effective_class_names,
            "profiles_df": profiles_df,
            "grid_row": grid_row,
            "metrics": metrics_dict,
            "ave_pp_row": ave_pp_row,
            "occ_row": occ_row,
            "label_tag": label_tag,
        }

    def _resolve_report_solution(self) -> dict:
        """
        Resolve the LCA class solution to be used by report() and save() (LCA-08).

        - If a formal decision with selected=True and a valid fitted k exists in
          self._decision, resolves that selected k solution (mode='selected').
        - Otherwise (no decision, selected=False, or selected=True without k),
          falls back to the reference solution (mode='reference') and records
          the exact decision_status ('undecided', 'rejected', or 'selected_reference').
        """
        decision = getattr(self, "_decision", None)
        selected_k = None
        decision_status = "undecided"

        if isinstance(decision, dict):
            is_sel = bool(decision.get("selected", False))
            dec_k = decision.get("k", None)
            if is_sel and dec_k is not None:
                selected_k = int(dec_k)
                decision_status = "selected_k"
            elif is_sel and dec_k is None:
                decision_status = "selected_reference"
            else:
                decision_status = "rejected"

        if selected_k is not None:
            sol = self._resolve_k_solution(selected_k, mode="selected")
        else:
            sol = self._resolve_k_solution(None, mode="reference")

        sol["selected_k"] = selected_k
        sol["decision_status"] = decision_status
        sol["prevalence_df"] = self._build_class_prevalence_df(sol, is_short=False)

        if self.outcome is not None and self.outcome_data is not None:
            if (
                sol["solution_role"] == "reference"
                and hasattr(self, "outcome_crosstab_df")
                and self.outcome_crosstab_df is not None
            ):
                ct_df = self.outcome_crosstab_df
                test_res = getattr(self, "outcome_test_result", None)
            else:
                ct_df, test_res = self._compute_outcome_for_solution(
                    model_k=sol["model"],
                    class_names=sol["class_names"],
                )
            sol["outcome_crosstab_df"] = ct_df
            sol["outcome_test_result"] = test_res
        else:
            sol["outcome_crosstab_df"] = None
            sol["outcome_test_result"] = None

        return sol

    def _render_report_plot(
        self,
        plot_name: str,
        backend: str = "matplotlib",
        solution: Optional[dict] = None,
    ):
        """
        Render a registered plot in plots_map using the report solution context (LCA-08).

        Class-specific plots (radar_plot, profile_heatmap, cluster_distribution,
        crosstab) use the formally selected k when available (or reference k otherwise).
        Class-enumeration plots always display the complete enumeration across all k.
        """
        if plot_name not in self.plots_map:
            raise ValueError(f"Unknown plot: {plot_name}")

        sol = solution if solution is not None else self._resolve_report_solution()
        plot_fn = self.plots_map[plot_name]
        class_specific_plots = {
            "profile_heatmap",
            "cluster_distribution",
            "radar_plot",
            "crosstab",
        }
        if sol["is_selected"] and plot_name in class_specific_plots:
            return plot_fn(backend=backend, k=sol["k"], mode="selected")
        return plot_fn(backend=backend)

    def _render_pdf_radar_plots(
        self,
        solution: Optional[dict] = None,
    ) -> list:
        """
        Generate separate static Matplotlib radar plots for each latent class in PDF reports (QA Problem 7).

        Uses the already-resolved report solution (selected k or reference k) without
        modifying selected-k resolution rules or interactive summary() radar plots.
        """
        from isaric.visualization.heatmaps import lca_individual_radar_plots

        sol = solution if solution is not None else self._resolve_report_solution()
        model_k = sol.get("model")
        prevalences = (
            [float(w) for w in np.asarray(model_k.weights_).ravel()]
            if model_k is not None and hasattr(model_k, "weights_")
            else None
        )
        return lca_individual_radar_plots(
            class_profiles=sol["profiles_df"],
            solution_label=sol["label_tag"],
            class_names=sol["class_names"],
            prevalences=prevalences,
        )

    def _render_pdf_report_plot(
        self,
        plot_name: str,
        solution: Optional[dict] = None,
    ):
        """
        Render a registered plot specifically for static PDF report generation.

        For 'radar_plot', returns a list of k individual class radar figures
        (one per latent class) for readability across any k (e.g. k=1, 3, 4, 10).
        For all other plots, delegates to _render_report_plot(..., backend='matplotlib').
        """
        if plot_name not in self.plots_map:
            raise ValueError(f"Unknown plot: {plot_name}")
        if plot_name == "radar_plot":
            return self._render_pdf_radar_plots(solution=solution)
        return self._render_report_plot(
            plot_name,
            backend="matplotlib",
            solution=solution,
        )

    def _compute_outcome_for_solution(
        self,
        model_k: StepMix,
        class_names: Optional[List[str]] = None,
    ) -> Tuple[Optional[pd.DataFrame], Optional[dict]]:
        """
        Compute row-normalized outcome crosstab and hypothesis test for a fitted StepMix model
        without mutating cached reference outcome attributes.
        """
        if self.outcome is None or self.outcome_data is None:
            return None, None

        from scipy import stats as sps

        pred = model_k.predict(self.X)
        k_val = int(model_k.n_components)
        if class_names and len(class_names) == k_val:
            class_labels = [class_names[int(c)] for c in pred]
        else:
            class_labels = [f"Class_{int(c)+1}" for c in pred]

        df_ct = pd.DataFrame({"class": class_labels, "outcome": self.outcome_data.values})
        ct = pd.crosstab(df_ct["class"], df_ct["outcome"], normalize="index").round(4)
        ct_counts = pd.crosstab(df_ct["class"], df_ct["outcome"])

        if k_val < 2 or ct_counts.shape[0] < 2:
            return ct, None

        outcome_is_categorical = (
            not pd.api.types.is_numeric_dtype(self.outcome_data)
            or self.outcome_data.nunique() <= 10
        )

        test_result = None
        if outcome_is_categorical:
            if (
                ct_counts.shape[0] >= 2
                and ct_counts.shape[1] >= 2
                and (ct_counts.sum(axis=1) > 0).all()
                and (ct_counts.sum(axis=0) > 0).all()
            ):
                chi2, p, dof, _ = sps.chi2_contingency(ct_counts)
                test_result = {
                    "test": "chi-square",
                    "statistic": float(chi2),
                    "p_value": float(p),
                    "dof": int(dof),
                }
        else:
            groups = []
            for c in sorted(set(pred)):
                vals = pd.Series(self.outcome_data.values[pred == c]).dropna().values
                if len(vals) > 0:
                    groups.append(vals)
            total_n = sum(len(g) for g in groups)
            if len(groups) >= 2 and total_n > len(groups):
                f_stat, p = sps.f_oneway(*groups)
                if np.isfinite(f_stat) and np.isfinite(p):
                    test_result = {
                        "test": "ANOVA",
                        "statistic": float(f_stat),
                        "p_value": float(p),
                    }

        return ct, test_result

    def _build_indicator_frequency_df(
        self,
        data: Optional[pd.DataFrame] = None,
        measurement_vars: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Build frequency table of binary measurement indicators.

        For each indicator, computes:
        - N_Valid: number of non-missing observations.
        - N_Missing: number of missing (NaN) observations.
        - Positive_n: number of positive (== 1) observations among N_Valid.
        - Positive_%: percentage of positive observations using N_Valid as
          denominator (missing values are never treated as zeros).

        If a column contains non-binary values, Positive_n and Positive_%
        are set to NaN to avoid misleading binary prevalence calculations.
        """
        df_source = data if data is not None else self.X
        vars_list = measurement_vars if measurement_vars is not None else self.measurement_vars

        valid_binary = {0, 1, 0.0, 1.0, True, False}
        rows = []
        has_non_binary = False

        for col in vars_list:
            if col not in df_source.columns:
                continue
            s = df_source[col]
            n_valid = int(s.notna().sum())
            n_missing = int(s.isna().sum())
            s_valid = s.dropna()
            unique_vals = set(s_valid.unique())
            is_binary = unique_vals.issubset(valid_binary)

            if is_binary and n_valid > 0:
                pos_n = int((s_valid == 1).sum())
                pos_pct = float(pos_n / n_valid * 100.0)
                note = ""
            elif not is_binary:
                has_non_binary = True
                pos_n = np.nan
                pos_pct = np.nan
                note = "Non-binary values detected; binary prevalence omitted"
            else:
                pos_n = np.nan
                pos_pct = np.nan
                note = "All observations missing"

            row_dict = {
                "Indicator": col,
                "N_Valid": n_valid,
                "N_Missing": n_missing,
                "Positive_n": pos_n,
                "Positive_%": round(pos_pct, 2) if pd.notna(pos_pct) else np.nan,
            }
            if has_non_binary:
                row_dict["Note"] = note
            rows.append(row_dict)

        df_freq = pd.DataFrame(rows)
        if not has_non_binary and "Note" in df_freq.columns:
            df_freq = df_freq.drop(columns=["Note"])
        return df_freq

    def _build_solution_fit_metrics_df(
        self,
        solution: dict,
        is_short: bool = False,
    ) -> Optional[pd.DataFrame]:
        """Build 1-row fit metrics DataFrame for the resolved k solution."""
        grid_row = solution.get("grid_row")
        if grid_row is None:
            return None

        candidate_cols = (
            ["n_clusters", "AIC", "BIC", "SABIC", "entropy", "relative_entropy"]
            if is_short
            else ["n_clusters", "LL", "AIC", "BIC", "CAIC", "SABIC", "entropy", "relative_entropy"]
        )
        metric_cols = [
            c for c in candidate_cols
            if c in grid_row.index and pd.notna(grid_row[c])
        ]
        if not metric_cols:
            return None
        return pd.DataFrame([grid_row[metric_cols].to_dict()])

    def _build_class_prevalence_df(
        self,
        solution: dict,
        is_short: bool = False,
    ) -> Optional[pd.DataFrame]:
        """Build class prevalence and classification diagnostics (AvePP, OCC) DataFrame for k."""
        model_k = solution.get("model")
        if model_k is None or not hasattr(model_k, "weights_"):
            return None

        weights = model_k.weights_
        n_obs = len(self.X) if self.X is not None else 0
        profiles_df = solution.get("profiles_df")
        class_labels = (
            list(profiles_df.index)
            if profiles_df is not None and len(profiles_df) == len(weights)
            else [f"Class_{i+1}" for i in range(len(weights))]
        )
        ave_pp_row = None if is_short else solution.get("ave_pp_row")
        occ_row = None if is_short else solution.get("occ_row")

        class_rows = []
        for idx, (lbl, w) in enumerate(zip(class_labels, weights)):
            col_key = f"Class_{idx+1}"
            row_entry = {
                "Class": lbl,
                "Prevalence": round(float(w), 4),
                "Prevalence_%": round(float(w * 100.0), 2),
                "Est_N": int(round(float(w) * n_obs)),
            }
            if ave_pp_row is not None and col_key in ave_pp_row.index:
                val_pp = ave_pp_row[col_key]
                row_entry["AvePP"] = round(float(val_pp), 4) if pd.notna(val_pp) else np.nan
            if occ_row is not None and col_key in occ_row.index:
                val_occ = occ_row[col_key]
                row_entry["OCC"] = round(float(val_occ), 4) if pd.notna(val_occ) else np.nan
            class_rows.append(row_entry)

        return pd.DataFrame(class_rows)

    def _print_lca_metadata_section(
        self,
        solution: dict,
        is_short: bool,
        width: int = 80,
    ) -> None:
        """Display Section A: MODEL INFORMATION metadata."""
        if not hasattr(self, "model_info") or not self.model_info:
            return

        print("=" * width)
        print("MODEL INFORMATION")
        print("=" * width)

        def _fmt_info(v):
            if isinstance(v, float):
                return f"{v:.4f}"
            if isinstance(v, dict):
                parts = [f"{kk}={vv}" for kk, vv in v.items() if vv is not None]
                return " | ".join(parts)
            return str(v)

        display_info = dict(self.model_info)
        if solution["is_exploratory"]:
            target_k = solution["k"]
            ref_k = solution["ref_k"]
            display_info["exploratory_k"] = target_k
            display_info["note"] = (
                f"Exploring k={target_k} solution (reference k={ref_k} "
                f"remains unchanged; k={target_k} is NOT formally selected)."
            )

        short_info_keys = {
            "model_id",
            "model_type",
            "framework",
            "method",
            "random_seed",
            "N_observations",
            "N_variables",
            "missing_data_strategy",
            "parameters",
            "reference_k",
            "exploratory_k",
            "converged",
            "note",
        }
        info_rows = [
            {"Key": key, "Value": _fmt_info(val)}
            for key, val in display_info.items()
            if val is not None and (not is_short or key in short_info_keys)
        ]
        info_df = pd.DataFrame(info_rows, columns=["Key", "Value"])
        print(info_df.to_string(index=False))
        print()

    def _print_lca_indicator_frequency_section(
        self,
        is_short: bool,
        width: int = 80,
    ) -> None:
        """Display Section B: BINARY INDICATOR FREQUENCY TABLE."""
        if self.X is None or not self.measurement_vars:
            return

        print("=" * width)
        print("BINARY INDICATOR FREQUENCY TABLE")
        print("=" * width)
        freq_df = self._build_indicator_frequency_df()
        if (
            is_short
            and "N_Missing" in freq_df.columns
            and (freq_df["N_Missing"] == 0).all()
        ):
            freq_df = freq_df.drop(columns=["N_Missing"])
        print(freq_df.to_string(index=False))
        print()

    def _print_lca_enumeration_section(
        self,
        is_short: bool,
        width: int = 80,
    ) -> None:
        """Display Section C: GRID SEARCH RESULTS (CLASS ENUMERATION)."""
        if not hasattr(self, "grid_results") or self.grid_results is None:
            return

        print("=" * width)
        print("GRID SEARCH RESULTS (CLASS ENUMERATION)")
        print("=" * width)
        grid_display = self.grid_results
        if "convergence_rate" in grid_display.columns:
            conv_vals = grid_display["convergence_rate"].dropna()
            if conv_vals.empty or (conv_vals == 1.0).all():
                grid_display = grid_display.drop(columns=["convergence_rate"])
        if is_short:
            short_grid_cols = [
                c for c in [
                    "n_clusters",
                    "LL",
                    "AIC",
                    "BIC",
                    "SABIC",
                    "entropy",
                    "relative_entropy",
                    "converged",
                    "convergence_rate",
                    "lrt_p_value",
                    "blrt_p_value",
                ]
                if c in grid_display.columns
            ]
            grid_display = grid_display[short_grid_cols]
        print(grid_display.to_string(index=False))
        if "occ_k_min" in grid_display.columns:
            print(
                "  Note: ave_pp_min = minimum Average Posterior Probability; "
                "occ_k_min = minimum Odds of Correct Classification (OCC)"
            )
        print()

    def _print_lca_convergence_section(
        self,
        solution: dict,
        width: int = 80,
    ) -> None:
        """Display Section D: CONVERGENCE DIAGNOSTICS."""
        ref_k = solution["ref_k"]
        target_k = solution["k"]
        model_k = solution["model"]

        print("=" * width)
        print("CONVERGENCE DIAGNOSTICS")
        print("=" * width)
        n_init = getattr(self, "_n_init", 5)
        max_iter = getattr(self, "_max_iter", 500)
        print(f"  EM settings             : n_init={n_init}, max_iter={max_iter}")
        if (
            hasattr(self, "grid_results")
            and self.grid_results is not None
            and "converged" in self.grid_results.columns
        ):
            g_conv = self.grid_results[["n_clusters", "converged"]]
            conv_ks = g_conv.loc[g_conv["converged"] == True, "n_clusters"].astype(int).tolist()
            fail_ks = g_conv.loc[g_conv["converged"] != True, "n_clusters"].astype(int).tolist()
            print(f"  Enumeration converged   : {len(conv_ks)}/{len(g_conv)} models (k={conv_ks})")
            if fail_ks:
                print(f"  Non-converged k         : {fail_ks}")

        ref_conv = getattr(self.fitted_model, "converged_", None)
        ref_n_iter = getattr(self.fitted_model, "n_iter_", None)
        iter_note = f" (EM iterations={int(ref_n_iter)})" if ref_n_iter is not None else ""
        print(f"  Reference model (k={ref_k}) : converged={bool(ref_conv)}{iter_note}")

        if solution["is_exploratory"]:
            exp_conv = getattr(model_k, "converged_", None)
            exp_n_iter = getattr(model_k, "n_iter_", None)
            exp_iter_note = f" (EM iterations={int(exp_n_iter)})" if exp_n_iter is not None else ""
            print(f"  Exploratory model (k={target_k}) : converged={bool(exp_conv)}{exp_iter_note}")

        if (
            getattr(self, "_bootstrap", False)
            and hasattr(self, "grid_results")
            and self.grid_results is not None
            and "convergence_rate" in self.grid_results.columns
        ):
            conv_rates = self.grid_results[["n_clusters", "convergence_rate"]].dropna()
            if not conv_rates.empty and (conv_rates["convergence_rate"] < 1.0).any():
                rates_str = ", ".join(
                    f"k={int(r['n_clusters'])}: {float(r['convergence_rate']):.2%}"
                    for _, r in conv_rates.iterrows()
                )
                print(f"  Bootstrap convergence_rate : {rates_str}")

        if (
            getattr(self, "_bootstrap", False)
            and hasattr(self, "lrt_results")
            and isinstance(self.lrt_results, dict)
        ):
            blrt_df = self.lrt_results.get("blrt")
            if (
                blrt_df is not None
                and not blrt_df.empty
                and {"n_clusters", "n_valid", "n_requested"}.issubset(blrt_df.columns)
            ):
                blrt_parts = []
                for _, r in blrt_df.iterrows():
                    k_alt = int(r["n_clusters"])
                    k_null = int(r["k_null"]) if "k_null" in r.index and pd.notna(r["k_null"]) else k_alt - 1
                    n_val = int(r["n_valid"])
                    n_req = int(r["n_requested"])
                    n_neg = int(r["n_negative_lr"]) if "n_negative_lr" in r.index and pd.notna(r["n_negative_lr"]) else 0
                    extra = f", neg_lr={n_neg}" if n_neg > 0 else ""
                    blrt_parts.append(f"{k_null}->{k_alt}: {n_val}/{n_req}{extra}")
                print(f"  BLRT valid replicates   : {', '.join(blrt_parts)}")
        print()

    def _print_lca_solution_results_section(
        self,
        solution: dict,
        is_short: bool,
        width: int = 80,
    ) -> None:
        """Display Section E: Fit metrics, class prevalence/diagnostics, and profiles for k."""
        target_k = solution["k"]
        ref_k = solution["ref_k"]
        is_exploratory = solution["is_exploratory"]
        profiles_df = solution["profiles_df"]

        print("=" * width)
        if is_exploratory:
            print(f"EXPLORATORY MODEL RESULTS (k={target_k} — Reference k={ref_k})")
            print("=" * width)
            print(
                f"Note: Exploring k={target_k} solution. Reference model remains "
                f"k={ref_k} (no formal model selection performed)."
            )
            mode_prefix = "Exploratory Model"
        else:
            print(f"REFERENCE MODEL RESULTS (Reference k = {ref_k} — Not Automatically Selected)")
            print("=" * width)
            print(
                f"Note: k={ref_k} is the reference model pointer from create(), "
                f"not an automatically selected optimal solution."
            )
            mode_prefix = "Reference Model"
        print()

        # E1. Fit Metrics for target_k
        metrics_df = self._build_solution_fit_metrics_df(solution, is_short=is_short)
        if metrics_df is not None:
            print(f"--- {mode_prefix} Fit Metrics (k={target_k}) ---")
            print(metrics_df.to_string(index=False))
            print()

        # E2. Class Prevalence & Classification Diagnostics (AvePP, OCC)
        prevalence_df = self._build_class_prevalence_df(solution, is_short=is_short)
        if prevalence_df is not None:
            print(f"--- {mode_prefix} Class Prevalence & Diagnostics (k={target_k}) ---")
            print(prevalence_df.to_string(index=False))
            if "OCC" in prevalence_df.columns:
                print(
                    "  Note: AvePP = Average Posterior Probability; "
                    "OCC = Odds of Correct Classification (OCC)"
                )
            print()

        # E3. Item-Response Probabilities (Class Profiles)
        if profiles_df is not None:
            print(f"--- Item-Response Probabilities (Class Profiles, {solution['label_tag']}) ---")
            prof_display = profiles_df.round(3).copy() if is_short else profiles_df.copy()
            prof_display.insert(0, "Class", list(prof_display.index))
            print(prof_display.to_string(index=False))
            print()

    def _print_lca_outcome_section(
        self,
        solution: dict,
        width: int = 80,
    ) -> None:
        """Display Section F: OUTCOME BY CLASS for the reference or exploratory k."""
        if self.outcome is None or self.outcome_data is None:
            return

        is_exploratory = solution["is_exploratory"]
        target_k = solution["k"]
        ref_k = solution["ref_k"]

        if (
            not is_exploratory
            and hasattr(self, "outcome_crosstab_df")
            and self.outcome_crosstab_df is not None
        ):
            ct_df = self.outcome_crosstab_df
            test_res = getattr(self, "outcome_test_result", None)
        else:
            ct_df, test_res = self._compute_outcome_for_solution(
                model_k=solution["model"],
                class_names=solution["class_names"],
            )

        if ct_df is None:
            return

        outcome_name = getattr(self, "outcome", "outcome")
        header_k_label = (
            f"Exploratory k = {target_k}"
            if is_exploratory
            else f"Reference k = {ref_k}"
        )
        print("=" * width)
        print(f"OUTCOME BY CLASS — {outcome_name} ({header_k_label})")
        print("=" * width)
        print(ct_df.to_string())
        if test_res:
            print(
                f"\n  {test_res.get('test', '')}: "
                f"statistic={test_res.get('statistic', float('nan')):.4f}, "
                f"p-value={test_res.get('p_value', float('nan')):.4f}"
            )
        else:
            print("\n  Statistical test: not applicable (single class or insufficient observations)")
        print()

    def _summary_model_specific(
        self,
        table_format: str = "full",
        k: Optional[int] = None,
    ) -> None:
        """
        Display LCA-specific summary sections (GEN-03, LCA-06, LCA-07).

        Presents in coherent analytical order:
        A. Model Metadata (MODEL INFORMATION)
        B. Binary Indicator Frequency Table
        C. Class Enumeration Results (GRID SEARCH RESULTS)
        D. Convergence Diagnostics
        E. Class-Specific Model Results (Reference k or Exploratory k)
        F. Outcome Crosstab & LCA Diagnostic Notes (when applicable)
        """
        width = 80
        is_short = (table_format == "short")
        solution = self._resolve_k_solution(k)

        self._print_lca_metadata_section(solution, is_short=is_short, width=width)
        self._print_lca_indicator_frequency_section(is_short=is_short, width=width)
        self._print_lca_enumeration_section(is_short=is_short, width=width)
        self._print_lca_convergence_section(solution, width=width)
        self._print_lca_solution_results_section(solution, is_short=is_short, width=width)
        self._print_lca_outcome_section(solution, width=width)

    # ======================================================================
    # PLOT METHODS (CALLED BY plots_map)
    # ======================================================================

    def _profile_heatmap(
        self,
        backend: str = "plotly",
        k: Optional[int] = None,
        mode: str = "exploratory",
    ):
        """Generate LCA class profiles heatmap for the reference, exploratory, or selected k."""
        from isaric.visualization.heatmaps import lca_profile_heatmap

        sol = self._resolve_k_solution(k, mode=mode)
        return lca_profile_heatmap(
            sol["profiles_df"],
            n_clusters=None,
            title=f"LCA Class Profiles ({sol['label_tag']})",
            backend=backend
        )
    
    def _cluster_distribution(
        self,
        backend: str = "plotly",
        k: Optional[int] = None,
        mode: str = "exploratory",
    ):
        """Generate cluster distribution bar plot for the reference, exploratory, or selected k."""
        from isaric.visualization.barplots import simple_bar_plot

        sol = self._resolve_k_solution(k, mode=mode)
        pred = sol["model"].predict(self.X)
        class_labels = list(sol["profiles_df"].index)
        counts = [int((pred == i).sum()) for i in range(sol["k"])]
        cluster_df = pd.DataFrame({
            'Class': class_labels,
            'Count': counts,
        })

        return simple_bar_plot(
            cluster_df,
            x_col='Class',
            y_col='Count',
            title=f"Latent Class Distribution ({sol['label_tag']})",
            backend=backend
        )

    def _radar_plot(
        self,
        backend: str = "plotly",
        k: Optional[int] = None,
        mode: str = "exploratory",
    ):
        """Generate LCA radar plot for the reference, exploratory, or selected k."""
        from isaric.visualization.heatmaps import lca_radar_plot

        sol = self._resolve_k_solution(k, mode=mode)
        return lca_radar_plot(
            sol["profiles_df"],
            n_clusters=None,
            title=f"LCA Class Profiles — Radar ({sol['label_tag']})",
            class_names=sol["class_names"],
            backend=backend
        )

    def _plot_enumeration_curve(
        self,
        metrics: List[str],
        title: str,
        yaxis_title: str,
        plot_label: str,
        backend: str = "plotly",
    ):
        """Render a class-enumeration line plot across all fitted k values in grid_results."""
        from isaric.visualization.lineplots import grid_search_metric_plot

        if not hasattr(self, "grid_results") or self.grid_results is None:
            raise ValueError(
                f"{plot_label} requires grid search. "
                f"Call fit(grid_search=True) or fit(param_grid={{...}})."
            )

        return grid_search_metric_plot(
            grid_results=self.grid_results,
            metrics=metrics,
            x_col="n_clusters",
            convergence_col="converged",
            title=title,
            xaxis_title="Number of Classes (k)",
            yaxis_title=yaxis_title,
            backend=backend,
        )

    def _information_criteria(self, backend="plotly", k: Optional[int] = None):
        """Generate information criteria plot from grid search results (full enumeration)."""
        return self._plot_enumeration_curve(
            metrics=["AIC", "BIC", "CAIC", "SABIC"],
            title="Information Criteria by Number of Classes",
            yaxis_title="Information Criteria Value",
            plot_label="Information criteria plot",
            backend=backend,
        )

    def _ll_curve(self, backend="plotly", k: Optional[int] = None):
        """Generate LL vs k curve from grid search results (full enumeration)."""
        return self._plot_enumeration_curve(
            metrics=["LL"],
            title="Log-Likelihood by Number of Classes",
            yaxis_title="Log-Likelihood",
            plot_label="LL curve",
            backend=backend,
        )

    def _entropy_curve(self, backend="plotly", k: Optional[int] = None):
        """Generate entropy vs k curve (full enumeration)."""
        return self._plot_enumeration_curve(
            metrics=["entropy"],
            title="Entropy by Number of Classes",
            yaxis_title="Entropy",
            plot_label="Entropy curve",
            backend=backend,
        )

    def _relative_entropy_curve(self, backend="plotly", k: Optional[int] = None):
        """Generate relative entropy vs k curve (full enumeration)."""
        return self._plot_enumeration_curve(
            metrics=["relative_entropy"],
            title="Relative Entropy by Number of Classes",
            yaxis_title="Relative Entropy",
            plot_label="Relative entropy curve",
            backend=backend,
        )


class KMeans(RAPID):
    """
    Concrete pipeline for K-Means clustering.

    Implements create() (abstract from RAPID). Inherits concrete methods:
    fit(), summary(), save(), validation(), report(), decide().
    """

    def __init__(
        self,
        model: SklearnKMeans,
        X: pd.DataFrame,
        predictors: List[str],
        n_clusters: int = 3,
        **kwargs
    ):
        """
        Initialize KMeans with configured model and data.

        Args:
            model: Configured SklearnKMeans (from create_kmeans_model).
            X: Numeric matrix for training.
            predictors: Numeric variable names.
            n_clusters: Number of clusters.
        """
        self._model = model
        self.X = X
        self.predictors = predictors
        self.n_clusters = n_clusters
        self.model_type = "kmeans"
        self.y = None
        self.fitted_model = None
        self.result_df = None
        self.metrics = None
        self.plots_map = {}

        self._setup_plots_map()

        super().__init__()

    def _setup_plots_map(self):
        """Configure available plots for KMeans."""
        self.plots_map = {
            "cluster_distribution": self._cluster_distribution,
            "information_criteria": self._information_criteria,
        }

    @classmethod
    def create(
        cls,
        data: pd.DataFrame,
        model: str = "kmeans",
        predictors: Optional[List[str]] = None,
        n_clusters: int = 3,
        random_seed: int = 42,
        **params
    ) -> "KMeans":
        """
        Configure and instantiate the KMeans pipeline.

        Args:
            data: Input DataFrame in ARC format.
            model: Model type identifier (must be "kmeans").
            predictors: Numeric variable names.
            n_clusters: Number of clusters.
            random_seed: Seed for reproducibility.

        Returns:
            KMeans instance ready for training.
        """
        model_config, X = create_kmeans_model(
            data=data,
            predictors=predictors,
            n_clusters=n_clusters,
            random_seed=random_seed
        )

        instance = cls(
            model=model_config,
            X=X,
            predictors=predictors,
            n_clusters=n_clusters,
            **params
        )
        instance._random_seed = random_seed
        
        return instance
    
    # ======================================================================
    # PRIVATE METHODS (CALLED BY fit() AND validation())
    # ======================================================================

    def _train_model(self, grid_search=False, param_grid=None, selection_metric="auto"):
        """
        Train KMeans model, optionally with grid search.

        Args:
            grid_search: Enable grid search over n_clusters.
            param_grid: Dict like {"n_clusters": [2, 3, 4, 5]}.
            selection_metric: "silhouette" (default), "calinski_harabasz", or "auto".

        Returns:
            Fitted KMeans model.
        """
        if grid_search:
            from isaric.modelevaluation.gridsearch import run_clustering_grid_search

            if param_grid is None:
                param_grid = {"n_clusters": list(range(2, 11))}

            if selection_metric == "auto":
                selection_metric = "silhouette"

            best_model, best_params, results_df = run_clustering_grid_search(
                estimator=self._model,
                X=self.X,
                param_grid=param_grid,
                selection_metric=selection_metric
            )

            self._model = best_model
            self.n_clusters = best_params.get("n_clusters", self.n_clusters)
            self.grid_results = results_df
            self.best_params = best_params

        return self._model.fit(self.X)

    def _build_result_df(self):
        """Build cluster centers DataFrame."""
        centers = self.fitted_model.cluster_centers_
        result_df = pd.DataFrame(
            centers,
            columns=self.predictors
        )
        result_df.index = [f'Cluster_{i}' for i in range(len(centers))]
        return result_df

    def _calculate_metrics(self, metrics=None):
        """Calculate clustering metrics."""
        from isaric.modelevaluation.metrics import compute_clustering_metrics

        result = compute_clustering_metrics(
            self.fitted_model,
            self.X,
            None
        )

        # ============ MODEL INFO ============
        info = {
            "model_type": self.model_type,
            "framework": "scikit-learn",
            "method": "K-Means",
            "random_seed": self._random_seed,
            "N_observations": len(self.X),
            "N_variables": self.X.shape[1],
            "parameters": {
                "n_clusters": self.n_clusters,
                "n_init": (
                    self.fitted_model.n_init
                    if hasattr(self.fitted_model, 'n_init')
                    else 10
                ),
            },
        }

        if hasattr(self, 'best_params') and self.best_params:
            info["best_params"] = str(self.best_params)

        self.model_info = info

        return result

    def _cross_validate(self, k_folds=5, repetitions=1):
        """Not applicable for KMeans."""
        return None

    def _calibration_curve(self):
        """Not applicable for KMeans."""
        return None

    def _check_assumptions(self):
        """Not applicable for KMeans."""
        return None

    def _train_test_split(self, test_size=0.2):
        """Not applicable for KMeans."""
        return None

    def _validate_external(self, external_data):
        """Not applicable for KMeans."""
        return None

    def _validate_bootstrap(self, n_iterations=1000):
        """
        Bootstrap CI for KMeans cluster stability and silhouette.

        Resamples data with replacement, refits KMeans with the same
        n_clusters, and computes:
        - Silhouette score CI (cluster compactness and separation).
        - Adjusted Rand Index (ARI) CI (stability of cluster assignments
          vs original clustering on the full dataset).

        bootstrap_type is read from fit() via self._bootstrap_type
        (default 'percentile' for KMeans).

        Args:
            n_iterations: Number of bootstrap samples.

        Returns:
            Dictionary with silhouette CI, ari CI, bootstrap_type,
            and n_iterations.
        """
        from sklearn.cluster import KMeans as SklearnKMeans
        from sklearn.metrics import silhouette_score, adjusted_rand_score
        from isaric.modelevaluation.bootstrap import confidence_interval

        bootstrap_type = getattr(self, '_bootstrap_type', 'auto')
        if bootstrap_type == 'auto':
            bootstrap_type = 'percentile'

        rng = np.random.default_rng(getattr(self, '_random_seed', 42))
        X_arr = self.X.values if isinstance(self.X, pd.DataFrame) else self.X
        n_samples = X_arr.shape[0]

        original_labels = self.fitted_model.labels_

        sil_values = []
        ari_values = []

        for _ in range(n_iterations):
            idx = rng.integers(0, n_samples, n_samples)
            X_boot = X_arr[idx]

            try:
                km_boot = SklearnKMeans(
                    n_clusters=self.n_clusters,
                    random_state=int(rng.integers(0, 10000)),
                    n_init=10,
                )
                km_boot.fit(X_boot)

                # Silhouette on bootstrap sample
                if len(np.unique(km_boot.labels_)) > 1:
                    sil = silhouette_score(X_boot, km_boot.labels_)
                    sil_values.append(sil)

                # ARI: stability of bootstrap model vs original on full data
                labels_on_orig = km_boot.predict(X_arr)
                ari = adjusted_rand_score(original_labels, labels_on_orig)
                ari_values.append(ari)

            except Exception:
                pass

        sil_arr = np.array(sil_values)
        ari_arr = np.array(ari_values)

        obs_sil = (
            float(silhouette_score(X_arr, original_labels))
            if len(np.unique(original_labels)) > 1 else np.nan
        )

        sil_ci = (
            confidence_interval(sil_arr, bootstrap_type=bootstrap_type, observed=obs_sil)
            if len(sil_arr) > 1 else (np.nan, np.nan)
        )
        ari_ci = (
            confidence_interval(ari_arr, bootstrap_type=bootstrap_type, observed=1.0)
            if len(ari_arr) > 1 else (np.nan, np.nan)
        )

        return {
            'silhouette': {
                'observed': obs_sil,
                'mean': float(np.mean(sil_arr)) if len(sil_arr) > 0 else np.nan,
                'ci_lower': float(sil_ci[0]),
                'ci_upper': float(sil_ci[1]),
            },
            'ari': {
                'observed': 1.0,
                'mean': float(np.mean(ari_arr)) if len(ari_arr) > 0 else np.nan,
                'ci_lower': float(ari_ci[0]),
                'ci_upper': float(ari_ci[1]),
                'interpretation': (
                    'Stability of cluster assignments vs original clustering. '
                    'ARI = 1.0 means perfect agreement.'
                ),
            },
            'bootstrap_type': bootstrap_type,
            'n_iterations': n_iterations,
        }

    def _validate_sensitivity(self):
        """Not applicable for KMeans."""
        return None

    def _validate_subgroups(self, subgroups):
        """Not applicable for KMeans."""
        return None

    def _validate_net_benefit(self):
        """Not applicable for KMeans."""
        return None

    # ======================================================================
    # PLOT METHODS (CALLED BY plots_map)
    # ======================================================================

    def _cluster_distribution(self, backend="plotly"):
        """Generate cluster distribution bar plot."""
        from isaric.visualization.barplots import simple_bar_plot

        cluster_counts = pd.Series(self.fitted_model.labels_).value_counts()
        cluster_df = pd.DataFrame({
            'Cluster': [f'Cluster_{i}' for i in cluster_counts.index],
            'Count': cluster_counts.values
        })

        return simple_bar_plot(
            cluster_df,
            x_col='Cluster',
            y_col='Count',
            title="K-Means Cluster Distribution",
            backend=backend
        )

    def _information_criteria(self, backend="plotly"):
        """Generate grid search results plot."""
        from isaric.visualization.lineplots import information_criteria_plot

        if not hasattr(self, 'grid_results') or self.grid_results is None:
            raise ValueError(
                "Information criteria plot requires grid search. "
                "Call fit(grid_search=True) or fit(param_grid={...})."
            )

        # KMeans usa silhouette (não informação criteria), mas podemos
        # exibir o score do grid search
        metrics = [
            c for c in self.grid_results.columns
            if c in ("silhouette", "calinski_harabasz", "score")
        ]
        if not metrics:
            raise ValueError("No score column found in grid_results.")

        return information_criteria_plot(
            grid_results=self.grid_results,
            metrics=metrics,
            x_col="n_clusters",
            title="Clustering Score by Number of Clusters",
            xaxis_title="Number of Clusters (k)",
            yaxis_title=metrics[0],
            backend=backend
        )