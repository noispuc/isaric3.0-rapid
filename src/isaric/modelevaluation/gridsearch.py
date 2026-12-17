"""
Grid search for the RAPID methodology.

This module provides grid search functions and LCA-specific bootstrap
routines. The generic grid search works with any estimator following
the sklearn API. LCA bootstrap functions (BLRT, percentile bootstrap CI,
selection rate) are housed here because they are part of the class
enumeration process, not model assumption checks.

Generic Grid Search:
- run_grid_search: Generic grid search using sklearn's GridSearchCV.
- run_custom_grid_search: Manual grid search for non-sklearn estimators.
- run_clustering_grid_search: Grid search for unsupervised clustering.

LCA Bootstrap (StepMix):
- bootstrap_stepmix: Parametric bootstrap for a single StepMix model.
- bootstrap_lrt_stepmix: Bootstrapped LRT p-value (k vs k-1).
- bootstrap_ci_stepmix: Percentile bootstrap interval per metric.
- bootstrap_selection_rate: Bootstrap selection rate per metric and k.
- bootstrap_lrt_lca: High-level BLRT using stepmix native API.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV


def run_grid_search(
    estimator,
    X,
    y,
    param_grid: Dict[str, List[Any]],
    selection_metric: str = "auto",
    cv: int = 5,
    n_jobs: int = -1,
    refit: bool = True
) -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
    """
    Generic grid search for sklearn-compatible estimators.

    Uses sklearn's GridSearchCV internally. Works with any estimator
    that implements the sklearn API (get_params, set_params, fit).

    Args:
        estimator: Unfitted sklearn-compatible estimator.
        X: Predictor matrix.
        y: Outcome vector (None for unsupervised).
        param_grid: Dictionary mapping parameter names to list of values.
        selection_metric: Scoring metric (e.g., "roc_auc", "neg_mean_squared_error").
            If "auto", uses model-specific default.
        cv: Number of cross-validation folds (default: 5).
        n_jobs: Number of parallel jobs (-1 = all cores).
        refit: Whether to refit the best estimator on full data.

    Returns:
        Tuple of (best_estimator, best_params, results_df):
            - best_estimator: Fitted estimator with best params.
            - best_params: Dictionary of best parameter values.
            - results_df: DataFrame with CV results.

    Raises:
        ValueError: If selection_metric is invalid or param_grid is empty.
    """
    if not param_grid:
        raise ValueError("param_grid cannot be empty.")

    if selection_metric == "auto":
        # Detecta automaticamente
        if hasattr(estimator, 'predict_proba'):
            selection_metric = "roc_auc"
        elif hasattr(estimator, 'score'):
            # KMeans, clustering, etc.
            selection_metric = "neg_mean_squared_error"
        else:
            selection_metric = "roc_auc"

    # GridSearchCV
    grid = GridSearchCV(
        estimator=clone(estimator),
        param_grid=param_grid,
        scoring=selection_metric if y is not None else None,
        cv=cv if y is not None else None,
        n_jobs=n_jobs,
        refit=refit,
        return_train_score=True
    )

    grid.fit(X, y)

    # Constrói DataFrame de resultados
    results_df = _build_grid_results_df(grid.cv_results_, param_grid)

    return grid.best_estimator_, grid.best_params_, results_df


def run_custom_grid_search(
    model_factory,
    fit_func,
    score_func,
    param_grid: Dict[str, List[Any]],
    selection_metric: str = "auto",
    higher_is_better: bool = False
) -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
    """
    Manual grid search for non-sklearn estimators (e.g., StepMix, lifelines).

    Iterates over all parameter combinations, fits the model, computes
    the score, and selects the best.

    Args:
        model_factory: Callable that takes params and returns unfitted model.
        fit_func: Callable(model, params) → fitted_model.
        score_func: Callable(fitted_model) → score (float).
        param_grid: Dictionary mapping parameter names to list of values.
        selection_metric: Name of metric (for reporting).
        higher_is_better: If True, maximize score; else minimize.

    Returns:
        Tuple of (best_model, best_params, results_df).
    """
    from itertools import product

    # Gera todas as combinações
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(product(*param_values))

    results = []
    best_score = -np.inf if higher_is_better else np.inf
    best_model = None
    best_params = None

    for combo in combinations:
        params = dict(zip(param_names, combo))

        try:
            model = model_factory(**params)
            fitted = fit_func(model, params)
            score = score_func(fitted)

            results.append({**params, 'score': score, 'status': 'ok'})

            # Atualiza melhor
            if (higher_is_better and score > best_score) or \
               (not higher_is_better and score < best_score):
                best_score = score
                best_model = fitted
                best_params = params

        except Exception as e:
            results.append({**params, 'score': np.nan, 'status': str(e)})

    results_df = pd.DataFrame(results)

    return best_model, best_params, results_df


def _build_grid_results_df(
    cv_results: Dict,
    param_grid: Dict[str, List[Any]]
) -> pd.DataFrame:
    """
    Build a simplified DataFrame from sklearn's cv_results_.

    Args:
        cv_results: sklearn's cv_results_ dictionary.
        param_grid: Original parameter grid.

    Returns:
        Simplified DataFrame with param columns, mean_test_score, std_test_score.
    """
    param_cols = [f'param_{k}' for k in param_grid.keys()]

    cols_to_keep = param_cols + [
        'mean_test_score',
        'std_test_score',
        'mean_train_score',
        'rank_test_score'
    ]
    cols_to_keep = [c for c in cols_to_keep if c in cv_results]

    df = pd.DataFrame({col: cv_results[col] for col in cols_to_keep})
    df = df.sort_values('rank_test_score').reset_index(drop=True)

    return df


def run_clustering_grid_search(
    estimator,
    X,
    param_grid: Dict[str, List[Any]],
    selection_metric: str = "silhouette",
    cv: int = 5,
    n_jobs: int = -1
) -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
    """
    Grid search for unsupervised clustering estimators.

    Uses silhouette (or Calinski-Harabasz) as the default metric, which
    is more suitable than inertia for selecting the number of clusters.

    Args:
        estimator: Unfitted clustering estimator (e.g., KMeans).
        X: Predictor matrix.
        param_grid: Dictionary mapping parameter names to list of values.
        selection_metric: "silhouette" or "calinski_harabasz".
        cv: Ignored (KMeans não usa CV na forma clássica). Mantido por compat.
        n_jobs: Número de jobs paralelos.

    Returns:
        Tuple of (best_estimator, best_params, results_df).
    """
    from itertools import product
    from sklearn.base import clone
    from sklearn.metrics import silhouette_score, calinski_harabasz_score

    if not param_grid:
        raise ValueError("param_grid cannot be empty.")

    if selection_metric == "auto":
        selection_metric = "silhouette"

    # Métricas: maior melhor
    def _score(model, X_data):
        labels = model.labels_
        if len(set(labels)) < 2:
            return -np.inf
        if selection_metric == "silhouette":
            return silhouette_score(X_data, labels)
        elif selection_metric == "calinski_harabasz":
            return calinski_harabasz_score(X_data, labels)
        else:
            raise ValueError(
                f"Unknown selection_metric: {selection_metric}. "
                f"Use 'silhouette' or 'calinski_harabasz'."
            )

    # Gera combinações
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(product(*param_values))

    results = []
    best_score = -np.inf
    best_model = None
    best_params = None

    for combo in combinations:
        params = dict(zip(param_names, combo))
        try:
            model = clone(estimator)
            model.set_params(**params)
            model.fit(X)

            score = _score(model, X)
            results.append({**params, 'score': score, 'status': 'ok'})

            if score > best_score:
                best_score = score
                best_model = model
                best_params = params
        except Exception as e:
            results.append({**params, 'score': np.nan, 'status': str(e)})

    results_df = pd.DataFrame(results)
    # Renomear coluna 'score' para o nome da métrica
    results_df = results_df.rename(columns={'score': selection_metric})

    return best_model, best_params, results_df


# ============================================================================
# LCA BOOTSTRAP FUNCTIONS (StepMix)
# Moved from modelevaluation/assumptions.py — belong to class enumeration.
# ============================================================================

def bootstrap_lrt_lca(
    X,
    n_components: int,
    n_bootstraps: int = 100,
    measurement: str = "bernoulli",
    random_state: int = 42,
    n_init: int = 5,
    max_iter: int = 500
):
    """
    Deprecated wrapper for Bootstrapped Likelihood Ratio Test for LCA (k vs k-1).

    .. deprecated:: 0.2.0
        StepMix 3.0.0 removed ``stepmix.bootstrapped_likelihood_ratio_test``.
        This helper now fits ``k - 1`` and ``k`` StepMix models and delegates to
        RAPID's paired-H0 :func:`bootstrap_lrt_stepmix`. Call
        ``bootstrap_lrt_stepmix(null_model, alt_model, X, ...)`` or
        ``RAPID.create(..., model="lca").fit(bootstrap=True)`` directly.

    Args:
        X: Binary indicator matrix (n_samples, n_features).
        n_components: Number of components under the alternative (k >= 2).
        n_bootstraps: Number of bootstrap samples under H0 (default 100).
        measurement: StepMix measurement type (default "bernoulli").
        random_state: Seed for reproducibility.
        n_init: Number of random initializations.
        max_iter: Maximum EM iterations.

    Returns:
        Dictionary with ``lrt_statistic``, ``p_value``, ``n_components``,
        ``n_bootstraps``, ``n_valid``, and ``blrt_details``.
    """
    import warnings

    warnings.warn(
        "bootstrap_lrt_lca() is deprecated and delegates to RAPID's paired-H0 "
        "bootstrap_lrt_stepmix() for StepMix >= 3.0 compatibility. Call "
        "bootstrap_lrt_stepmix(null_model, alt_model, X, ...) or "
        "RAPID.create(..., model='lca').fit(bootstrap=True) directly.",
        DeprecationWarning,
        stacklevel=2,
    )

    if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or int(n_components) < 2:
        raise ValueError(
            f"n_components must be an integer >= 2 for k vs k-1 BLRT. Received: {n_components!r}"
        )
    k = int(n_components)

    from stepmix.stepmix import StepMix

    X_arr = X.values if hasattr(X, "values") else np.asarray(X)
    null_model = StepMix(
        n_components=k - 1,
        measurement=measurement,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
        verbose=0,
        progress_bar=0,
    ).fit(X_arr)
    alt_model = StepMix(
        n_components=k,
        measurement=measurement,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
        verbose=0,
        progress_bar=0,
    ).fit(X_arr)

    blrt_res = bootstrap_lrt_stepmix(
        null_model=null_model,
        alt_model=alt_model,
        X=X_arr,
        n_bootstrap=n_bootstraps,
        random_state=random_state,
        return_details=True,
    )

    return {
        'lrt_statistic': float(blrt_res['lr_observed']),
        'p_value': float(blrt_res['p_value']),
        'n_components': k,
        'n_bootstraps': int(n_bootstraps),
        'n_valid': int(blrt_res['n_valid']),
        'blrt_details': blrt_res,
    }


def _make_seed_sequence(random_state: Optional[Any]) -> np.random.SeedSequence:
    """Create a deterministic NumPy SeedSequence from an integer, SeedSequence, Generator, or RandomState."""
    if isinstance(random_state, np.random.SeedSequence):
        return random_state
    if random_state is None:
        return np.random.SeedSequence()
    if isinstance(random_state, (int, np.integer)):
        if int(random_state) < 0:
            raise ValueError(
                f"random_state must be non-negative. Received: {random_state}"
            )
        return np.random.SeedSequence(int(random_state))
    if isinstance(random_state, np.random.RandomState):
        return np.random.SeedSequence(int(random_state.randint(0, 2**31 - 1)))
    if isinstance(random_state, np.random.Generator):
        return np.random.SeedSequence(int(random_state.integers(0, 2**31 - 1)))
    raise ValueError(
        f"Unsupported random_state type: {type(random_state).__name__}. "
        f"Provide an int, SeedSequence, Generator, RandomState, or None."
    )


def _derive_seed_int(seed_seq: np.random.SeedSequence) -> int:
    """Derive a non-negative 31-bit integer seed compatible with sklearn and StepMix."""
    return int(seed_seq.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _seed_stepmix_emission_rng(
    emission_model: Any,
    seed_seq: np.random.SeedSequence,
) -> None:
    """
    Recursively assign fresh np.random.RandomState instances to a StepMix
    emission model (and any nested sub-models) without mutating the original model.

    StepMix.sample() draws class counts and shuffles via `self._mm.random_state`,
    and delegates feature draws to `self._mm.sample()` (or sub-models inside
    `Nested.models` and structural `self._sm`). Calling `set_params(random_state=...)`
    does NOT update those internal RandomState objects on an already-fitted model.
    """
    nested_models = getattr(emission_model, "models", None)
    has_nested = isinstance(nested_models, dict) and len(nested_models) > 0

    if has_nested:
        ordered_keys = sorted(nested_models.keys(), key=str)
        spawned = seed_seq.spawn(1 + len(ordered_keys))
        if hasattr(emission_model, "random_state"):
            emission_model.random_state = np.random.RandomState(
                int(spawned[0].generate_state(1, dtype=np.uint32)[0])
            )
        for key, child_ss in zip(ordered_keys, spawned[1:]):
            _seed_stepmix_emission_rng(nested_models[key], child_ss)
    else:
        if hasattr(emission_model, "random_state"):
            emission_model.random_state = np.random.RandomState(
                int(seed_seq.generate_state(1, dtype=np.uint32)[0])
            )


def _sample_from_stepmix(
    fitted_estimator: Any,
    n_samples: int,
    seed_seq: np.random.SeedSequence,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Generate a parametric bootstrap sample from a deep-copied StepMix estimator
    using an isolated SeedSequence, guaranteeing zero mutation of fitted_estimator.
    """
    import copy

    sampler = copy.deepcopy(fitted_estimator)
    has_sm = hasattr(sampler, "_sm") and sampler._sm is not None
    if has_sm:
        s_mm, s_sm = seed_seq.spawn(2)
    else:
        s_mm, s_sm = seed_seq, None

    if hasattr(sampler, "_mm") and sampler._mm is not None:
        _seed_stepmix_emission_rng(sampler._mm, s_mm)
    if has_sm:
        _seed_stepmix_emission_rng(sampler._sm, s_sm)
    if hasattr(sampler, "random_state"):
        sampler.random_state = _derive_seed_int(s_mm)

    return sampler.sample(n_samples)


def _clone_stepmix_for_bootstrap(
    fitted_estimator: Any,
    fit_seed: int,
    n_init: Optional[int] = None,
    max_iter: Optional[int] = None,
) -> Any:
    """Clone a StepMix estimator for a bootstrap refit with isolated seed and quiet output."""
    estimator_rep = clone(fitted_estimator)
    params = estimator_rep.get_params(deep=False)
    updates: Dict[str, Any] = {"random_state": int(fit_seed)}
    if "verbose" in params:
        updates["verbose"] = 0
    if "progress_bar" in params:
        updates["progress_bar"] = 0
    if n_init is not None and "n_init" in params:
        updates["n_init"] = int(n_init)
    if max_iter is not None and "max_iter" in params:
        updates["max_iter"] = int(max_iter)
    estimator_rep.set_params(**updates)
    return estimator_rep


def bootstrap_stepmix(
    fitted_estimator,
    X,
    Y=None,
    n_bootstrap: int = 100,
    parametric: bool = True,
    random_state: int = 42,
    progress_bar: bool = False
):
    """
    Parametric (or non-parametric) bootstrap for StepMix estimators.

    Generates isolated per-replicate samples using NumPy SeedSequence without
    mutating `fitted_estimator` or its internal RNG state, refits fresh clones
    with distinct per-replicate EM initialization seeds, and stores likelihood
    and classification statistics for each repetition.

    Args:
        fitted_estimator: Fitted StepMix instance (never mutated).
        X: Binary matrix (n_samples, n_features).
        Y: Optional structural matrix (n_samples, n_structural).
        n_bootstrap: Number of bootstrap samples (default 100).
        parametric: If True, samples from a deep-copied fitted estimator; if False,
            resamples with replacement from X (non-parametric).
        random_state: Seed for reproducible SeedSequence derivation.
        progress_bar: If True, prints progress info.

    Returns:
        DataFrame with one row per succeeded repetition, columns:
        LL, AIC, BIC, CAIC, SABIC, entropy, relative_entropy,
        n_par, n, ncomp, converged. Replicate accounting metadata is attached
        in `df.attrs` (`n_requested`, `n_succeeded`, `n_failed`,
        `n_converged`, `n_non_converged`).
    """
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(fitted_estimator)

    if n_bootstrap < 1:
        raise ValueError(
            f"n_bootstrap must be at least 1. Received: {n_bootstrap}"
        )

    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    Y_arr = (
        Y.values if isinstance(Y, pd.DataFrame) else np.asarray(Y)
    ) if Y is not None else None
    n_samples = X_arr.shape[0]

    master_ss = _make_seed_sequence(random_state)
    rep_seeds = master_ss.spawn(n_bootstrap)

    ll_buffer = []
    aic_buffer = []
    bic_buffer = []
    caic_buffer = []
    sabic_buffer = []
    entropy_buffer = []
    rel_entropy_buffer = []
    conv_buffer = []
    n_failed = 0
    npar = None
    ncomp = None

    for rep in range(n_bootstrap):
        s_data, s_fit = rep_seeds[rep].spawn(2)
        if parametric:
            X_rep, Y_rep, _ = _sample_from_stepmix(
                fitted_estimator, n_samples, s_data
            )
        else:
            rng_rep = np.random.default_rng(s_data)
            idx = rng_rep.integers(0, n_samples, size=n_samples)
            X_rep = X_arr[idx]
            Y_rep = Y_arr[idx] if Y_arr is not None else None

        estimator_rep = _clone_stepmix_for_bootstrap(
            fitted_estimator,
            fit_seed=_derive_seed_int(s_fit),
        )
        try:
            estimator_rep.fit(X_rep, Y_rep)
            avg_ll = estimator_rep.score(X_rep, Y_rep)
            ll = avg_ll * n_samples
            npar = estimator_rep.n_parameters
            ncomp = estimator_rep.n_components

            aic = -2 * avg_ll * n_samples + 2 * npar
            bic = -2 * avg_ll * n_samples + npar * np.log(n_samples)
            caic = -2 * avg_ll * n_samples + npar * (np.log(n_samples) + 1)
            sabic = -2 * avg_ll * n_samples + npar * np.log(
                n_samples * ((n_samples + 2) / 24)
            )
            entropy = estimator_rep.entropy(X_rep)
            rel_entropy = (
                1 - entropy / (n_samples * np.log(ncomp))
                if ncomp > 1 else np.nan
            )
            converged = bool(getattr(estimator_rep, 'converged_', True))
        except Exception:
            n_failed += 1
            continue

        ll_buffer.append(ll)
        aic_buffer.append(aic)
        bic_buffer.append(bic)
        caic_buffer.append(caic)
        sabic_buffer.append(sabic)
        entropy_buffer.append(entropy)
        rel_entropy_buffer.append(rel_entropy)
        conv_buffer.append(converged)

        if progress_bar and (rep + 1) % 10 == 0:
            print(f"  Bootstrap {rep + 1}/{n_bootstrap}")

    df = pd.DataFrame({
        'LL': ll_buffer,
        'AIC': aic_buffer,
        'BIC': bic_buffer,
        'CAIC': caic_buffer,
        'SABIC': sabic_buffer,
        'entropy': entropy_buffer,
        'relative_entropy': rel_entropy_buffer,
        'n_par': npar,
        'n': n_samples,
        'ncomp': ncomp,
        'converged': conv_buffer,
    })
    n_succeeded = int(len(ll_buffer))
    n_converged = int(sum(bool(c) for c in conv_buffer))
    df.attrs['n_requested'] = int(n_bootstrap)
    df.attrs['n_succeeded'] = n_succeeded
    df.attrs['n_failed'] = int(n_failed)
    df.attrs['n_converged'] = n_converged
    df.attrs['n_non_converged'] = int(n_succeeded - n_converged)
    return df


def bootstrap_lrt_stepmix(
    null_model,
    alt_model,
    X=None,
    Y=None,
    n_bootstrap: int = 100,
    random_state: Optional[int] = 42,
    n_init: Optional[int] = None,
    max_iter: Optional[int] = None,
    retry_n_init_multiplier: int = 2,
    neg_lr_tol: float = 1e-6,
    min_valid_replicates: Optional[int] = None,
    return_details: bool = False,
    *,
    stats_null=None,
    stats_alt=None,
    _warn_low_b: bool = True,
):
    """
    Parametric Bootstrap Likelihood Ratio Test (BLRT) for nested StepMix LCA models.

    Implements the standard finite-mixture parametric BLRT (McLachlan 1987;
    Nylund, Asparouhov & Muthén 2007; Dziak, Lanza & Tan 2014) with the
    Davison & Hinkley (1997) / Phipson & Smyth (2010) finite-bootstrap
    p-value correction:

    1. Evaluates the observed statistic on the common dataset `(X, Y)`:
       ``LR_obs = 2 * (LL_alt(X) - LL_null(X))``.
    2. For each replicate ``b = 1, ..., B``, generates one synthetic sample
       ``X_b*`` exclusively under a deep-copied ``null_model`` (H0) using an
       isolated NumPy ``SeedSequence`` stream.
    3. Fits fresh H0 (``k-1``) and H1 (``k``) clones with multistart EM on the
       **exact same** ``X_b*`` using distinct per-replicate fitting seeds.
    4. Computes ``LR_b* = 2 * (LL_alt(X_b*) - LL_null(X_b*))``. If a model fails
       to converge or produces a materially negative LR (``LR_b* < -neg_lr_tol``),
       performs at most one retry with increased multistart initialization; if
       still invalid, records the replicate as failed rather than silently
       clamping ``LR_b*`` to zero.
    5. Computes ``p = (1 + count(LR_b* >= LR_obs)) / (B_valid + 1)``, or returns
       ``np.nan`` with a warning if valid replicates fall below the floor.

    Breaking API change (Phase 3B.1):
        The legacy signature ``bootstrap_lrt_stepmix(null_model, alt_model,
        stats_null, stats_alt, X, ...)`` accepted precomputed unpaired bootstrap
        tables generated from separate datasets and under H1 for ``stats_alt``,
        which is statistically invalid. Passing ``stats_null`` or ``stats_alt``
        (by keyword or positionally) now raises a ``ValueError`` with migration
        guidance.

    Args:
        null_model: Fitted StepMix estimator with ``k - 1`` components (H0).
        alt_model: Fitted StepMix estimator with ``k`` components (H1).
        X: Observed data matrix of shape ``(n_samples, n_features)``.
        Y: Optional structural matrix of shape ``(n_samples, n_structural)``.
        n_bootstrap: Number of parametric bootstrap replicates (default 100).
            Values ``< 100`` emit a warning; ``>= 500`` is recommended for
            demanding inferential analyses.
        random_state: Seed for reproducible ``SeedSequence`` derivation (default 42).
        n_init: Optional multistart count for bootstrap refits. Defaults to each
            fitted model's ``n_init`` (preserving multistart EM).
        max_iter: Optional max EM iterations for bootstrap refits. Defaults to
            each fitted model's ``max_iter``.
        retry_n_init_multiplier: Multiplier applied to ``n_init`` for the single
            permitted optimization retry when a replicate fails to converge or
            yields a materially negative LR (default 2; set ``<= 1`` to disable).
        neg_lr_tol: Tolerance below zero beyond which ``LR_b* < -neg_lr_tol`` is
            classified as a materially negative optimization failure (default 1e-6).
        min_valid_replicates: Minimum valid replicates required to compute a
            p-value. Defaults to ``max(min(B, 3), ceil(0.70 * B))``, supporting
            low-B smoke tests while preventing high selective-failure rates from
            producing misleadingly precise p-values.
        return_details: If False (default), returns ``float`` p-value. If True,
            returns a dict containing ``p_value``, ``lr_observed``, replicate
            accounting counts/rates, ``bootstrap_lr_stats``, and per-replicate
            audit records.
        stats_null: Deprecated/removed legacy parameter (raises ``ValueError``).
        stats_alt: Deprecated/removed legacy parameter (raises ``ValueError``).

    Returns:
        ``float`` p-value in ``[1/(B_valid+1), 1]`` (or ``np.nan``), or ``dict``
        when ``return_details=True``.
    """
    import warnings
    from sklearn.utils.validation import check_is_fitted

    _LEGACY_MSG = (
        "bootstrap_lrt_stepmix() no longer accepts precomputed 'stats_null' or "
        "'stats_alt' DataFrames because comparing log-likelihoods fitted on "
        "separate datasets (and under H1 rather than H0) is statistically invalid. "
        "Call bootstrap_lrt_stepmix(null_model, alt_model, X, Y=None, "
        "n_bootstrap=100, random_state=42) to run paired same-sample H0 BLRT."
    )

    if stats_null is not None or stats_alt is not None:
        raise ValueError(_LEGACY_MSG)

    # Detect legacy positional call: (null_model, alt_model, stats_null, stats_alt, X, ...)
    if (
        isinstance(X, pd.DataFrame)
        and isinstance(Y, pd.DataFrame)
        and "LL" in X.columns
        and "LL" in Y.columns
    ) or not isinstance(n_bootstrap, (int, np.integer)):
        raise ValueError(_LEGACY_MSG)

    if X is None:
        raise ValueError("Observed data matrix X must be provided.")

    check_is_fitted(null_model)
    check_is_fitted(alt_model)

    k_null = int(getattr(null_model, "n_components", 0))
    k_alt = int(getattr(alt_model, "n_components", 0))
    if k_null < 1 or k_alt <= k_null:
        raise ValueError(
            f"BLRT requires null_model.n_components < alt_model.n_components "
            f"(got k_null={k_null}, k_alt={k_alt})."
        )

    n_requested = int(n_bootstrap)
    if n_requested < 1:
        raise ValueError(
            f"n_bootstrap must be at least 1. Received: {n_bootstrap}"
        )

    if _warn_low_b and n_requested < 100:
        warnings.warn(
            f"[LCA BLRT] n_bootstrap={n_requested} is below 100 "
            f"(minimum attainable p-value is 1/{n_requested + 1} = "
            f"{1.0 / (n_requested + 1):.4f}). Use n_bootstrap >= 100 for "
            f"standard inference and n_bootstrap >= 500 for demanding "
            f"inferential analyses.",
            UserWarning,
            stacklevel=2,
        )

    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    Y_arr = (
        Y.values if isinstance(Y, pd.DataFrame) else np.asarray(Y)
    ) if Y is not None else None

    if X_arr.ndim != 2 or X_arr.shape[0] < 2:
        raise ValueError(
            f"X must be a 2D array with at least 2 observations. "
            f"Received shape: {X_arr.shape}"
        )

    n_samples = int(X_arr.shape[0])

    ll_null_obs = float(null_model.score(X_arr, Y_arr) * n_samples)
    ll_alt_obs = float(alt_model.score(X_arr, Y_arr) * n_samples)
    lr_observed = float(2.0 * (ll_alt_obs - ll_null_obs))
    if lr_observed < -neg_lr_tol:
        warnings.warn(
            f"[LCA BLRT] Observed LR statistic for k={k_null}->{k_alt} is "
            f"materially negative ({lr_observed:.6f}), indicating that the "
            f"observed alternative model may have converged to a suboptimal "
            f"local maximum. Consider increasing n_init or max_iter.",
            UserWarning,
            stacklevel=2,
        )

    base_n_init_null = (
        int(n_init)
        if n_init is not None
        else max(int(getattr(null_model, "n_init", 5)), 1)
    )
    base_n_init_alt = (
        int(n_init)
        if n_init is not None
        else max(int(getattr(alt_model, "n_init", 5)), 1)
    )
    base_max_iter_null = (
        int(max_iter)
        if max_iter is not None
        else int(getattr(null_model, "max_iter", 500))
    )
    base_max_iter_alt = (
        int(max_iter)
        if max_iter is not None
        else int(getattr(alt_model, "max_iter", 500))
    )

    master_ss = _make_seed_sequence(random_state)
    rep_seeds = master_ss.spawn(n_requested)

    valid_lr_stats: List[float] = []
    replicate_rows: List[Dict[str, Any]] = []
    n_converged_null = 0
    n_converged_alt = 0
    n_negative_lr = 0
    n_retried = 0
    n_retry_recovered = 0
    n_fit_exceptions = 0
    n_non_converged = 0

    for rep in range(n_requested):
        s_samp, s_h0, s_h1, s_r0, s_r1 = rep_seeds[rep].spawn(5)

        try:
            X_star, Y_star, _ = _sample_from_stepmix(null_model, n_samples, s_samp)
        except Exception as exc:
            n_fit_exceptions += 1
            replicate_rows.append({
                "rep": rep,
                "ll_null": np.nan,
                "ll_alt": np.nan,
                "lr_stat": np.nan,
                "converged_null": False,
                "converged_alt": False,
                "retried": False,
                "negative_lr": False,
                "valid": False,
                "failure_reason": f"sampling_exception: {exc}",
            })
            continue

        # Attempt 1: fit H0 and H1 on the EXACT SAME H0-generated sample (X_star, Y_star)
        m0 = _clone_stepmix_for_bootstrap(
            null_model,
            fit_seed=_derive_seed_int(s_h0),
            n_init=base_n_init_null,
            max_iter=base_max_iter_null,
        )
        m1 = _clone_stepmix_for_bootstrap(
            alt_model,
            fit_seed=_derive_seed_int(s_h1),
            n_init=base_n_init_alt,
            max_iter=base_max_iter_alt,
        )

        fit_error = None
        ll0 = np.nan
        ll1 = np.nan
        conv0 = False
        conv1 = False
        lr_b = np.nan

        try:
            m0.fit(X_star, Y_star)
            conv0 = bool(getattr(m0, "converged_", True))
            ll0 = float(m0.score(X_star, Y_star) * n_samples)
        except Exception as exc:
            fit_error = f"null_fit_exception: {exc}"

        if fit_error is None:
            try:
                m1.fit(X_star, Y_star)
                conv1 = bool(getattr(m1, "converged_", True))
                ll1 = float(m1.score(X_star, Y_star) * n_samples)
            except Exception as exc:
                fit_error = f"alt_fit_exception: {exc}"

        if fit_error is None:
            lr_b = float(2.0 * (ll1 - ll0))

        # Single documented retry with increased multistart EM on non-convergence
        # or materially negative LR (optimization local-optimum issue).
        retried = False
        if (
            fit_error is None
            and retry_n_init_multiplier > 1
            and (
                not conv0
                or not conv1
                or not np.isfinite(lr_b)
                or lr_b < -neg_lr_tol
            )
        ):
            retried = True
            n_retried += 1
            retry_null = (not conv0) or (not np.isfinite(ll0))
            retry_alt = (
                (not conv1)
                or (not np.isfinite(ll1))
                or (np.isfinite(lr_b) and lr_b < -neg_lr_tol)
            )

            if retry_null:
                n_init_r0 = max(
                    base_n_init_null * int(retry_n_init_multiplier),
                    base_n_init_null + 5,
                )
                m0_retry = _clone_stepmix_for_bootstrap(
                    null_model,
                    fit_seed=_derive_seed_int(s_r0),
                    n_init=n_init_r0,
                    max_iter=base_max_iter_null * 2 if not conv0 else base_max_iter_null,
                )
                try:
                    m0_retry.fit(X_star, Y_star)
                    c0_r = bool(getattr(m0_retry, "converged_", True))
                    ll0_r = float(m0_retry.score(X_star, Y_star) * n_samples)
                    if (c0_r and not conv0) or (
                        c0_r == conv0 and np.isfinite(ll0_r) and (not np.isfinite(ll0) or ll0_r > ll0)
                    ):
                        conv0, ll0 = c0_r, ll0_r
                except Exception:
                    pass

            if retry_alt:
                n_init_r1 = max(
                    base_n_init_alt * int(retry_n_init_multiplier),
                    base_n_init_alt + 5,
                )
                m1_retry = _clone_stepmix_for_bootstrap(
                    alt_model,
                    fit_seed=_derive_seed_int(s_r1),
                    n_init=n_init_r1,
                    max_iter=base_max_iter_alt * 2 if not conv1 else base_max_iter_alt,
                )
                try:
                    m1_retry.fit(X_star, Y_star)
                    c1_r = bool(getattr(m1_retry, "converged_", True))
                    ll1_r = float(m1_retry.score(X_star, Y_star) * n_samples)
                    if (c1_r and not conv1) or (
                        c1_r == conv1 and np.isfinite(ll1_r) and (not np.isfinite(ll1) or ll1_r > ll1)
                    ):
                        conv1, ll1 = c1_r, ll1_r
                except Exception:
                    pass

            lr_b = float(2.0 * (ll1 - ll0))

        # Accounting & validity classification (never clamp negative LR silently)
        n_converged_null += int(conv0)
        n_converged_alt += int(conv1)

        is_neg = False
        valid = False
        failure_reason = ""

        if fit_error is not None:
            n_fit_exceptions += 1
            failure_reason = fit_error
        elif not (conv0 and conv1):
            n_non_converged += 1
            failure_reason = "non_converged"
        elif not np.isfinite(lr_b):
            n_fit_exceptions += 1
            failure_reason = "non_finite_lr"
        elif lr_b < -neg_lr_tol:
            is_neg = True
            n_negative_lr += 1
            failure_reason = "negative_lr"
        else:
            valid = True
            valid_lr_stats.append(lr_b)
            if retried:
                n_retry_recovered += 1

        replicate_rows.append({
            "rep": rep,
            "ll_null": ll0,
            "ll_alt": ll1,
            "lr_stat": lr_b,
            "converged_null": conv0,
            "converged_alt": conv1,
            "retried": retried,
            "negative_lr": is_neg,
            "valid": valid,
            "failure_reason": failure_reason,
        })

    n_valid = len(valid_lr_stats)
    n_failed = n_requested - n_valid
    conv_rate_null = float(n_converged_null / n_requested)
    conv_rate_alt = float(n_converged_alt / n_requested)
    valid_rate = float(n_valid / n_requested)

    if min_valid_replicates is not None:
        effective_min_valid = max(1, int(min_valid_replicates))
    else:
        effective_min_valid = max(
            min(n_requested, 3),
            int(np.ceil(0.70 * n_requested)),
        )

    valid_lr_arr = np.asarray(valid_lr_stats, dtype=float)
    if n_valid < effective_min_valid or n_valid == 0:
        n_ge = 0
        p_value = float("nan")
        warnings.warn(
            f"[LCA BLRT] Insufficient valid replicates for k={k_null}->{k_alt}: "
            f"n_valid={n_valid}/{n_requested} (minimum required={effective_min_valid}; "
            f"n_failed={n_failed}, non_converged={n_non_converged}, "
            f"negative_lr={n_negative_lr}, exceptions={n_fit_exceptions}). "
            f"Returning NaN to avoid selective-failure bias.",
            UserWarning,
            stacklevel=2,
        )
    else:
        n_ge = int(np.sum(valid_lr_arr >= lr_observed))
        p_value = float((1 + n_ge) / (n_valid + 1))
        if n_failed > 0:
            warnings.warn(
                f"[LCA BLRT] Excluded {n_failed}/{n_requested} invalid replicates "
                f"for k={k_null}->{k_alt} (non_converged={n_non_converged}, "
                f"negative_lr={n_negative_lr}, exceptions={n_fit_exceptions}); "
                f"p-value computed over n_valid={n_valid} replicates. Interpret "
                f"with caution for potential selective-failure bias.",
                UserWarning,
                stacklevel=2,
            )

    if return_details:
        return {
            "k_null": k_null,
            "k_alt": k_alt,
            "lr_observed": lr_observed,
            "p_value": p_value,
            "n_requested": n_requested,
            "n_valid": n_valid,
            "n_failed": n_failed,
            "n_converged_null": n_converged_null,
            "n_converged_alt": n_converged_alt,
            "n_negative_lr": n_negative_lr,
            "n_retried": n_retried,
            "n_retry_recovered": n_retry_recovered,
            "conv_rate_null": conv_rate_null,
            "conv_rate_alt": conv_rate_alt,
            "valid_rate": valid_rate,
            "n_ge_observed": n_ge,
            "min_valid_replicates": effective_min_valid,
            "bootstrap_lr_stats": valid_lr_arr,
            "replicate_records": pd.DataFrame(replicate_rows),
        }

    return p_value


def bootstrap_ci_stepmix(
    fitted_estimator,
    stats_bootstrap,
    X,
    metrics=None,
    alpha: float = 0.05,
    method: str = "percentile",
    quantile_method: str = "linear",
    require_converged: bool = True,
    min_valid_replicates: Optional[int] = None,
    min_valid_rate: float = 0.70,
):
    """
    Compute percentile bootstrap intervals for StepMix LCA fit and entropy metrics.

    For each metric, evaluates the observed sample statistic ``theta_hat`` on
    ``fitted_estimator`` and computes the ``100 * (1 - alpha)%`` percentile
    interval from valid, finite (and by default converged) bootstrap refit
    replicates ``theta_star``:

    - ``ci_low = np.quantile(theta_star, alpha / 2, method=quantile_method)``
    - ``ci_high = np.quantile(theta_star, 1 - alpha / 2, method=quantile_method)``

    Methodology & Statistical Notes (Phase 3B.2):
    - Uses NumPy's ``method="linear"`` (Hyndman & Fan Type 7) linear quantile
      interpolation by default, which is exact (up to floating-point rounding)
      under decreasing affine transformations. Consequently, for ``k > 1``,
      absolute posterior entropy ``E`` and relative entropy
      ``R = 1 - E / (N * log(k))`` evaluated on the exact same replicate set
      satisfy ``CI_low(R) = 1 - CI_high(E) / (N * log(k))`` and
      ``CI_high(R) = 1 - CI_low(E) / (N * log(k))``.
    - Replaces the legacy Bias-Corrected (BC) implementation, which suffered
      from ``z0`` boundary saturation/clipping and asymmetric ``floor``/``ceil``
      rank indexing.
    - These intervals summarize the parametric bootstrap refit distribution of
      information criteria and entropy metrics; they are not artificially
      widened or truncated to enclose ``theta_hat``, and their nominal level
      does not imply exact frequentist parameter coverage under model
      misspecification.
    - Replicate-validity gate (computational viability + selective-failure guard):
      requires ``n_requested >= 2`` and
      ``n_valid >= effective_min_valid = max(2, ceil(min_valid_rate * n_requested))``
      (or ``max(min_valid_replicates, max(2, ceil(min_valid_rate * n_requested)))``
      when ``min_valid_replicates`` is explicitly provided), where ``n_requested``
      is the requested bootstrap count (not merely the length of succeeded rows).
      When support falls below this gate, ``ci_low`` and ``ci_high`` are returned
      as ``np.nan`` (never fabricated as ``[0, 0]`` or zero-width) with
      ``ci_defined=False``, ``ci_quality="undefined"``, and a ``UserWarning``.
    - Operational quality classification (distinct from frequentist coverage):
      * ``"undefined"``: validity gate not met (``ci_defined=False``).
      * ``"low_b_and_selective_failure"``: computable, but both low-B tail support
        (``n_valid < ceil(2 / alpha)`` or low ``n_requested``) AND selective-failure
        exclusions (``valid_rate < 0.90``) apply; preserves both warning signals.
      * ``"low_b_exploratory"``: computable, but ``n_valid < ceil(2 / alpha)`` or
        ``n_valid < 100`` (under low ``n_requested``); suitable for exploratory/smoke
        checks only, not dependable tail inference.
      * ``"caution_selective_failure"``: computable with sufficient tail support,
        but ``valid_rate < 0.90`` (or exclusions reduced ``n_valid`` below 100);
        interpret with caution for selective-failure bias.
      * ``"adequate_replication"``: ``n_valid >= max(100, ceil(2 / alpha))`` and
        ``valid_rate >= 0.90`` (operational threshold only; finite-bootstrap error
        and model assumptions still apply).
    - For ``k = 1``, ``relative_entropy`` is structurally undefined and omitted
      from the output table.
    - Genuinely constant bootstrap distributions (such as ``k = 1`` entropy at
      StepMix's numerical floor) yield valid zero-width intervals without
      artificial epsilon padding.

    Args:
        fitted_estimator: Fitted StepMix instance (never mutated).
        stats_bootstrap: DataFrame from ``bootstrap_stepmix`` (one row per
            succeeded replicate). Replicate accounting metadata in
            ``stats_bootstrap.attrs`` (``n_requested``, ``n_succeeded``,
            ``n_failed``) and the ``converged`` column are respected.
        X: Observed binary indicator matrix (n_samples, n_features).
        metrics: List of metric column names. If None, uses
            ``['BIC', 'AIC', 'SABIC', 'CAIC', 'entropy', 'relative_entropy']``.
        alpha: Significance level in ``(0, 1)`` (default 0.05 -> 95% interval).
        method: Bootstrap interval method. Defaults to ``"percentile"`` (only
            supported method for LCA bootstrap intervals).
        quantile_method: NumPy ``np.quantile`` interpolation method (default
            ``"linear"``, Hyndman & Fan Type 7).
        require_converged: If True (default), excludes replicates with
            ``converged == False`` when a ``converged`` column is present.
        min_valid_replicates: Optional explicit lower bound (>= 2) on valid
            replicates. Combined with ``min_valid_rate`` via
            ``max(min_valid_replicates, max(2, ceil(min_valid_rate * n_requested)))``.
        min_valid_rate: Minimum fraction of requested replicates that must be
            valid in ``(0, 1]`` (default 0.70, matching Phase 3B.1 BLRT).

    Returns:
        DataFrame with backward-compatible core columns
        ``['metric', 'theta_hat', 'z0', 'ci_low', 'ci_high']`` (with ``z0``
        set to ``np.nan`` for percentile intervals) plus diagnostic columns
        ``['ci_method', 'alpha', 'quantile_method', 'n_requested',
        'n_succeeded', 'n_failed', 'n_non_converged', 'n_non_finite',
        'n_valid', 'valid_rate', 'ci_defined', 'ci_quality']``.
    """
    import warnings
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(fitted_estimator)

    if method != "percentile":
        raise ValueError(
            f"Unsupported LCA bootstrap CI method '{method}'. "
            f"Only 'percentile' is supported for LCA bootstrap intervals "
            f"(the legacy Bias-Corrected default was removed in Phase 3B.2 "
            f"due to z0 boundary collapse and affine-transformation asymmetry)."
        )

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.floating, np.integer))
        or not np.isfinite(alpha)
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(
            f"alpha must be a finite float strictly between 0 and 1. Received: {alpha}"
        )
    alpha_f = float(alpha)

    if (
        isinstance(min_valid_rate, bool)
        or not isinstance(min_valid_rate, (int, float, np.floating, np.integer))
        or not np.isfinite(min_valid_rate)
        or not (0.0 < float(min_valid_rate) <= 1.0)
    ):
        raise ValueError(
            f"min_valid_rate must be a finite float in (0, 1]. Received: {min_valid_rate}"
        )
    min_valid_rate_f = float(min_valid_rate)

    if min_valid_replicates is not None:
        if (
            isinstance(min_valid_replicates, bool)
            or not isinstance(min_valid_replicates, (int, np.integer))
            or int(min_valid_replicates) < 2
        ):
            raise ValueError(
                f"min_valid_replicates must be an integer >= 2 (or None). "
                f"Received: {min_valid_replicates}"
            )
        explicit_min_valid = int(min_valid_replicates)
    else:
        explicit_min_valid = None

    if metrics is None:
        metrics = ['BIC', 'AIC', 'SABIC', 'CAIC', 'entropy', 'relative_entropy']

    schema_cols = [
        'metric',
        'theta_hat',
        'z0',
        'ci_low',
        'ci_high',
        'ci_method',
        'alpha',
        'quantile_method',
        'n_requested',
        'n_succeeded',
        'n_failed',
        'n_non_converged',
        'n_non_finite',
        'n_valid',
        'valid_rate',
        'ci_defined',
        'ci_quality',
    ]

    if stats_bootstrap is None:
        stats_df = pd.DataFrame()
    elif isinstance(stats_bootstrap, pd.DataFrame):
        stats_df = stats_bootstrap
    else:
        raise ValueError(
            f"stats_bootstrap must be a pandas DataFrame. Received: {type(stats_bootstrap).__name__}"
        )

    ncomp = int(getattr(fitted_estimator, 'n_components', 0))
    n_samples = int(X.shape[0])

    n_rows = int(len(stats_df))
    attrs = getattr(stats_df, 'attrs', {}) or {}
    n_failed = int(attrs.get('n_failed', 0))
    n_succeeded = int(n_rows)
    n_requested_attr = int(attrs.get('n_requested', n_succeeded + n_failed))
    n_requested = max(n_requested_attr, n_succeeded + n_failed)

    if 'converged' in stats_df.columns and n_rows > 0:
        conv_mask = stats_df['converged'].fillna(False).astype(bool).to_numpy()
    else:
        conv_mask = np.ones(n_rows, dtype=bool)

    n_non_converged = int(np.sum(~conv_mask))
    df_eligible = stats_df.loc[conv_mask] if require_converged else stats_df
    n_eligible = int(len(df_eligible))

    # Proportional validity gate: max(2, ceil(min_valid_rate * n_requested)).
    # For n_requested < 2, effective_min_valid is 2 so CI is guaranteed undefined.
    rate_floor = int(np.ceil(min_valid_rate_f * n_requested)) if n_requested > 0 else 2
    effective_min_valid = max(2, rate_floor)
    if explicit_min_valid is not None:
        effective_min_valid = max(explicit_min_valid, effective_min_valid)

    tail_min_valid = int(np.ceil(2.0 / alpha_f))
    adequate_min_valid = max(100, tail_min_valid)

    if n_failed > 0 or (require_converged and n_non_converged > 0):
        warnings.warn(
            f"[LCA Bootstrap CI] k={ncomp}: excluded {n_failed} failed and "
            f"{n_non_converged if require_converged else 0} non-converged "
            f"replicates out of {n_requested} requested "
            f"(eligible converged replicates={n_eligible}).",
            UserWarning,
            stacklevel=2,
        )

    # Consistent joint replicate set for entropy and relative_entropy when k > 1:
    # never drop or reorder replicates independently for one statistic.
    joint_entropy_mask = None
    if (
        ncomp > 1
        and 'entropy' in df_eligible.columns
        and 'relative_entropy' in df_eligible.columns
    ):
        e_arr = pd.to_numeric(df_eligible['entropy'], errors='coerce').to_numpy(dtype=float)
        r_arr = pd.to_numeric(df_eligible['relative_entropy'], errors='coerce').to_numpy(dtype=float)
        joint_entropy_mask = np.isfinite(e_arr) & np.isfinite(r_arr)

    rows = []
    low_b_warned = False
    selective_warned = False

    for m in metrics:
        if m not in stats_df.columns:
            continue

        # Relative entropy is structurally undefined for single-class (k=1) models.
        if m == 'relative_entropy' and ncomp <= 1:
            continue

        if m == 'entropy':
            theta_hat = float(fitted_estimator.entropy(X))
        elif m == 'relative_entropy':
            ent = float(fitted_estimator.entropy(X))
            theta_hat = float(1.0 - ent / (n_samples * np.log(ncomp)))
        elif m == 'BIC':
            theta_hat = float(fitted_estimator.bic(X))
        elif m == 'AIC':
            theta_hat = float(fitted_estimator.aic(X))
        elif m == 'LL':
            theta_hat = float(fitted_estimator.score(X) * n_samples)
        else:
            metric_fn = getattr(fitted_estimator, m.lower(), None)
            if metric_fn is None:
                continue
            theta_hat = float(metric_fn(X))

        raw_vals = pd.to_numeric(df_eligible[m], errors='coerce').to_numpy(dtype=float)
        if m in ('entropy', 'relative_entropy') and joint_entropy_mask is not None:
            valid_mask = joint_entropy_mask
        else:
            valid_mask = np.isfinite(raw_vals)

        valid_vals = raw_vals[valid_mask]
        n_valid = int(len(valid_vals))
        # Count non-finite values ONLY among eligible rows (avoids double-counting non-converged rows)
        n_non_finite = int(n_eligible - n_valid)
        valid_rate = float(n_valid / n_requested) if n_requested > 0 else 0.0

        if n_non_finite > 0:
            warnings.warn(
                f"[LCA Bootstrap CI] k={ncomp}, metric='{m}': excluded "
                f"{n_non_finite} non-finite (NaN/Inf) value(s) from "
                f"{n_eligible} eligible converged replicates "
                f"(n_valid={n_valid}/{n_requested}, valid_rate={valid_rate:.1%}).",
                UserWarning,
                stacklevel=2,
            )

        if n_requested < 2 or n_valid < effective_min_valid:
            warnings.warn(
                f"[LCA Bootstrap CI] Insufficient valid replicates for k={ncomp}, "
                f"metric='{m}': n_valid={n_valid}/{n_requested} "
                f"(valid_rate={valid_rate:.1%}, minimum required={effective_min_valid} "
                f"under min_valid_rate={min_valid_rate_f:.2f}; "
                f"n_failed={n_failed}, n_non_converged={n_non_converged}, "
                f"n_non_finite={n_non_finite}). "
                f"Returning NaN interval bounds instead of fabricating limits.",
                UserWarning,
                stacklevel=2,
            )
            ci_low = float('nan')
            ci_high = float('nan')
            ci_defined = False
            ci_quality = 'undefined'
        else:
            ci_low = float(
                np.quantile(valid_vals, alpha_f / 2.0, method=quantile_method)
            )
            ci_high = float(
                np.quantile(valid_vals, 1.0 - alpha_f / 2.0, method=quantile_method)
            )
            ci_defined = bool(np.isfinite(ci_low) and np.isfinite(ci_high))

            if not ci_defined:
                ci_quality = 'undefined'
            else:
                is_low_b = (
                    (n_valid < tail_min_valid)
                    or (n_requested < adequate_min_valid and n_valid < adequate_min_valid)
                )
                is_selective_failure = valid_rate < 0.90

                if is_low_b and is_selective_failure:
                    ci_quality = 'low_b_and_selective_failure'
                elif is_low_b:
                    ci_quality = 'low_b_exploratory'
                elif is_selective_failure:
                    ci_quality = 'caution_selective_failure'
                elif n_valid >= adequate_min_valid and valid_rate >= 0.90:
                    ci_quality = 'adequate_replication'
                else:
                    # E.g., n_requested >= 100 and valid_rate >= 0.90, but exclusions
                    # lowered n_valid just below adequate_min_valid (e.g. 95/100).
                    ci_quality = 'caution_selective_failure'

                if is_low_b and not low_b_warned:
                    low_b_warned = True
                    warnings.warn(
                        f"[LCA Bootstrap CI] k={ncomp}: low-B exploratory percentile "
                        f"interval (n_valid={n_valid}/{n_requested}, "
                        f"alpha={alpha_f:g}; dependable tail estimation requires "
                        f"n_valid >= {tail_min_valid} and operational adequacy "
                        f"requires n_valid >= {adequate_min_valid}).",
                        UserWarning,
                        stacklevel=2,
                    )
                if (is_selective_failure or ci_quality == 'caution_selective_failure') and not selective_warned:
                    selective_warned = True
                    warnings.warn(
                        f"[LCA Bootstrap CI] k={ncomp}: selective-failure caution "
                        f"(n_valid={n_valid}/{n_requested}, valid_rate={valid_rate:.1%} < 90%; "
                        f"n_failed={n_failed}, n_non_converged={n_non_converged}, "
                        f"n_non_finite={n_non_finite}). Interpret percentile bounds with caution.",
                        UserWarning,
                        stacklevel=2,
                    )

        rows.append({
            'metric': m,
            'theta_hat': theta_hat,
            'z0': float('nan'),
            'ci_low': ci_low,
            'ci_high': ci_high,
            'ci_method': 'percentile',
            'alpha': alpha_f,
            'quantile_method': quantile_method,
            'n_requested': int(n_requested),
            'n_succeeded': int(n_succeeded),
            'n_failed': int(n_failed),
            'n_non_converged': int(n_non_converged),
            'n_non_finite': int(n_non_finite),
            'n_valid': n_valid,
            'valid_rate': valid_rate,
            'ci_defined': ci_defined,
            'ci_quality': ci_quality,
        })

    out_df = pd.DataFrame(rows, columns=schema_cols)
    out_df.attrs['ci_method'] = 'percentile'
    out_df.attrs['alpha'] = alpha_f
    out_df.attrs['quantile_method'] = quantile_method
    out_df.attrs['require_converged'] = bool(require_converged)
    out_df.attrs['min_valid_replicates'] = effective_min_valid
    out_df.attrs['min_valid_rate'] = min_valid_rate_f
    out_df.attrs['n_requested'] = int(n_requested)
    out_df.attrs['n_succeeded'] = int(n_succeeded)
    out_df.attrs['n_failed'] = int(n_failed)
    out_df.attrs['n_non_converged'] = int(n_non_converged)
    return out_df


def bootstrap_selection_rate(
    bootstrap_stats,
    k_col: str = "n_clusters",
    rep_col: str = "rep",
    metrics=None,
    lower_is_better=None,
    convergence_threshold: float = 0.3
):
    """
    Compute bootstrap selection rates per metric and k.

    For each bootstrap repetition, identifies the 'best' k per metric
    (lowest for information criteria, highest for entropy-based metrics),
    then aggregates across repetitions as percentages.

    Adapted from Adjbootstrap10.py (_boot_selectionRate).

    Args:
        bootstrap_stats: DataFrame from bootstrap_stepmix with columns
            k_col, rep_col, and metrics.
        k_col: Column with k values (default "n_clusters").
        rep_col: Column with repetition index (default "rep").
        metrics: List of metrics. If None: ['AIC', 'BIC', 'CAIC', 'SABIC',
            'entropy', 'relative_entropy'].
        lower_is_better: Metrics where lower is better. If None:
            information criteria (AIC, BIC, CAIC, SABIC).
        convergence_threshold: Min convergence rate per k to include
            (default 0.3 = 30%).

    Returns:
        DataFrame with one row per k and one column per metric,
        containing selection rate in %.
    """
    if bootstrap_stats is None or bootstrap_stats.empty:
        return pd.DataFrame()

    if metrics is None:
        metrics = ['AIC', 'BIC', 'CAIC', 'SABIC', 'entropy', 'relative_entropy']
    if lower_is_better is None:
        lower_is_better = ['AIC', 'BIC', 'CAIC', 'SABIC']

    metrics = [m for m in metrics if m in bootstrap_stats.columns]
    if not metrics:
        return pd.DataFrame()

    df = bootstrap_stats.copy()
    if rep_col not in df.columns:
        df[rep_col] = df.groupby(k_col).cumcount()

    conv_by_k = {}
    if 'converged' in df.columns:
        for k, sub in df.groupby(k_col):
            conv_by_k[k] = sub['converged'].mean()
    else:
        for k in df[k_col].unique():
            conv_by_k[k] = 1.0

    valid_ks = [k for k, conv in conv_by_k.items() if conv >= convergence_threshold]
    if not valid_ks:
        return pd.DataFrame()

    df = df[df[k_col].isin(valid_ks)].copy()
    n_rep = df[rep_col].nunique()
    if n_rep == 0:
        return pd.DataFrame()

    result = {}
    for metric in metrics:
        pivot = df.pivot_table(
            index=rep_col,
            columns=k_col,
            values=metric,
            aggfunc='mean'
        )
        pivot = pivot.dropna(how='all')
        if pivot.empty:
            result[metric] = {k: np.nan for k in valid_ks}
            continue

        if metric in lower_is_better:
            best_k_per_rep = pivot.idxmin(axis=1)
        else:
            best_k_per_rep = pivot.idxmax(axis=1)

        counts = best_k_per_rep.value_counts()
        total_valid = counts.sum()
        if total_valid == 0:
            result[metric] = {k: np.nan for k in valid_ks}
            continue

        result[metric] = {
            k: float(counts.get(k, 0) / total_valid * 100)
            for k in valid_ks
        }

    df_out = pd.DataFrame(result).fillna(0.0)
    df_out.index.name = "n_clusters"
    df_out = df_out.reset_index()
    df_out = df_out.sort_values('n_clusters').reset_index(drop=True)

    return df_out