# CONTRACT.md — RAPID Pipeline Contract (v0.2.0)

- **Package:** `isaric` v`0.2.0`
- **Status:** Active v0.2.0 Interface Contract
- **Authoritative Reference:** `src/isaric/rapid.py`

> **Migration Note:** Pre-v0.2.0 documentation under `docs/quick_guide/`, `docs/user_guide/`, and `docs/examples/` references an obsolete `RAPID_PipelineFactory` / `RAPID_Pipeline` API that no longer exists. Use the `RAPID` class contract below.

---

## 1. Overview

This document defines the public contract for **ISARIC RAPID** (Reusable Analytical Pipelines for Infectious Diseases). Every analytical family implements a consistent lifecycle:

`RAPID.create()` -> `model.fit()` -> `model.summary()` -> `model.validation()` -> `model.decide()` -> `model.report()` / `model.save()`

### 1.1 Package Structure

```text
src/isaric/
├── __init__.py          # Public exports (__all__)
├── rapid.py             # RAPID abstract base class & shared reporting/persistence
├── datacleaning/        # Step 1: Clean class & cleaning helpers
├── preprocessing/       # Step 2: Preprocess class & preprocessing helpers
├── modeling/            # Step 3: regression.py, survival.py, clustering.py, treebased.py, predictive.py, descriptive.py
├── modelevaluation/     # Step 4: metrics.py, assumptions.py, calibration.py, bootstrap.py, gridsearch.py, crossvalidation.py, traintest.py
├── validation/          # Step 5: external.py, sensitivity.py, subgroup.py, netprofit.py
└── visualization/       # Step 6: forestplots.py, lineplots.py, survivalcurves.py, barplots.py, heatmaps.py, sankey.py, upsetplots.py
```

---

## 2. Public Interface Summary

| Entry Point | Kind | Required | Returns | Notes |
|---|---|:---:|---|---|
| `Clean(...).execute(df)` | Class (`datacleaning`) | Optional | `DataFrame` | Step 1 data cleaning (class API; no standalone `clean()` function) |
| `Preprocess(...).execute(df)` | Class (`preprocessing`) | Optional | `DataFrame` | Step 2 preprocessing (class API; no standalone `preprocess()` function) |
| `RAPID.create(data, model, **params)` | `@classmethod` | Yes | `RAPID` subclass | Instantiates `logistic`, `glm`, `survival`, `lca`, `kmeans`, `decision_tree`, `random_forest`, `xgboost`, `lightgbm`, `catboost`, `lasso`, `ridge`, `elastic_net`, `svm`, `logistic_l2`, or `descriptive` |
| `model.fit(...)` | Instance method | Yes | `self` (`RAPID`) | Fits model, computes metrics, optional assumptions/calibration/CV/bootstrap |
| `model.summary(...)` | Instance method | Optional | `None` | Prints tables (`table_format="full" \| "short"`) and displays plots |
| `model.validation(...)` | Instance method | Optional | `Dict` | External validation, sensitivity, subgroups, net benefit (never refits model) |
| `model.decide(...)` | Instance method | Optional | `self` (`RAPID`) | Records formal selection decision (and `k` for LCA) for `report()` and `save()` |
| `model.report(models=None, format=None)` | Instance method | Optional | `None` | Exports `["pdf"]` (default), `"csv"`, and/or `"png"` with timestamped filenames in CWD |
| `model.save()` | Instance method | Optional | `self` (`RAPID`) | Writes `<model_id>-<timestamp>.rapid` ZIP (`metadata.json` strict RFC 8259 JSON + `model.pkl`) in CWD |
| `load()` / `RAPID.load()` | Not implemented | N/A | N/A | **Not yet implemented in v0.2.0.** Archives can be inspected with `zipfile`, `json`, and `pickle`. |

---

## 3. Exact v0.2.0 Method Signatures

### 3.1 `RAPID.create()`
```python
@classmethod
def create(cls, data: pd.DataFrame, model: str, **params) -> "RAPID": ...
```
Key model-family parameters:
- **Logistic (`model="logistic"`):** `dependent_var`, `independent_vars`, `formula=None`, `link="logit"`, `labels=None`
- **GLM (`model="glm"`):** `dependent_var`, `independent_vars`, `formula=None`, `family="gaussian"`, `link="identity"`, `labels=None`
- **Survival (`model="survival"`):** `duration_var="AVAL"`, `event_var=None`, `censoring_var=None`, `independent_vars=None`, `formula=None`, `avalu_var="AVALU"`, `penalizer=0.1`, `target_time=None`, `labels=None`, `group_var=None`
- **LCA (`model="lca"`):** `measurement_vars=None`, `n_clusters=3`, `n_init=5`, `max_iter=500`, `random_seed=42`, `outcome=None`

### 3.2 `model.fit()`
```python
def fit(
    self,
    metrics: Optional[List[str]] = None,
    cross_validation: bool = False,
    k_folds: int = 5,
    repetitions: int = 1,
    calibration: bool = False,
    assumptions: Optional[bool] = None,       # Default True for Survival, False otherwise
    train_test: bool = False,
    test_size: Optional[float] = None,
    grid_search: bool = False,
    param_grid: Optional[Dict] = None,
    selection_metric: str = "auto",
    bootstrap: bool = False,
    bootstrap_type: str = "auto",             # Non-LCA regression/survival default: bias_corrected; LCA always uses parametric Type 7 percentile CI
    n_iterations: Optional[int] = None,       # Default 100 for LCA, 1000 for other families
    balancing: Optional[str] = None,
    threshold: float = 0.5,
    recalibrate: bool = False,
    recalibrate_on: str = "train",
) -> "RAPID": ...
```

### 3.3 `model.summary()`
```python
def summary(
    self,
    table_format: str = "full",               # "full" or "short"
    plots: Optional[List[str]] = None,        # None = family defaults; [] = suppress plots
    compare: Optional[List["RAPID"]] = None,
    reorder: Optional[Dict] = None,
    k: Optional[int] = None,                  # LCA exploratory inspection only (never mutates fitted_model)
) -> None: ...
```

Supported plot keys by core family:
- **Logistic:** `forest_plot`, `confusion_matrix`, `calibration_curve`, `binned_residuals`, `cooks_distance` (defaults: `binned_residuals`, `cooks_distance`)
- **Survival:** `forest_plot`, `survival_curve`, `compare_survival_curves` (when `group_var` set), `schoenfeld_residuals`, `martingale_residuals`, `deviance_residuals`, `log_minus_log`, `cox_snell_residuals`, `dfbeta`, `brier_score`, `roc_time_dependent`, `calibration_plot` (default: `compare_survival_curves` or `survival_curve`)
- **LCA:** `information_criteria`, `ll_curve`, `entropy_curve`, `relative_entropy_curve`, `radar_plot`, `profile_heatmap`, `cluster_distribution`, `crosstab` (when `outcome` set), plus `bootstrap_metrics_ic`, `bootstrap_metrics_entropy`, `selection_rate` (when `bootstrap=True`)

### 3.4 `model.validation()`
```python
def validation(
    self,
    external_data: Optional[pd.DataFrame] = None,
    sensitivity: bool = False,
    subgroups: Optional[List[str]] = None,
    net_benefit: bool = False,
    times: Optional[np.ndarray] = None,           # Survival IPCW Brier/IBS time grid
    censoring_source: Optional[str] = None,       # Survival: "external" or "training"
) -> Dict: ...
```

### 3.5 `model.decide()`, `model.report()`, and `model.save()`
```python
def decide(
    self,
    selected: bool = True,
    reason: Optional[str] = None,
    k: Optional[int] = None,
    notes: Optional[str] = None,
) -> "RAPID": ...

def report(
    self,
    models: Optional[List["RAPID"]] = None,       # Instance method: call model.report(models=[...])
    format: Optional[List[str]] = None,           # Default ["pdf"]; options: "pdf", "csv", "png"
) -> None: ...

def save(self) -> "RAPID": ...                    # Auto-named <model_id>-<timestamp>.rapid in CWD
```

---

## 4. Persistence Contract (`.rapid` Archive)

- `model.save()` creates a ZIP archive `<model_id>-<timestamp>.rapid` containing:
  - `metadata.json`: Strict RFC 8259 JSON (`allow_nan=False`; non-finite floats such as `NaN` or `Inf` serialize as `null`) recording `model_id`, `model_type`, `rapid_version`, `python_version`, `library_versions`, `key_metrics`, `validation_log`, `decision`, and (for LCA) `reference_k`, `selected_k`, `serialized_model_k`, `serialized_model_role`, and `decision_status`.
  - `model.pkl`: Pickled fitted underlying estimator (`StepMix`, `GLMResultsWrapper`, `CoxPHFitter`, etc.). Note: `model.pkl` stores the fitted estimator only (not the full `RAPID` wrapper or `formulaic` model spec).
