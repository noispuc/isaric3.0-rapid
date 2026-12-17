# ISARIC RAPID (`isaric` v0.2.0)

**RAPID** (Reusable Analytical Pipelines for Infectious Diseases) is a modular Python package implementing ISARIC's 6-step clinical analytics methodology: data cleaning, preprocessing, statistical/ML modeling, model evaluation, validation, and reporting/visualization.

> **Internal Test Candidate Notice (`v0.2.0`):** The core `RAPID` workflows for **Logistic Regression**, **Survival Analysis (Cox PH + Kaplan-Meier + IPCW Brier/IBS + Grouped KM Calibration)**, and **Latent Class Analysis (LCA with Paired-$H_0$ Parametric BLRT & Type 7 Percentile Bootstrap CIs)** are validated and ready for internal testing. Legacy MkDocs guides under `docs/quick_guide/`, `docs/user_guide/`, and `docs/examples/` reference an obsolete pre-v0.2.0 `RAPID_PipelineFactory` interface and are pending rewrite; use this `README.md`, [CONTRACT.md](CONTRACT.md), and [docs/lca_validation.md](docs/lca_validation.md) as the authoritative v0.2.0 reference.

---

## Requirements

- **Python:** `>= 3.10` (validated reference environment: Python `3.12.14`)
- **Key scientific dependencies:** `pandas>=2.0`, `numpy>=1.24`, `scipy>=1.11`, `scikit-learn>=1.5`, `statsmodels>=0.14`, `lifelines>=0.29`, `stepmix>=3.0.0`, `formulaic>=1.0`, `matplotlib>=3.8`, `plotly>=6.1.1`, `reportlab>=4.0`, `Pillow>=10.0`

## Installation

### From an internal wheel (recommended for internal testing)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install /path/to/isaric-0.2.0-py3-none-any.whl
```

### From a local authorized checkout (editable mode with test tools)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Verify installation:
```bash
python -c "import isaric as isa; print(isa.__version__, isa.__file__)"
```

---

## Quickstart Examples (Synthetic Data)

### 1. Logistic Regression
```python
import numpy as np
import pandas as pd
import isaric as isa

rng = np.random.default_rng(42)
n = 200
x1 = rng.normal(size=n)
x2 = rng.choice(["A", "B"], size=n)
p = 1.0 / (1.0 + np.exp(-(-0.3 + 1.1 * x1 + 0.7 * (x2 == "B"))))
df = pd.DataFrame({"outcome": rng.binomial(1, p), "x1": x1, "x2": x2})

model = isa.RAPID.create(
    data=df,
    model="logistic",
    dependent_var="outcome",
    independent_vars=["x1", "x2"],
)
model.fit(assumptions=True)
model.summary(plots=["forest_plot", "calibration_curve", "binned_residuals"])
model.report(format=["pdf", "csv"])
model.save()
```

### 2. Survival Analysis (Cox PH + KM + IPCW Brier/IBS + Grouped Calibration)
```python
import numpy as np
import pandas as pd
import isaric as isa

rng = np.random.default_rng(11)
n = 200
age = rng.normal(55, 10, size=n)
arm = rng.choice(["Control", "Treatment"], size=n)
rate = 0.04 * np.exp(0.03 * (age - 55) - 0.5 * (arm == "Treatment"))
t_ev = rng.exponential(1.0 / rate)
t_c = rng.uniform(10.0, 40.0, size=n)
df = pd.DataFrame({
    "time": np.minimum(t_ev, t_c),
    "event": (t_ev <= t_c).astype(int),
    "age": age,
    "arm": arm,
})

model = isa.RAPID.create(
    data=df,
    model="survival",
    duration_var="time",
    event_var="event",
    independent_vars=["age", "arm"],
    group_var="arm",
    target_time=15.0,
)
model.fit(calibration=True)
model.summary(plots=["compare_survival_curves", "brier_score", "calibration_plot"])
model.report(format=["pdf", "csv"])
model.save()
```

### 3. Latent Class Analysis (LCA)
```python
import isaric as isa
from tests.lca.synthetic_data import generate_synthetic_lca_data

df = generate_synthetic_lca_data(n_samples=150, seed=42)
indicators = [c for c in df.columns if c != "severe"]

model = isa.RAPID.create(
    data=df,
    model="lca",
    measurement_vars=indicators,
    outcome="severe",
    n_clusters=3,
    n_init=5,
    max_iter=500,
    random_seed=42,
)
# Use n_iterations >= 100 for standard inference (lower values only for fast smoke runs)
model.fit(bootstrap=True, n_iterations=20, param_grid={"n_clusters": [1, 2, 3, 4]})
model.summary(k=3, plots=["information_criteria", "bootstrap_metrics_ic", "radar_plot"])
model.decide(selected=True, k=3, reason="Supported by BIC, BLRT, and clinical interpretability")
model.report(format=["pdf", "csv", "png"])
model.save()
```

---

## Automated Testing & Scientific Baseline Verification

```bash
# Default fast automated suite (synthetic data only; no private files required)
pytest tests -q

# Full suite including LCA Scientific Baseline v2 Tier B (B=100)
RAPID_RUN_TIER_B_BASELINE=1 pytest tests -q

# Verify committed LCA Scientific Baseline v2 fixtures (Tiers A, B, and C)
python scripts/lca/generate_scientific_baseline_v2.py --verify --include-tier-b
```

---

## Package Structure

- `src/isaric/` — Core package (`rapid.py`, `datacleaning/`, `preprocessing/`, `modeling/`, `modelevaluation/`, `validation/`, `visualization/`)
- `tests/` — Automated pytest suite (including `tests/fixtures/lca_scientific_baseline_v2/`)
- `scripts/lca/` — Reproducible LCA scientific baseline verification scripts
- `docs/` — Technical validation (`docs/lca_validation.md`) and MkDocs documentation
- `CONTRACT.md` — Authoritative v0.2.0 public API contract

## Data Governance & Privacy Notice

All automated tests and Scientific Baseline v2 fixtures use **synthetic data only** and do not require any clinical dataset. Pre-existing files under `data/` are excluded from built wheels and remain under repository governance review; do not redistribute raw repository checkouts or Git history containing `data/` without explicit authorization. Local `.feather` files are excluded via `.gitignore`.
