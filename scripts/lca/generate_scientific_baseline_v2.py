"""
Reproducible generator and verifier for RAPID LCA Scientific Baseline v2.

Produces 100% deterministic, synthetic-only scientific baseline fixtures in
``tests/fixtures/lca_scientific_baseline_v2/`` (or a custom ``--output-dir``),
covering:

- Tier A (Fast regression): synthetic true K=3 (N=150, p=13, seed=42),
  k=[1, 2, 3, 4], bootstrap=False, B=6, and B=20.
- Tier B (Scientific validation): B=100 for synthetic true K=3 (k=[1, 2, 3, 4])
  and synthetic true K=1 null (N=150, p=13, seed=777, k=[1, 2]).
- Tier C (Historical invariance): synthetic true K=3, k=1..15 (bootstrap=False),
  k=1..10 (bootstrap=True, B=6), and k=1..4 class weights/profiles.

Usage:
    # Verify existing tracked baseline fixtures (fast Tier A + Tier C k=1..15):
    .venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --verify

    # Verify all tiers including B=100 inferential benchmarks:
    .venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --verify --include-tier-b

    # Regenerate into a custom directory (without touching tracked fixtures):
    .venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --output-dir /tmp/lca_v2_repro

Privacy policy:
- Strictly synthetic-only. Never reads or exports any clinical Feather file,
  patient-level record, or aggregate clinical statistic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import isaric as isa
from tests.lca.synthetic_data import LCA_SYMPTOM_VARS, generate_synthetic_lca_data

DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "lca_scientific_baseline_v2"
ALGORITHM_SOURCE_COMMIT_SHORT = "31a75c8"
ALGORITHM_SOURCE_COMMIT_FULL = "31a75c8bdfa1202587e82213e9d81ed73a200692"
HISTORICAL_REFERENCE_COMMIT_SHORT = "c2b15e1"
HISTORICAL_REFERENCE_COMMIT_FULL = "c2b15e10d309ac3127f9937369b7a5013ad7632a"
PHASE3B1_BLRT_COMMIT_SHORT = "1c31e9c"
PHASE3B1_BLRT_COMMIT_FULL = "1c31e9c820fb69a69f07c62be3aae8b873c77735"


def generate_synthetic_null_k1_data(
    n_samples: int = 150,
    n_vars: int = 13,
    seed: int = 777,
    symptom_vars: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Generate a deterministic single-class (true K=1) binary dataset of
    independent Bernoulli indicators matching Phase 3B.1/3B.2 null tests.
    """
    cols = list(symptom_vars) if symptom_vars is not None else list(LCA_SYMPTOM_VARS[:n_vars])
    rng = np.random.default_rng(seed)
    probs = np.linspace(0.20, 0.80, len(cols))
    mat = rng.binomial(1, probs, size=(n_samples, len(cols))).astype(int)
    for j in range(len(cols)):
        if mat[:, j].sum() == 0:
            mat[0, j] = 1
        elif mat[:, j].sum() == n_samples:
            mat[0, j] = 0
    return pd.DataFrame(mat, columns=cols)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and replace NaN/Inf with None for RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        return None if not np.isfinite(fval) else fval
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    return obj


def _write_strict_json(path: Path, payload: Dict[str, Any]) -> None:
    clean = _sanitize_for_strict_json(payload)
    path.write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _collect_software_versions() -> Dict[str, str]:
    import lifelines
    import matplotlib as mpl
    import plotly
    import scipy
    import sklearn
    import statsmodels
    import stepmix

    return {
        "rapid": str(isa.__version__),
        "python": sys.version.split()[0],
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scipy": str(scipy.__version__),
        "scikit-learn": str(sklearn.__version__),
        "stepmix": str(stepmix.__version__),
        "plotly": str(plotly.__version__),
        "matplotlib": str(mpl.__version__),
        "statsmodels": str(statsmodels.__version__),
        "lifelines": str(lifelines.__version__),
    }


def _extract_class_profiles(model) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k_val, est in sorted(model.model_objects.items()):
        weights = [float(w) for w in np.asarray(est.weights_).ravel()]
        pis = np.asarray(est.get_parameters()["measurement"]["pis"])
        probs = pis[:, :, 1] if pis.ndim == 3 else pis
        if probs.shape[0] == len(LCA_SYMPTOM_VARS) and probs.shape[1] == int(k_val):
            probs = probs.T
        out[str(int(k_val))] = {
            "weights": weights,
            "item_probs_class_by_feature": [[float(v) for v in row] for row in probs],
        }
    return out


def _fit_lca(
    df: pd.DataFrame,
    k_values: List[int],
    n_clusters_ref: int,
    bootstrap: bool,
    n_iterations: Optional[int] = None,
    random_seed: int = 42,
):
    model = isa.RAPID.create(
        data=df,
        model="lca",
        n_clusters=n_clusters_ref,
        measurement_vars=list(LCA_SYMPTOM_VARS),
        random_seed=random_seed,
    )
    fit_kwargs: Dict[str, Any] = {
        "bootstrap": bootstrap,
        "param_grid": {"n_clusters": list(k_values)},
    }
    if bootstrap and n_iterations is not None:
        fit_kwargs["n_iterations"] = int(n_iterations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(**fit_kwargs)
    return model


def _save_lca_outputs(syn_dir: Path, prefix: str, model, save_selection_rate: bool = True) -> None:
    model.grid_results.to_csv(syn_dir / f"{prefix}_grid.csv", index=False)
    lrt = getattr(model, "lrt_results", None) or {}
    if lrt.get("blrt") is not None:
        lrt["blrt"].to_csv(syn_dir / f"{prefix}_blrt.csv", index=False)
    if lrt.get("ci_bootstrap") is not None:
        lrt["ci_bootstrap"].to_csv(syn_dir / f"{prefix}_ci_bootstrap.csv", index=False)
    if save_selection_rate and lrt.get("selection_rate") is not None:
        lrt["selection_rate"].to_csv(syn_dir / f"{prefix}_selection_rate.csv", index=False)


def _summarize_bootstrap_run(model) -> Dict[str, Any]:
    lrt = model.lrt_results
    blrt_df = lrt["blrt"]
    ci_df = lrt["ci_bootstrap"]

    blrt_summary = {}
    for _, row in blrt_df.iterrows():
        pair_key = f"{int(row['k_null'])}->{int(row['n_clusters'])}"
        blrt_summary[pair_key] = {
            "lr_observed": float(row["lr_observed"]),
            "blrt_p_value": float(row["blrt_p_value"]),
            "n_requested": int(row["n_requested"]),
            "n_valid": int(row["n_valid"]),
            "n_failed": int(row["n_failed"]),
            "n_converged_null": int(row["n_converged_null"]),
            "n_converged_alt": int(row["n_converged_alt"]),
            "n_negative_lr": int(row["n_negative_lr"]),
        }

    ci_summary = {}
    for k, sub in ci_df.groupby("n_clusters"):
        first = sub.iloc[0]
        ci_summary[str(int(k))] = {
            "n_requested": int(first["n_requested"]),
            "n_valid": int(first["n_valid"]),
            "n_failed": int(first["n_failed"]),
            "n_non_converged": int(first["n_non_converged"]),
            "valid_rate": float(first["valid_rate"]),
            "ci_defined_all": bool(sub["ci_defined"].all()),
            "ci_quality": str(first["ci_quality"]),
        }

    return {"blrt": blrt_summary, "ci_bootstrap": ci_summary}


def build_methodology_spec() -> Dict[str, Any]:
    """Return the machine-readable scientific methodology specification for v2."""
    return {
        "spec_version": "v2",
        "algorithm_source_commit": ALGORITHM_SOURCE_COMMIT_SHORT,
        "optimizer_settings": {
            "framework": "stepmix",
            "measurement": "bernoulli",
            "n_init": 5,
            "max_iter": 500,
            "abs_tol": 1e-10,
            "rel_tol": 0.0,
        },
        "rng_isolation": {
            "mechanism": "NumPy SeedSequence per-k and per-replicate stream isolation",
            "sampling_immutability": "Deep-copied StepMix estimator with recursively re-seeded internal _mm/_sm RandomState objects; fitted_estimator is never mutated",
            "refit_seeding": "Independent 31-bit integer seed derived per replicate via SeedSequence.spawn()",
        },
        "blrt_methodology": {
            "algorithm": "Paired same-sample H0 parametric BLRT (McLachlan 1987; Nylund, Asparouhov & Muthen 2007; Dziak, Lanza & Tan 2014)",
            "monte_carlo_p_value_formula": "p = (1 + sum(LR_b* >= LR_obs)) / (B_valid + 1)",
            "finite_bootstrap_reference": "Davison & Hinkley (1997); Phipson & Smyth (2010)",
            "sampling_distribution": "Exclusively under fitted H0 (k-1) model",
            "pairing_invariant": "Fresh H0 (k-1) and H1 (k) multistart EM clones fitted to the identical bootstrap dataset X_b*",
            "retry_policy": "Single optimization retry with 2x n_init (at least n_init + 5) and 2x max_iter on non-convergence or LR_b* < -1e-6; no silent clamping to zero",
            "neg_lr_tol": 1e-6,
            "min_valid_rate": 0.70,
            "effective_min_valid_formula": "max(min(B, 3), ceil(0.70 * B))",
            "default_n_iterations_lca": 100,
            "low_b_warning_threshold": 100,
        },
        "percentile_ci_methodology": {
            "method": "percentile",
            "quantile_method": "linear",
            "quantile_definition": "Hyndman & Fan Type 7 linear interpolation (NumPy default)",
            "alpha": 0.05,
            "confidence_level": 0.95,
            "formula_low": "np.quantile(theta_star_valid, alpha / 2, method='linear')",
            "formula_high": "np.quantile(theta_star_valid, 1 - alpha / 2, method='linear')",
            "z0_column_value": None,
            "require_converged": True,
            "min_valid_rate": 0.70,
            "effective_min_valid_formula": "max(2, ceil(min_valid_rate * n_requested)) (undefined for n_requested < 2)",
            "undefined_ci_policy": "Return NaN bounds with ci_defined=False, ci_quality='undefined', and UserWarning; never fabricate [0, 0]",
            "k1_relative_entropy_policy": "Structurally undefined for k=1; omitted from ci_bootstrap and NaN in grid_results",
            "entropy_relative_entropy_affine_symmetry": {
                "relation": "R = 1 - E / (N * log(k)) for k > 1",
                "ci_low_identity": "CI_low(R) = 1 - CI_high(E) / (N * log(k))",
                "ci_high_identity": "CI_high(R) = 1 - CI_low(E) / (N * log(k))",
                "joint_replicate_mask": "Evaluated on the identical joint finite converged replicate mask",
            },
            "replicate_quality_rules": {
                "undefined": "n_requested < 2 or n_valid < effective_min_valid or non-finite CI bounds",
                "low_b_and_selective_failure": "ci_defined=True, is_low_b=True, and valid_rate < 0.90",
                "low_b_exploratory": "ci_defined=True, is_low_b=True (n_valid < ceil(2/alpha) or (n_requested < max(100, ceil(2/alpha)) and n_valid < max(100, ceil(2/alpha)))), and valid_rate >= 0.90",
                "caution_selective_failure": "ci_defined=True, is_low_b=False, and (valid_rate < 0.90 or n_valid < max(100, ceil(2/alpha)))",
                "adequate_replication": "ci_defined=True, n_valid >= max(100, ceil(2/alpha)), and valid_rate >= 0.90",
            },
        },
        "selection_and_decision_semantics": {
            "automatic_k_selection": False,
            "reference_k_policy": "Retained as user-specified n_clusters (or grid max if omitted)",
            "decide_api": "Explicit human decision recorded via RAPID.decide(selected=..., k=..., reason=...)",
        },
    }


def build_tolerances_spec() -> Dict[str, Any]:
    """Return explicit numerical comparison tolerances for v2 verification."""
    return {
        "schema_version": "v2",
        "observed_fit_metrics": {
            "metrics": ["LL", "AIC", "BIC", "CAIC", "SABIC", "entropy", "relative_entropy", "ave_pp_min", "occ_k_min", "min_mm_f", "min_class_perc", "lrt_statistic", "lrt_p_value"],
            "rtol": 1e-9,
            "atol": 1e-9,
            "notes": "Observed-data EM solutions are deterministic on fixed software stack; 1e-9 allows minor BLAS/platform rounding across clean clones.",
        },
        "class_weights_and_profiles": {
            "rtol": 1e-9,
            "atol": 1e-9,
            "notes": "Evaluated on fixed seed=42 synthetic k=1..4 solutions.",
        },
        "blrt_statistics": {
            "lr_observed": {"rtol": 1e-9, "atol": 1e-9},
            "blrt_p_value_exact_same_stack": {"rtol": 1e-12, "atol": 1e-12},
            "replicate_counts": {"exact_integer_match": True},
        },
        "percentile_ci_bounds": {
            "theta_hat": {"rtol": 1e-9, "atol": 1e-9},
            "ci_low_and_ci_high": {"rtol": 1e-9, "atol": 1e-9},
            "valid_rate": {"rtol": 1e-12, "atol": 1e-12},
            "replicate_counts_and_quality_labels": {"exact_match": True},
        },
        "entropy_affine_symmetry": {
            "atol": 1e-12,
            "notes": "Exact decreasing-affine identity for Type 7 linear quantiles on joint replicate set.",
        },
        "comparison_rules": [
            "Never compare runs with different bootstrap counts B as direct numerical equivalents.",
            "Never compare runs using different RNG streams or seeds as direct numerical equivalents.",
            "Legacy c2b15e1 comparisons expect INVARIANT observed metrics and EXPECTED_SCIENTIFIC_CORRECTION for BLRT and percentile CI outputs.",
        ],
    }


def generate_baseline(
    output_dir: Path,
    reconciliation_csv_src: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate all synthetic baseline v2 fixtures, specs, README, and manifest."""
    syn_dir = output_dir / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)

    df_syn = generate_synthetic_lca_data(n_samples=150, seed=42, include_outcome=True)
    df_null = generate_synthetic_null_k1_data(n_samples=150, n_vars=13, seed=777)

    # --- Tier A: Fast regression ---
    m_a0 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=False, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_a_fast_k1_4_no_bootstrap", m_a0, save_selection_rate=False)
    _write_strict_json(syn_dir / "tier_c_class_profiles_k1_4.json", _extract_class_profiles(m_a0))

    m_a6 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=True, n_iterations=6, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_a_fast_k1_4_b6", m_a6)

    m_a20 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=True, n_iterations=20, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_a_fast_k1_4_b20", m_a20)

    # --- Tier B: Scientific validation (B=100) ---
    m_b3 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=3, bootstrap=True, n_iterations=100, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_b_scientific_true_k3_b100", m_b3)

    m_b1 = _fit_lca(df_null, [1, 2], n_clusters_ref=2, bootstrap=True, n_iterations=100, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_b_scientific_true_k1_null_b100", m_b1, save_selection_rate=False)

    # --- Tier C: Historical invariance ---
    m_c15 = _fit_lca(df_syn, list(range(1, 16)), n_clusters_ref=4, bootstrap=False, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_c_historical_k1_15_no_bootstrap", m_c15, save_selection_rate=False)

    m_c10 = _fit_lca(df_syn, list(range(1, 11)), n_clusters_ref=4, bootstrap=True, n_iterations=6, random_seed=42)
    _save_lca_outputs(syn_dir, "tier_c_historical_k1_10_b6", m_c10, save_selection_rate=False)

    # Write specs
    meth_spec = build_methodology_spec()
    tol_spec = build_tolerances_spec()
    _write_strict_json(output_dir / "methodology_spec.json", meth_spec)
    _write_strict_json(output_dir / "tolerances.json", tol_spec)

    # Copy synthetic-only legacy reconciliation table if provided
    rec_summary = None
    rec_dst = output_dir / "legacy_reconciliation_c2b15e1_to_v2.csv"
    if reconciliation_csv_src is not None and reconciliation_csv_src.is_file():
        rec_df = pd.read_csv(reconciliation_csv_src)
        rec_df.to_csv(rec_dst, index=False)
    if rec_dst.is_file():
        rec_df = pd.read_csv(rec_dst)
        counts = rec_df["category"].value_counts().to_dict()
        rec_summary = {
            "reference_commit": HISTORICAL_REFERENCE_COMMIT_SHORT,
            "INVARIANT": int(counts.get("INVARIANT", 0)),
            "EXPECTED_SCIENTIFIC_CORRECTION": int(counts.get("EXPECTED_SCIENTIFIC_CORRECTION", 0)),
            "UNINTENDED_REGRESSION": int(counts.get("UNINTENDED_REGRESSION", 0)),
            "scope": "Synthetic-only comparisons (k=1..4 no-bootstrap & B=6, k=1..15 no-bootstrap, k=1..10 B=6 observed & BLRT, k=1..4 class weights & item profiles)",
        }

    # Build allowlist of fixture files with SHA-256 digests (excluding manifest.json itself)
    allowlist_entries: List[Dict[str, Any]] = []
    for fpath in sorted(output_dir.rglob("*")):
        if not fpath.is_file() or fpath.name == "manifest.json":
            continue
        rel = fpath.relative_to(output_dir).as_posix()
        allowlist_entries.append({
            "path": rel,
            "sha256": _sha256_file(fpath),
            "bytes": int(fpath.stat().st_size),
            "dataset_type": "synthetic_only" if rel.startswith("synthetic/") or rel.endswith(".csv") else "metadata_and_spec",
            "contains_clinical_data": False,
        })

    manifest: Dict[str, Any] = {
        "baseline_schema_version": "v2",
        "baseline_name": "RAPID LCA Scientific Baseline v2",
        "algorithm_source_commit_short": ALGORITHM_SOURCE_COMMIT_SHORT,
        "algorithm_source_commit_full": ALGORITHM_SOURCE_COMMIT_FULL,
        "historical_reference_commit_short": HISTORICAL_REFERENCE_COMMIT_SHORT,
        "historical_reference_commit_full": HISTORICAL_REFERENCE_COMMIT_FULL,
        "phase3b1_blrt_reference_commit_short": PHASE3B1_BLRT_COMMIT_SHORT,
        "phase3b1_blrt_reference_commit_full": PHASE3B1_BLRT_COMMIT_FULL,
        "provenance_note": (
            "Generated from finalized LCA algorithm commit 31a75c8. "
            "The baseline fixture commit SHA is intentionally omitted from this manifest "
            "to avoid self-referential commit hashes."
        ),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "software_versions": _collect_software_versions(),
        "dataset_identification": {
            "tracked_datasets": [
                {
                    "id": "synthetic_true_k3_n150_p13_seed42",
                    "type": "synthetic_only",
                    "n_observations": 150,
                    "n_measurement_vars": 13,
                    "measurement_vars": list(LCA_SYMPTOM_VARS),
                    "true_k": 3,
                    "contains_sensitive_data": False,
                },
                {
                    "id": "synthetic_true_k1_null_n150_p13_seed777",
                    "type": "synthetic_only",
                    "n_observations": 150,
                    "n_measurement_vars": 13,
                    "measurement_vars": list(LCA_SYMPTOM_VARS),
                    "true_k": 1,
                    "contains_sensitive_data": False,
                },
            ],
            "clinical_data_policy": (
                "No clinical records, Feather extracts, or clinical aggregate summaries are "
                "included in the tracked baseline. Optional local clinical validation remains "
                "strictly untracked and local-only."
            ),
        },
        "synthetic_generators": {
            "synthetic_true_k3_n150_p13_seed42": {
                "function": "tests.lca.synthetic_data.generate_synthetic_lca_data",
                "parameters": {"n_samples": 150, "seed": 42, "include_outcome": True},
                "true_class_proportions": [0.50, 0.30, 0.20],
                "base_item_probabilities": [
                    [0.92, 0.78, 0.82, 0.12, 0.10, 0.15, 0.18, 0.05, 0.08, 0.20, 0.06, 0.08, 0.22],
                    [0.85, 0.55, 0.65, 0.68, 0.75, 0.80, 0.30, 0.15, 0.12, 0.35, 0.18, 0.15, 0.35],
                    [0.95, 0.88, 0.90, 0.55, 0.65, 0.70, 0.78, 0.35, 0.60, 0.85, 0.82, 0.78, 0.85],
                ],
                "zero_variance_guard": "Flips row 0 indicator if any column is all-0 or all-1",
            },
            "synthetic_true_k1_null_n150_p13_seed777": {
                "function": "scripts.lca.generate_scientific_baseline_v2.generate_synthetic_null_k1_data",
                "parameters": {"n_samples": 150, "n_vars": 13, "seed": 777},
                "true_class_proportions": [1.0],
                "item_probabilities": "np.linspace(0.20, 0.80, 13) independent Bernoulli items",
                "zero_variance_guard": "Flips row 0 indicator if any column is all-0 or all-1",
            },
        },
        "optimizer_settings": meth_spec["optimizer_settings"],
        "blrt_methodology": meth_spec["blrt_methodology"],
        "percentile_ci_methodology": meth_spec["percentile_ci_methodology"],
        "numerical_tolerances": tol_spec,
        "benchmarks": {
            "tier_a_fast_regression": {
                "dataset_id": "synthetic_true_k3_n150_p13_seed42",
                "n_observations": 150,
                "k_grid": [1, 2, 3, 4],
                "reference_k": 4,
                "random_seed": 42,
                "runs": {
                    "no_bootstrap": {
                        "bootstrap": False,
                        "n_iterations": None,
                        "files": ["synthetic/tier_a_fast_k1_4_no_bootstrap_grid.csv"],
                    },
                    "B=6": {
                        "bootstrap": True,
                        "n_iterations": 6,
                        "files": [
                            "synthetic/tier_a_fast_k1_4_b6_grid.csv",
                            "synthetic/tier_a_fast_k1_4_b6_blrt.csv",
                            "synthetic/tier_a_fast_k1_4_b6_ci_bootstrap.csv",
                            "synthetic/tier_a_fast_k1_4_b6_selection_rate.csv",
                        ],
                        "summary": _summarize_bootstrap_run(m_a6),
                    },
                    "B=20": {
                        "bootstrap": True,
                        "n_iterations": 20,
                        "files": [
                            "synthetic/tier_a_fast_k1_4_b20_grid.csv",
                            "synthetic/tier_a_fast_k1_4_b20_blrt.csv",
                            "synthetic/tier_a_fast_k1_4_b20_ci_bootstrap.csv",
                            "synthetic/tier_a_fast_k1_4_b20_selection_rate.csv",
                        ],
                        "summary": _summarize_bootstrap_run(m_a20),
                    },
                },
            },
            "tier_b_scientific_validation": {
                "runs": {
                    "true_k3_B100": {
                        "dataset_id": "synthetic_true_k3_n150_p13_seed42",
                        "n_observations": 150,
                        "k_grid": [1, 2, 3, 4],
                        "reference_k": 3,
                        "random_seed": 42,
                        "bootstrap": True,
                        "n_iterations": 100,
                        "files": [
                            "synthetic/tier_b_scientific_true_k3_b100_grid.csv",
                            "synthetic/tier_b_scientific_true_k3_b100_blrt.csv",
                            "synthetic/tier_b_scientific_true_k3_b100_ci_bootstrap.csv",
                            "synthetic/tier_b_scientific_true_k3_b100_selection_rate.csv",
                        ],
                        "summary": _summarize_bootstrap_run(m_b3),
                    },
                    "true_k1_null_B100": {
                        "dataset_id": "synthetic_true_k1_null_n150_p13_seed777",
                        "n_observations": 150,
                        "k_grid": [1, 2],
                        "reference_k": 2,
                        "random_seed": 42,
                        "bootstrap": True,
                        "n_iterations": 100,
                        "files": [
                            "synthetic/tier_b_scientific_true_k1_null_b100_grid.csv",
                            "synthetic/tier_b_scientific_true_k1_null_b100_blrt.csv",
                            "synthetic/tier_b_scientific_true_k1_null_b100_ci_bootstrap.csv",
                        ],
                        "summary": _summarize_bootstrap_run(m_b1),
                    },
                },
            },
            "tier_c_historical_invariance": {
                "dataset_id": "synthetic_true_k3_n150_p13_seed42",
                "n_observations": 150,
                "reference_k": 4,
                "random_seed": 42,
                "runs": {
                    "k1_15_no_bootstrap": {
                        "k_grid": list(range(1, 16)),
                        "bootstrap": False,
                        "n_iterations": None,
                        "files": [
                            "synthetic/tier_c_historical_k1_15_no_bootstrap_grid.csv",
                            "synthetic/tier_c_class_profiles_k1_4.json",
                        ],
                    },
                    "k1_10_B6": {
                        "k_grid": list(range(1, 11)),
                        "bootstrap": True,
                        "n_iterations": 6,
                        "files": [
                            "synthetic/tier_c_historical_k1_10_b6_grid.csv",
                            "synthetic/tier_c_historical_k1_10_b6_blrt.csv",
                            "synthetic/tier_c_historical_k1_10_b6_ci_bootstrap.csv",
                        ],
                        "summary": _summarize_bootstrap_run(m_c10),
                    },
                },
            },
        },
        "legacy_reconciliation_summary": rec_summary,
        "privacy_and_hygiene": {
            "tracked_scope": "synthetic_only_and_metadata",
            "clinical_fixtures_excluded": True,
            "automated_guard_note": (
                "The fixture directory validation guard enforces an allowlist of extensions "
                "and rejects known sensitive schema fields, but is NOT a complete guarantee "
                "of de-identification; manual privacy review remains mandatory."
            ),
        },
        "reproduction_instructions": {
            "fast_ci_suite": ".venv/bin/python -m pytest tests/lca/test_lca_scientific_baseline_v2.py -v",
            "full_inferential_tier_b_verification": (
                ".venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --verify --include-tier-b"
            ),
            "regenerate_to_temp_dir": (
                ".venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --output-dir /tmp/rapid_lca_v2_repro"
            ),
            "clean_clone_requirements": "Requires only repository source and Python dependencies; does not require artifacts/ or any private clinical Feather file.",
        },
        "fixture_files": allowlist_entries,
    }

    _write_strict_json(output_dir / "manifest.json", manifest)
    return manifest


def verify_baseline(fixture_dir: Path, include_tier_b: bool = False) -> None:
    """Re-run deterministic synthetic benchmarks and verify against tracked v2 fixtures."""
    manifest = json.loads((fixture_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["baseline_schema_version"] == "v2"

    # 1. Verify allowlist SHA-256 digests
    for entry in manifest["fixture_files"]:
        fpath = fixture_dir / entry["path"]
        assert fpath.is_file(), f"Missing fixture file: {entry['path']}"
        actual_sha = _sha256_file(fpath)
        assert actual_sha == entry["sha256"], f"SHA-256 mismatch for {entry['path']}"

    df_syn = generate_synthetic_lca_data(n_samples=150, seed=42, include_outcome=True)

    # 2. Verify Tier A (no_bootstrap, B=6, B=20)
    m_a0 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=False, random_seed=42)
    ref_a0 = pd.read_csv(fixture_dir / "synthetic/tier_a_fast_k1_4_no_bootstrap_grid.csv")
    _assert_frames_close(m_a0.grid_results, ref_a0, label="Tier A no_bootstrap grid")

    for b_val in (6, 20):
        m_b = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=True, n_iterations=b_val, random_seed=42)
        _assert_frames_close(
            m_b.lrt_results["blrt"],
            pd.read_csv(fixture_dir / f"synthetic/tier_a_fast_k1_4_b{b_val}_blrt.csv"),
            label=f"Tier A B={b_val} BLRT",
        )
        _assert_frames_close(
            m_b.lrt_results["ci_bootstrap"],
            pd.read_csv(fixture_dir / f"synthetic/tier_a_fast_k1_4_b{b_val}_ci_bootstrap.csv"),
            label=f"Tier A B={b_val} CI",
        )

    # 3. Verify Tier C k=1..15 observed invariance
    m_c15 = _fit_lca(df_syn, list(range(1, 16)), n_clusters_ref=4, bootstrap=False, random_seed=42)
    _assert_frames_close(
        m_c15.grid_results,
        pd.read_csv(fixture_dir / "synthetic/tier_c_historical_k1_15_no_bootstrap_grid.csv"),
        label="Tier C k=1..15 no_bootstrap grid",
    )

    if include_tier_b:
        m_b3 = _fit_lca(df_syn, [1, 2, 3, 4], n_clusters_ref=3, bootstrap=True, n_iterations=100, random_seed=42)
        _assert_frames_close(
            m_b3.lrt_results["blrt"],
            pd.read_csv(fixture_dir / "synthetic/tier_b_scientific_true_k3_b100_blrt.csv"),
            label="Tier B true K=3 B=100 BLRT",
        )
        _assert_frames_close(
            m_b3.lrt_results["ci_bootstrap"],
            pd.read_csv(fixture_dir / "synthetic/tier_b_scientific_true_k3_b100_ci_bootstrap.csv"),
            label="Tier B true K=3 B=100 CI",
        )

        df_null = generate_synthetic_null_k1_data(n_samples=150, n_vars=13, seed=777)
        m_b1 = _fit_lca(df_null, [1, 2], n_clusters_ref=2, bootstrap=True, n_iterations=100, random_seed=42)
        _assert_frames_close(
            m_b1.lrt_results["blrt"],
            pd.read_csv(fixture_dir / "synthetic/tier_b_scientific_true_k1_null_b100_blrt.csv"),
            label="Tier B true K=1 null B=100 BLRT",
        )
        _assert_frames_close(
            m_b1.lrt_results["ci_bootstrap"],
            pd.read_csv(fixture_dir / "synthetic/tier_b_scientific_true_k1_null_b100_ci_bootstrap.csv"),
            label="Tier B true K=1 null B=100 CI",
        )

    print(f"Verification PASSED for {fixture_dir} (include_tier_b={include_tier_b}).")


def _assert_frames_close(actual: pd.DataFrame, expected: pd.DataFrame, label: str, rtol: float = 1e-9, atol: float = 1e-9) -> None:
    assert list(actual.columns) == list(expected.columns), f"{label}: column mismatch"
    assert len(actual) == len(expected), f"{label}: row count mismatch"
    for col in actual.columns:
        s_a = actual[col]
        s_e = expected[col]
        if pd.api.types.is_bool_dtype(s_a) or pd.api.types.is_bool_dtype(s_e):
            assert list(s_a.astype(bool)) == list(s_e.astype(bool)), f"{label}.{col}: bool mismatch"
        elif pd.api.types.is_numeric_dtype(s_a) and pd.api.types.is_numeric_dtype(s_e):
            a_arr = s_a.to_numpy(dtype=float)
            e_arr = s_e.to_numpy(dtype=float)
            assert np.allclose(a_arr, e_arr, rtol=rtol, atol=atol, equal_nan=True), (
                f"{label}.{col}: numeric mismatch"
            )
        else:
            assert list(s_a.fillna("").astype(str)) == list(s_e.fillna("").astype(str)), (
                f"{label}.{col}: string mismatch"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify RAPID LCA Scientific Baseline v2.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--reconciliation-csv", type=Path, default=None)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--include-tier-b", action="store_true")
    args = parser.parse_args()

    if args.verify:
        verify_baseline(args.output_dir, include_tier_b=args.include_tier_b)
    else:
        generate_baseline(args.output_dir, reconciliation_csv_src=args.reconciliation_csv)
        print(f"Generated baseline v2 fixtures in {args.output_dir}")


if __name__ == "__main__":
    main()
