"""
Phase 3C Portable Scientific Regression Tests: LCA Scientific Baseline v2.

Designed to run cleanly on any fresh Git clone with zero dependency on:
- gitignored ``artifacts/``
- untracked private clinical Feather files (``DenguePos_child_Sample150.feather``)

Covers:
1. Manifest schema, provenance, and algorithm metadata validation.
2. Narrow privacy & repository hygiene guard (positive + negative tests).
3. Stale or incompatible baseline fixture detection (positive + negative tests).
4. Tier A deterministic reproduction vs tracked fixtures (no_bootstrap, B=6, B=20).
5. Tier C historical invariance vs tracked fixtures (k=1..15 no_bootstrap, k=1..4 profiles).
6. Tier B scientific validation fixture consistency (true K=3 & true K=1 null, B=100),
   with live B=100 re-execution separated behind ``RAPID_RUN_TIER_B_BASELINE=1``.
7. Accidental BLRT & percentile CI drift detection.
8. RNG reproducibility (identical seed -> bit-for-bit identical BLRT & CI).
9. Entropy / relative-entropy exact decreasing-affine symmetry across all tiers.
10. Invalid replication and quality-classification edge scenarios.
11. Legacy c2b15e1 -> v2 reconciliation table validation (0 unintended regressions).
12. Strict RFC 8259 JSON compliance for all tracked baseline JSON files.
13. Cross-family Logistic & Survival (including IPCW Brier) preservation.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stepmix.stepmix import StepMix

import isaric as isa
from isaric.modelevaluation.gridsearch import (
    bootstrap_ci_stepmix,
    bootstrap_lrt_stepmix,
)
from scripts.lca.generate_scientific_baseline_v2 import (
    generate_synthetic_null_k1_data,
)
from tests.lca.baseline_v2_guard import (
    load_strict_json,
    validate_baseline_fixture_directory,
)
from tests.lca.synthetic_data import LCA_SYMPTOM_VARS, generate_synthetic_lca_data

BASELINE_V2_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "lca_scientific_baseline_v2"
)
SYNTHETIC_DIR = BASELINE_V2_DIR / "synthetic"


def _assert_df_matches_fixture(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    label: str = "",
) -> None:
    assert list(actual.columns) == list(expected.columns), f"{label}: column mismatch"
    assert len(actual) == len(expected), f"{label}: row count mismatch"
    for col in actual.columns:
        sa = actual[col]
        se = expected[col]
        if pd.api.types.is_bool_dtype(sa) or pd.api.types.is_bool_dtype(se):
            assert list(sa.astype(bool)) == list(se.astype(bool)), f"{label}.{col}: bool mismatch"
        elif pd.api.types.is_numeric_dtype(sa) and pd.api.types.is_numeric_dtype(se):
            assert np.allclose(
                sa.to_numpy(dtype=float),
                se.to_numpy(dtype=float),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            ), f"{label}.{col}: numeric mismatch"
        else:
            assert list(sa.fillna("").astype(str)) == list(se.fillna("").astype(str)), (
                f"{label}.{col}: string mismatch"
            )


def _fit_synthetic_lca(
    df: pd.DataFrame,
    k_values,
    n_clusters_ref: int,
    bootstrap: bool,
    n_iterations: int | None = None,
    random_seed: int = 42,
):
    model = isa.RAPID.create(
        data=df,
        model="lca",
        n_clusters=n_clusters_ref,
        measurement_vars=list(LCA_SYMPTOM_VARS),
        random_seed=random_seed,
    )
    kwargs = {"bootstrap": bootstrap, "param_grid": {"n_clusters": list(k_values)}}
    if bootstrap and n_iterations is not None:
        kwargs["n_iterations"] = n_iterations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(**kwargs)
    return model


# ============================================================================
# 1. MANIFEST, PROVENANCE, STRICT JSON, AND HYGIENE GUARD
# ============================================================================


def test_baseline_v2_manifest_schema_and_algorithm_metadata():
    """Validate manifest v2 schema, software/algorithm metadata, and methodology specs."""
    manifest = validate_baseline_fixture_directory(BASELINE_V2_DIR, check_manifest_integrity=True)

    assert manifest["baseline_schema_version"] == "v2"
    assert manifest["algorithm_source_commit_short"] == "31a75c8"
    assert manifest["historical_reference_commit_short"] == "c2b15e1"
    assert manifest["phase3b1_blrt_reference_commit_short"] == "1c31e9c"

    # Required software versions present
    sw = manifest["software_versions"]
    for pkg in ("python", "numpy", "pandas", "stepmix", "rapid"):
        assert pkg in sw and isinstance(sw[pkg], str) and len(sw[pkg]) > 0

    # Optimizer & methodology fields
    opt = manifest["optimizer_settings"]
    assert opt["measurement"] == "bernoulli"
    assert opt["n_init"] == 5
    assert opt["max_iter"] == 500

    blrt = manifest["blrt_methodology"]
    assert blrt["min_valid_rate"] == 0.70
    assert blrt["default_n_iterations_lca"] == 100
    assert "(1 + sum(LR_b* >= LR_obs)) / (B_valid + 1)" in blrt["monte_carlo_p_value_formula"]

    ci = manifest["percentile_ci_methodology"]
    assert ci["method"] == "percentile"
    assert ci["quantile_method"] == "linear"
    assert ci["confidence_level"] == 0.95
    assert ci["alpha"] == 0.05
    assert ci["min_valid_rate"] == 0.70
    assert ci["require_converged"] is True
    assert set(ci["replicate_quality_rules"].keys()) == {
        "undefined",
        "low_b_and_selective_failure",
        "low_b_exploratory",
        "caution_selective_failure",
        "adequate_replication",
    }

    # Privacy posture
    assert manifest["privacy_and_hygiene"]["clinical_fixtures_excluded"] is True
    assert manifest["privacy_and_hygiene"]["tracked_scope"] == "synthetic_only_and_metadata"
    for ds in manifest["dataset_identification"]["tracked_datasets"]:
        assert ds["type"] == "synthetic_only"
        assert ds["contains_sensitive_data"] is False

    # Companion specs parse strictly under RFC 8259
    meth = load_strict_json(BASELINE_V2_DIR / "methodology_spec.json")
    tols = load_strict_json(BASELINE_V2_DIR / "tolerances.json")
    assert meth["spec_version"] == "v2"
    assert tols["schema_version"] == "v2"
    assert meth["blrt_methodology"] == manifest["blrt_methodology"]
    assert meth["percentile_ci_methodology"] == manifest["percentile_ci_methodology"]


def test_baseline_v2_hygiene_guard_rejects_disallowed_files_and_sensitive_fields(tmp_path):
    """Negative tests confirming the narrow fixture guard catches disallowed inputs."""
    # Case 1: Disallowed extension (.feather)
    d1 = tmp_path / "case_feather"
    shutil.copytree(BASELINE_V2_DIR, d1)
    (d1 / "leak.feather").write_bytes(b"FAKE")
    with pytest.raises(ValueError, match=r"Disallowed file extension '\.feather'"):
        validate_baseline_fixture_directory(d1, check_manifest_integrity=False)

    # Case 2: Disallowed binary model artifact (.pkl)
    d2 = tmp_path / "case_pkl"
    shutil.copytree(BASELINE_V2_DIR, d2)
    (d2 / "model.pkl").write_bytes(b"FAKE")
    with pytest.raises(ValueError, match=r"Disallowed file extension '\.pkl'"):
        validate_baseline_fixture_directory(d2, check_manifest_integrity=False)

    # Case 3: Disallowed clinical filename
    d3 = tmp_path / "case_clinical_name"
    shutil.copytree(BASELINE_V2_DIR, d3)
    (d3 / "clinical_sample150_grid.csv").write_text("n_clusters,LL\n1,-100\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Disallowed filename pattern"):
        validate_baseline_fixture_directory(d3, check_manifest_integrity=False)

    # Case 4: Known sensitive CSV column (e.g., patient_id / nu_notific)
    d4 = tmp_path / "case_sensitive_csv"
    shutil.copytree(BASELINE_V2_DIR, d4)
    (d4 / "synthetic" / "bad_table.csv").write_text("patient_id,nu_notific,LL\n1,2,-10\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Disallowed sensitive CSV column"):
        validate_baseline_fixture_directory(d4, check_manifest_integrity=False)

    # Case 5: Known sensitive JSON key
    d5 = tmp_path / "case_sensitive_json"
    shutil.copytree(BASELINE_V2_DIR, d5)
    (d5 / "bad_meta.json").write_text(json.dumps({"nm_pacient": "redacted"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Disallowed sensitive JSON key"):
        validate_baseline_fixture_directory(d5, check_manifest_integrity=False)

    # Case 6: Non-RFC-8259 JSON constant (NaN)
    d6 = tmp_path / "case_nan_json"
    shutil.copytree(BASELINE_V2_DIR, d6)
    (d6 / "bad_nan.json").write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"Strict RFC 8259 JSON check failed"):
        validate_baseline_fixture_directory(d6, check_manifest_integrity=False)


def test_baseline_v2_detects_stale_or_incompatible_fixtures(tmp_path):
    """Negative tests confirming staleness, tampering, and schema drift are caught."""
    # Case 1: Tampered CSV fixture -> SHA-256 mismatch
    d1 = tmp_path / "case_stale_sha"
    shutil.copytree(BASELINE_V2_DIR, d1)
    csv_path = d1 / "synthetic" / "tier_a_fast_k1_4_b6_blrt.csv"
    csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Stale/modified fixture detected"):
        validate_baseline_fixture_directory(d1, check_manifest_integrity=True)

    # Case 2: Incompatible schema version
    d2 = tmp_path / "case_bad_schema"
    shutil.copytree(BASELINE_V2_DIR, d2)
    m_path = d2 / "manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["baseline_schema_version"] = "v1"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Incompatible baseline_schema_version"):
        validate_baseline_fixture_directory(d2, check_manifest_integrity=True)

    # Case 3: Incompatible CI method metadata
    d3 = tmp_path / "case_bad_ci_method"
    shutil.copytree(BASELINE_V2_DIR, d3)
    m_path = d3 / "manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["percentile_ci_methodology"]["method"] = "bc"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Incompatible CI method"):
        validate_baseline_fixture_directory(d3, check_manifest_integrity=True)

    # Case 4: Unlisted stray file
    d4 = tmp_path / "case_unlisted"
    shutil.copytree(BASELINE_V2_DIR, d4)
    (d4 / "synthetic" / "unlisted_extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Unlisted files present"):
        validate_baseline_fixture_directory(d4, check_manifest_integrity=True)


# ============================================================================
# 2. TIER A: FAST REGRESSION REPRODUCTION VS TRACKED FIXTURES (CLEAN-CLONE SAFE)
# ============================================================================


def test_tier_a_no_bootstrap_matches_tracked_fixture(synthetic_df):
    """Tier A observed-data fit (k=1..4, bootstrap=False) matches tracked v2 fixture."""
    tols = load_strict_json(BASELINE_V2_DIR / "tolerances.json")["observed_fit_metrics"]
    model = _fit_synthetic_lca(synthetic_df, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=False)

    ref_grid = pd.read_csv(SYNTHETIC_DIR / "tier_a_fast_k1_4_no_bootstrap_grid.csv")
    _assert_df_matches_fixture(
        model.grid_results,
        ref_grid,
        rtol=tols["rtol"],
        atol=tols["atol"],
        label="Tier A no_bootstrap grid",
    )

    # Class weights and item probability profiles match tracked fixture
    ref_profiles = load_strict_json(SYNTHETIC_DIR / "tier_c_class_profiles_k1_4.json")
    prof_tol = load_strict_json(BASELINE_V2_DIR / "tolerances.json")["class_weights_and_profiles"]
    for k_str, expected in ref_profiles.items():
        est = model.model_objects[int(k_str)]
        weights = np.asarray(est.weights_).ravel()
        pis = np.asarray(est.get_parameters()["measurement"]["pis"])
        probs = pis[:, :, 1] if pis.ndim == 3 else pis
        if probs.shape[0] == len(LCA_SYMPTOM_VARS) and probs.shape[1] == int(k_str):
            probs = probs.T
        assert np.allclose(weights, expected["weights"], rtol=prof_tol["rtol"], atol=prof_tol["atol"])
        assert np.allclose(
            probs,
            expected["item_probs_class_by_feature"],
            rtol=prof_tol["rtol"],
            atol=prof_tol["atol"],
        )


@pytest.mark.parametrize("n_iter", [6, 20])
def test_tier_a_bootstrap_blrt_and_percentile_ci_match_tracked_fixtures(synthetic_df, n_iter):
    """Tier A bootstrap runs (B=6 and B=20) match tracked BLRT, CI, grid, and selection_rate fixtures."""
    tols = load_strict_json(BASELINE_V2_DIR / "tolerances.json")
    model = _fit_synthetic_lca(
        synthetic_df, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=True, n_iterations=n_iter
    )

    _assert_df_matches_fixture(
        model.grid_results,
        pd.read_csv(SYNTHETIC_DIR / f"tier_a_fast_k1_4_b{n_iter}_grid.csv"),
        rtol=tols["observed_fit_metrics"]["rtol"],
        atol=tols["observed_fit_metrics"]["atol"],
        label=f"Tier A B={n_iter} grid",
    )
    _assert_df_matches_fixture(
        model.lrt_results["blrt"],
        pd.read_csv(SYNTHETIC_DIR / f"tier_a_fast_k1_4_b{n_iter}_blrt.csv"),
        rtol=tols["blrt_statistics"]["lr_observed"]["rtol"],
        atol=tols["blrt_statistics"]["lr_observed"]["atol"],
        label=f"Tier A B={n_iter} BLRT",
    )
    _assert_df_matches_fixture(
        model.lrt_results["ci_bootstrap"],
        pd.read_csv(SYNTHETIC_DIR / f"tier_a_fast_k1_4_b{n_iter}_ci_bootstrap.csv"),
        rtol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["rtol"],
        atol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["atol"],
        label=f"Tier A B={n_iter} CI",
    )
    _assert_df_matches_fixture(
        model.lrt_results["selection_rate"],
        pd.read_csv(SYNTHETIC_DIR / f"tier_a_fast_k1_4_b{n_iter}_selection_rate.csv"),
        rtol=1e-9,
        atol=1e-9,
        label=f"Tier A B={n_iter} selection_rate",
    )


def test_tier_a_detects_accidental_blrt_or_ci_numerical_drift(model_bootstrap):
    """Confirm fixture assertions catch accidental perturbations to BLRT p-values or CI bounds."""
    perturbed_blrt = model_bootstrap.lrt_results["blrt"].copy()
    perturbed_blrt.loc[0, "blrt_p_value"] += 1e-4
    ref_blrt = pd.read_csv(SYNTHETIC_DIR / "tier_a_fast_k1_4_b6_blrt.csv")
    with pytest.raises(AssertionError, match="blrt_p_value"):
        _assert_df_matches_fixture(perturbed_blrt, ref_blrt, label="BLRT drift")

    perturbed_ci = model_bootstrap.lrt_results["ci_bootstrap"].copy()
    perturbed_ci.loc[0, "ci_low"] += 1e-3
    ref_ci = pd.read_csv(SYNTHETIC_DIR / "tier_a_fast_k1_4_b6_ci_bootstrap.csv")
    with pytest.raises(AssertionError, match="ci_low"):
        _assert_df_matches_fixture(perturbed_ci, ref_ci, label="CI drift")


def test_rng_reproducibility_exact_across_repeated_runs(synthetic_df, model_bootstrap):
    """Identical random_seed=42 produces bit-for-bit identical BLRT and percentile CI results."""
    m2 = _fit_synthetic_lca(synthetic_df, [1, 2, 3, 4], n_clusters_ref=4, bootstrap=True, n_iterations=6)

    _assert_df_matches_fixture(
        model_bootstrap.lrt_results["blrt"], m2.lrt_results["blrt"], rtol=0.0, atol=0.0, label="RNG BLRT"
    )
    _assert_df_matches_fixture(
        model_bootstrap.lrt_results["ci_bootstrap"],
        m2.lrt_results["ci_bootstrap"],
        rtol=0.0,
        atol=0.0,
        label="RNG CI",
    )


# ============================================================================
# 3. TIER C: HISTORICAL OBSERVED-DATA INVARIANCE (k=1..15)
# ============================================================================


def test_tier_c_k1_15_no_bootstrap_observed_invariance(synthetic_df):
    """Tier C wide-grid (k=1..15, bootstrap=False) matches tracked v2 & legacy c2b15e1 metrics."""
    tols = load_strict_json(BASELINE_V2_DIR / "tolerances.json")["observed_fit_metrics"]
    model = _fit_synthetic_lca(
        synthetic_df, list(range(1, 16)), n_clusters_ref=4, bootstrap=False
    )
    ref_grid = pd.read_csv(SYNTHETIC_DIR / "tier_c_historical_k1_15_no_bootstrap_grid.csv")
    _assert_df_matches_fixture(
        model.grid_results,
        ref_grid,
        rtol=tols["rtol"],
        atol=tols["atol"],
        label="Tier C k=1..15 grid",
    )


# ============================================================================
# 4. TIER B: SCIENTIFIC VALIDATION (B=100 FIXTURE CHECKS + SEPARATED LIVE RUN)
# ============================================================================


def test_tier_b_scientific_fixtures_satisfy_inferential_and_quality_contracts():
    """Fast structural, statistical, and manifest consistency checks on Tier B (B=100) fixtures."""
    manifest = load_strict_json(BASELINE_V2_DIR / "manifest.json")

    # True K=3 (B=100)
    blrt_k3 = pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k3_b100_blrt.csv").set_index("n_clusters")
    ci_k3 = pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k3_b100_ci_bootstrap.csv")

    assert list(blrt_k3.index) == [2, 3, 4]
    assert (blrt_k3["n_requested"] == 100).all()
    assert (blrt_k3["n_valid"] >= 90).all()
    assert blrt_k3.loc[2, "blrt_p_value"] < 0.05
    assert blrt_k3.loc[3, "blrt_p_value"] < 0.05
    assert blrt_k3.loc[4, "blrt_p_value"] > 0.10
    for k in (2, 3, 4):
        n_val = int(blrt_k3.loc[k, "n_valid"])
        pval = float(blrt_k3.loc[k, "blrt_p_value"])
        assert 1.0 / (n_val + 1) - 1e-12 <= pval <= 1.0 + 1e-12

    # True K=3 CI quality: k=1 and k=3 reach adequate_replication (100/100 valid)
    k3_ci_rows = ci_k3[ci_k3["n_clusters"] == 3]
    assert (k3_ci_rows["ci_quality"] == "adequate_replication").all()
    assert (k3_ci_rows["ci_defined"]).all()
    assert (k3_ci_rows["ci_method"] == "percentile").all()
    assert (k3_ci_rows["quantile_method"] == "linear").all()

    # True K=1 null (B=100)
    blrt_k1 = pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k1_null_b100_blrt.csv").set_index("n_clusters")
    ci_k1 = pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k1_null_b100_ci_bootstrap.csv")
    assert list(blrt_k1.index) == [2]
    assert int(blrt_k1.loc[2, "n_requested"]) == 100
    assert int(blrt_k1.loc[2, "n_valid"]) >= 90
    assert float(blrt_k1.loc[2, "blrt_p_value"]) > 0.10
    assert (ci_k1[ci_k1["n_clusters"] == 1]["ci_quality"] == "adequate_replication").all()

    # Cross-check manifest summaries agree with CSV fixtures
    man_k3 = manifest["benchmarks"]["tier_b_scientific_validation"]["runs"]["true_k3_B100"]["summary"]["blrt"]
    assert np.isclose(man_k3["2->3"]["blrt_p_value"], float(blrt_k3.loc[3, "blrt_p_value"]), atol=1e-12)
    man_k1 = manifest["benchmarks"]["tier_b_scientific_validation"]["runs"]["true_k1_null_B100"]["summary"]["blrt"]
    assert np.isclose(man_k1["1->2"]["blrt_p_value"], float(blrt_k1.loc[2, "blrt_p_value"]), atol=1e-12)


@pytest.mark.skipif(
    os.environ.get("RAPID_RUN_TIER_B_BASELINE") != "1",
    reason="Expensive Tier B (B=100) live re-execution separated from default CI; set RAPID_RUN_TIER_B_BASELINE=1 to run.",
)
def test_tier_b_live_b100_true_k3_and_k1_null_match_tracked_fixtures(synthetic_df):
    """Separated inferential verification: live B=100 true K=3 and true K=1 null match tracked fixtures."""
    tols = load_strict_json(BASELINE_V2_DIR / "tolerances.json")

    m_k3 = _fit_synthetic_lca(
        synthetic_df, [1, 2, 3, 4], n_clusters_ref=3, bootstrap=True, n_iterations=100
    )
    _assert_df_matches_fixture(
        m_k3.lrt_results["blrt"],
        pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k3_b100_blrt.csv"),
        rtol=tols["blrt_statistics"]["lr_observed"]["rtol"],
        atol=tols["blrt_statistics"]["lr_observed"]["atol"],
        label="Tier B live true K=3 BLRT",
    )
    _assert_df_matches_fixture(
        m_k3.lrt_results["ci_bootstrap"],
        pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k3_b100_ci_bootstrap.csv"),
        rtol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["rtol"],
        atol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["atol"],
        label="Tier B live true K=3 CI",
    )

    df_null = generate_synthetic_null_k1_data(n_samples=150, n_vars=13, seed=777)
    m_k1 = _fit_synthetic_lca(
        df_null, [1, 2], n_clusters_ref=2, bootstrap=True, n_iterations=100
    )
    _assert_df_matches_fixture(
        m_k1.lrt_results["blrt"],
        pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k1_null_b100_blrt.csv"),
        rtol=tols["blrt_statistics"]["lr_observed"]["rtol"],
        atol=tols["blrt_statistics"]["lr_observed"]["atol"],
        label="Tier B live true K=1 null BLRT",
    )
    _assert_df_matches_fixture(
        m_k1.lrt_results["ci_bootstrap"],
        pd.read_csv(SYNTHETIC_DIR / "tier_b_scientific_true_k1_null_b100_ci_bootstrap.csv"),
        rtol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["rtol"],
        atol=tols["percentile_ci_bounds"]["ci_low_and_ci_high"]["atol"],
        label="Tier B live true K=1 null CI",
    )


# ============================================================================
# 5. ENTROPY / RELATIVE-ENTROPY AFFINE IDENTITY ACROSS ALL FIXTURES
# ============================================================================


@pytest.mark.parametrize(
    "ci_filename",
    [
        "tier_a_fast_k1_4_b6_ci_bootstrap.csv",
        "tier_a_fast_k1_4_b20_ci_bootstrap.csv",
        "tier_b_scientific_true_k3_b100_ci_bootstrap.csv",
        "tier_b_scientific_true_k1_null_b100_ci_bootstrap.csv",
        "tier_c_historical_k1_10_b6_ci_bootstrap.csv",
    ],
)
def test_entropy_relative_entropy_affine_identity_across_baseline_fixtures(ci_filename):
    """Exact Type 7 decreasing-affine symmetry holds on every tracked CI fixture."""
    tol = load_strict_json(BASELINE_V2_DIR / "tolerances.json")["entropy_affine_symmetry"]["atol"]
    df = pd.read_csv(SYNTHETIC_DIR / ci_filename)

    for k, sub in df.groupby("n_clusters"):
        k_int = int(k)
        if k_int == 1:
            assert "relative_entropy" not in set(sub["metric"])
            continue
        ent = sub[sub["metric"] == "entropy"].iloc[0]
        rel = sub[sub["metric"] == "relative_entropy"].iloc[0]
        assert int(ent["n_valid"]) == int(rel["n_valid"])
        if bool(ent["ci_defined"]) and bool(rel["ci_defined"]):
            denom = 150.0 * np.log(k_int)
            expected_rel_low = 1.0 - float(ent["ci_high"]) / denom
            expected_rel_high = 1.0 - float(ent["ci_low"]) / denom
            assert abs(float(rel["ci_low"]) - expected_rel_low) <= tol
            assert abs(float(rel["ci_high"]) - expected_rel_high) <= tol


# ============================================================================
# 6. INVALID REPLICATION & QUALITY CLASSIFICATION SCENARIOS
# ============================================================================


def test_invalid_replication_and_quality_scenarios(synthetic_df):
    """Verify replicate validity gate (min_valid_rate=0.70) and quality labels."""
    X = synthetic_df[LCA_SYMPTOM_VARS].to_numpy()
    est = StepMix(
        n_components=2,
        measurement="bernoulli",
        n_init=3,
        max_iter=200,
        random_state=42,
        verbose=0,
        progress_bar=0,
    ).fit(X)

    def _make_stats(n_req: int, n_valid: int) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        ent_vals = rng.uniform(10.0, 30.0, size=n_req)
        rel_vals = 1.0 - ent_vals / (X.shape[0] * np.log(2))
        conv = [True] * n_valid + [False] * (n_req - n_valid)
        df = pd.DataFrame(
            {
                "BIC": rng.normal(2120.0, 20.0, size=n_req),
                "AIC": rng.normal(2040.0, 20.0, size=n_req),
                "SABIC": rng.normal(2170.0, 20.0, size=n_req),
                "CAIC": rng.normal(2150.0, 20.0, size=n_req),
                "entropy": ent_vals,
                "relative_entropy": rel_vals,
                "converged": conv,
            }
        )
        df.attrs["n_requested"] = n_req
        df.attrs["n_succeeded"] = n_req
        df.attrs["n_failed"] = 0
        return df

    # 1. n_requested=1 (< 2) -> undefined with NaN bounds
    with pytest.warns(UserWarning):
        ci_1 = bootstrap_ci_stepmix(est, _make_stats(1, 1), X)
    assert not ci_1["ci_defined"].any()
    assert (ci_1["ci_quality"] == "undefined").all()
    assert ci_1["ci_low"].isna().all() and ci_1["ci_high"].isna().all()

    # 2. Below 0.70 valid rate (6/10 valid) -> undefined with NaN bounds (never [0, 0])
    with pytest.warns(UserWarning):
        ci_fail = bootstrap_ci_stepmix(est, _make_stats(10, 6), X)
    assert not ci_fail["ci_defined"].any()
    assert (ci_fail["ci_quality"] == "undefined").all()
    assert ci_fail["ci_low"].isna().all() and ci_fail["ci_high"].isna().all()

    # 3. Low-B + selective failure (17/20 valid = 85% < 90%) -> low_b_and_selective_failure
    with pytest.warns(UserWarning):
        ci_low_sel = bootstrap_ci_stepmix(est, _make_stats(20, 17), X)
    assert ci_low_sel["ci_defined"].all()
    assert (ci_low_sel["ci_quality"] == "low_b_and_selective_failure").all()

    # 4. B=100 with 85% valid -> caution_selective_failure
    with pytest.warns(UserWarning):
        ci_caut = bootstrap_ci_stepmix(est, _make_stats(100, 85), X)
    assert ci_caut["ci_defined"].all()
    assert (ci_caut["ci_quality"] == "caution_selective_failure").all()

    # 5. B=100 with 100% valid -> adequate_replication
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci_ok = bootstrap_ci_stepmix(est, _make_stats(100, 100), X)
    assert len(caught) == 0
    assert ci_ok["ci_defined"].all()
    assert (ci_ok["ci_quality"] == "adequate_replication").all()


def test_blrt_insufficient_valid_replicates_returns_nan(synthetic_df, monkeypatch):
    """Verify BLRT returns NaN with warning when valid replicates fall below 0.70 floor."""
    X = synthetic_df[LCA_SYMPTOM_VARS].to_numpy()
    m1 = StepMix(n_components=1, measurement="bernoulli", n_init=3, random_state=42, verbose=0, progress_bar=0).fit(X)
    m2 = StepMix(n_components=2, measurement="bernoulli", n_init=3, random_state=42, verbose=0, progress_bar=0).fit(X)

    def _always_fail_fit(self, *args, **kwargs):
        raise RuntimeError("injected fit failure")

    monkeypatch.setattr(StepMix, "fit", _always_fail_fit)
    with pytest.warns(UserWarning, match="Insufficient valid replicates"):
        detail = bootstrap_lrt_stepmix(
            m1, m2, X, n_bootstrap=6, random_state=42, return_details=True, _warn_low_b=False
        )

    assert np.isnan(detail["p_value"])
    assert detail["n_valid"] == 0
    assert detail["n_failed"] == 6


# ============================================================================
# 7. LEGACY RECONCILIATION & CROSS-FAMILY PRESERVATION
# ============================================================================


def test_legacy_reconciliation_table_has_zero_unintended_regressions():
    """Verify synthetic legacy c2b15e1 -> v2 reconciliation records zero unintended regressions."""
    manifest = load_strict_json(BASELINE_V2_DIR / "manifest.json")
    rec_df = pd.read_csv(BASELINE_V2_DIR / "legacy_reconciliation_c2b15e1_to_v2.csv")

    allowed_cats = {"INVARIANT", "EXPECTED_SCIENTIFIC_CORRECTION", "UNINTENDED_REGRESSION"}
    assert set(rec_df["category"].unique()).issubset(allowed_cats)
    assert int((rec_df["category"] == "UNINTENDED_REGRESSION").sum()) == 0
    assert not rec_df["dataset"].astype(str).str.contains("clinical", case=False).any()

    summary = manifest["legacy_reconciliation_summary"]
    assert summary["UNINTENDED_REGRESSION"] == 0
    assert summary["INVARIANT"] == int((rec_df["category"] == "INVARIANT").sum())
    assert summary["EXPECTED_SCIENTIFIC_CORRECTION"] == int(
        (rec_df["category"] == "EXPECTED_SCIENTIFIC_CORRECTION").sum()
    )


def test_cross_family_logistic_and_survival_preserved_alongside_baseline_v2():
    """Verify Logistic and Survival (including IPCW Brier) behavior remains intact."""
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.3 + 1.1 * x1 - 0.8 * x2))))
    df_log = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

    m_log = isa.RAPID.create(data=df_log, model="logistic", dependent_var="y", independent_vars=["x1", "x2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_log.fit(bootstrap=False)
    assert m_log._state == "fitted"
    assert np.isclose(m_log.metrics["auc"], 0.8431428571428571, rtol=1e-9, atol=1e-9)
    assert np.isclose(m_log.metrics["brier_score"], 0.15625557163639345, rtol=1e-9, atol=1e-9)

    t_ev = rng.exponential(scale=np.exp(-0.5 * x1 + 0.3 * x2) * 10.0)
    t_ce = rng.uniform(5.0, 25.0, size=n)
    df_surv = pd.DataFrame({"time": np.minimum(t_ev, t_ce), "event": (t_ev <= t_ce).astype(int), "x1": x1, "x2": x2})

    m_surv = isa.RAPID.create(
        data=df_surv,
        model="survival",
        duration_var="time",
        event_var="event",
        independent_vars=["x1", "x2"],
        group_var=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_surv.fit(bootstrap=False)
    assert m_surv._state == "fitted"
    assert np.isclose(m_surv.metrics["c_index"], 0.5976140577140093, rtol=1e-9, atol=1e-9)
    assert np.isclose(m_surv.metrics["brier_score"], 0.23430953103966798, rtol=1e-9, atol=1e-9)
    assert np.isclose(m_surv.metrics["integrated_brier_score"], 0.1865594790009474, rtol=1e-9, atol=1e-9)
