"""
Phase 4B.2 packaging metadata and public API compatibility checks.
"""

from pathlib import Path
import tomllib

import numpy as np
import pytest

import isaric as isa
from tests.lca.synthetic_data import generate_synthetic_lca_data


def test_pyproject_metadata_declares_python_stepmix3_pillow_and_test_deps():
    """Verify pyproject.toml declares Python >=3.10, StepMix >=3.0.0, Pillow, and test deps."""
    repo_root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    assert project["name"] == "isaric"
    assert project["version"] == "0.2.0"
    assert project.get("requires-python") == ">=3.10"

    deps = project["dependencies"]
    assert any(d.startswith("stepmix>=3.0") for d in deps), deps
    assert any(d.lower().startswith("pillow>=") for d in deps), deps
    assert any(d.startswith("reportlab>=") for d in deps), deps

    opt = project.get("optional-dependencies", {})
    assert any(d.startswith("pytest>=") for d in opt.get("test", []))
    assert any(d.startswith("pytest>=") for d in opt.get("dev", []))
    assert any(d.startswith("nbclient>=") for d in opt.get("dev", []))


def test_bootstrap_lrt_lca_deprecated_wrapper_works_on_stepmix_3():
    """Legacy bootstrap_lrt_lca emits DeprecationWarning and delegates to paired-H0 BLRT."""
    df = generate_synthetic_lca_data(n_samples=90, seed=42)
    X = df.drop(columns=["severe"]).to_numpy()

    with pytest.warns(DeprecationWarning, match="bootstrap_lrt_stepmix"):
        res = isa.bootstrap_lrt_lca(
            X,
            n_components=2,
            n_bootstraps=4,
            n_init=2,
            max_iter=150,
            random_state=42,
        )

    assert "error" not in res
    assert res["n_components"] == 2
    assert res["n_bootstraps"] == 4
    assert res["n_valid"] >= 3
    assert np.isfinite(res["lrt_statistic"]) and res["lrt_statistic"] > 0.0
    assert 0.0 < res["p_value"] <= 1.0

    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match=">= 2"):
        isa.bootstrap_lrt_lca(X, n_components=1, n_bootstraps=4)
