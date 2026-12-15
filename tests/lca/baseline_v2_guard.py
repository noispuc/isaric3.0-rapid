"""
Narrow validation and staleness guard for tests/fixtures/lca_scientific_baseline_v2/.

Scope and Limitations:
- Enforces an explicit file-extension allowlist (.json, .csv, .md).
- Rejects disallowed filename patterns (e.g. clinical/feather/checklist/model binaries).
- Rejects known sensitive/PII/clinical schema field names in CSV headers and JSON keys.
- Enforces strict RFC 8259 JSON parsing (rejecting NaN/Infinity tokens).
- Verifies manifest v2 schema, file allowlist parity, SHA-256 digests, and key
  algorithmic metadata (paired-H0 BLRT, Type 7 percentile CI, min_valid_rate=0.70).

IMPORTANT: This guard is a narrow technical defense-in-depth check and is NOT a
complete guarantee of de-identification or disclosure control. Manual privacy
review remains mandatory before tracking or updating any baseline fixture.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

ALLOWED_EXTENSIONS: Set[str] = {".json", ".csv", ".md"}

DISALLOWED_FILENAME_PATTERNS = (
    re.compile(r"feather", re.IGNORECASE),
    re.compile(r"sinan", re.IGNORECASE),
    re.compile(r"denguepos", re.IGNORECASE),
    re.compile(r"sample150", re.IGNORECASE),
    re.compile(r"clinical", re.IGNORECASE),
    re.compile(r"checklist", re.IGNORECASE),
    re.compile(r"patient", re.IGNORECASE),
    re.compile(r"raw_extract", re.IGNORECASE),
)

KNOWN_SENSITIVE_FIELDS: Set[str] = {
    "patient_id",
    "record_id",
    "subject_id",
    "participant_id",
    "mrn",
    "medical_record_number",
    "cpf",
    "ssn",
    "rg",
    "nu_notific",
    "nm_pacient",
    "nm_mae_pac",
    "dt_nasc",
    "dt_notific",
    "dt_sin_pri",
    "id_municip",
    "id_mn_resi",
    "id_bairro",
    "nm_logrado",
    "nu_cep",
    "sg_uf",
    "nu_idade_n",
    "cs_sexo",
    "cs_raca",
    "cs_gestant",
    "nome",
    "name",
    "full_name",
    "first_name",
    "last_name",
    "email",
    "phone",
    "telephone",
    "address",
    "dob",
    "birth_date",
    "date_of_birth",
    "clinical_sample150",
    "clinical_sample150_aggregate_only",
}

REQUIRED_MANIFEST_KEYS: Set[str] = {
    "baseline_schema_version",
    "algorithm_source_commit_short",
    "algorithm_source_commit_full",
    "generated_at_utc",
    "software_versions",
    "dataset_identification",
    "synthetic_generators",
    "optimizer_settings",
    "blrt_methodology",
    "percentile_ci_methodology",
    "numerical_tolerances",
    "benchmarks",
    "reproduction_instructions",
    "fixture_files",
    "privacy_and_hygiene",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_strict_json(path: Path) -> Any:
    """Parse JSON under strict RFC 8259 rules (rejecting NaN, Infinity, -Infinity)."""
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant '{token}' in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _walk_json_keys(obj: Any, prefix: str = "") -> List[str]:
    keys: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            keys.append(k_str)
            keys.extend(_walk_json_keys(v, f"{prefix}.{k_str}" if prefix else k_str))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            keys.extend(_walk_json_keys(item, f"{prefix}[{idx}]"))
    return keys


def validate_baseline_fixture_directory(
    fixture_dir: Path,
    check_manifest_integrity: bool = True,
) -> Dict[str, Any]:
    """
    Validate a scientific baseline v2 fixture directory for hygiene, schema,
    strict JSON compliance, and fixture staleness/integrity.

    Raises:
        ValueError: If any disallowed extension, filename, sensitive field,
            invalid JSON, schema mismatch, or digest/allowlist mismatch is found.

    Returns:
        Parsed manifest dictionary.
    """
    if not fixture_dir.is_dir():
        raise ValueError(f"Baseline fixture directory does not exist: {fixture_dir}")

    all_files = sorted(p for p in fixture_dir.rglob("*") if p.is_file())
    if not all_files:
        raise ValueError(f"Baseline fixture directory is empty: {fixture_dir}")

    errors: List[str] = []

    for fpath in all_files:
        rel = fpath.relative_to(fixture_dir).as_posix()
        ext = fpath.suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"Disallowed file extension '{ext}' for '{rel}'")
            continue

        for pat in DISALLOWED_FILENAME_PATTERNS:
            if pat.search(rel):
                errors.append(f"Disallowed filename pattern '{pat.pattern}' matched '{rel}'")

        if ext == ".csv":
            try:
                with fpath.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, [])
            except Exception as exc:
                errors.append(f"Failed to read CSV header for '{rel}': {exc}")
                continue
            for col in header:
                norm_col = col.strip().lower()
                if norm_col in KNOWN_SENSITIVE_FIELDS:
                    errors.append(f"Disallowed sensitive CSV column '{col}' in '{rel}'")

        elif ext == ".json":
            try:
                data = load_strict_json(fpath)
            except Exception as exc:
                errors.append(f"Strict RFC 8259 JSON check failed for '{rel}': {exc}")
                continue
            for key in _walk_json_keys(data):
                if key.strip().lower() in KNOWN_SENSITIVE_FIELDS:
                    errors.append(f"Disallowed sensitive JSON key '{key}' in '{rel}'")

    manifest_path = fixture_dir / "manifest.json"
    if not manifest_path.is_file():
        errors.append("Missing required manifest.json")
        raise ValueError("Baseline fixture validation failed:\n- " + "\n- ".join(errors))

    manifest = load_strict_json(manifest_path)

    if check_manifest_integrity:
        missing_keys = REQUIRED_MANIFEST_KEYS - set(manifest.keys())
        if missing_keys:
            errors.append(f"manifest.json missing required keys: {sorted(missing_keys)}")

        if manifest.get("baseline_schema_version") != "v2":
            errors.append(
                f"Incompatible baseline_schema_version: {manifest.get('baseline_schema_version')!r} (expected 'v2')"
            )

        if manifest.get("algorithm_source_commit_short") != "31a75c8":
            errors.append(
                f"Incompatible algorithm_source_commit_short: {manifest.get('algorithm_source_commit_short')!r} (expected '31a75c8')"
            )

        # Ensure self-referential baseline commit SHA is not embedded
        for forbidden_sha_key in ("baseline_commit_sha", "baseline_commit_short", "baseline_commit_full"):
            if forbidden_sha_key in manifest:
                errors.append(f"manifest.json must not embed self-referential key '{forbidden_sha_key}'")

        # Validate key statistical metadata contracts
        ci_meta = manifest.get("percentile_ci_methodology", {})
        if ci_meta.get("method") != "percentile":
            errors.append(f"Incompatible CI method in manifest: {ci_meta.get('method')!r}")
        if ci_meta.get("quantile_method") != "linear":
            errors.append(f"Incompatible quantile_method in manifest: {ci_meta.get('quantile_method')!r}")
        if ci_meta.get("min_valid_rate") != 0.70:
            errors.append(f"Incompatible CI min_valid_rate in manifest: {ci_meta.get('min_valid_rate')!r}")
        if ci_meta.get("confidence_level") != 0.95:
            errors.append(f"Incompatible confidence_level in manifest: {ci_meta.get('confidence_level')!r}")

        blrt_meta = manifest.get("blrt_methodology", {})
        if blrt_meta.get("min_valid_rate") != 0.70:
            errors.append(f"Incompatible BLRT min_valid_rate in manifest: {blrt_meta.get('min_valid_rate')!r}")

        # Validate allowlist parity and SHA-256 digests
        listed_entries = manifest.get("fixture_files", [])
        listed_paths = {entry["path"] for entry in listed_entries}
        actual_paths = {
            p.relative_to(fixture_dir).as_posix()
            for p in all_files
            if p.name != "manifest.json"
        }

        unlisted = sorted(actual_paths - listed_paths)
        if unlisted:
            errors.append(f"Unlisted files present in baseline directory: {unlisted}")

        missing = sorted(listed_paths - actual_paths)
        if missing:
            errors.append(f"Manifest-listed files missing on disk: {missing}")

        for entry in listed_entries:
            fpath = fixture_dir / entry["path"]
            if fpath.is_file():
                actual_sha = sha256_file(fpath)
                if actual_sha != entry.get("sha256"):
                    errors.append(
                        f"Stale/modified fixture detected for '{entry['path']}': "
                        f"expected sha256={entry.get('sha256')}, got {actual_sha}"
                    )

    if errors:
        raise ValueError("Baseline fixture validation failed:\n- " + "\n- ".join(errors))

    return manifest
