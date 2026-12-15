# RAPID LCA Scientific Baseline v2

Permanent, deterministic, synthetic-only scientific baseline fixtures for Latent Class Analysis (LCA) in RAPID (`0.2.0`), derived from the finalized statistical implementation at commit `31a75c8`.

## Provenance

- **Baseline schema version**: `v2`
- **Algorithm source commit**: `31a75c8` (`fix: correct LCA percentile bootstrap confidence intervals`)
  - Includes Phase 3B.1 paired-H0 parametric BLRT & NumPy `SeedSequence` RNG isolation (`1c31e9c`).
  - Includes Phase 3B.2 percentile bootstrap confidence intervals (Hyndman & Fan Type 7 linear interpolation), replicate validity & quality classifications, and exact entropy/relative-entropy affine equivariance (`31a75c8`).
- **Historical invariance reference commit**: `c2b15e1`
- **Commit SHA policy**: The Git SHA of the commit that adds this fixture directory is intentionally omitted from `manifest.json` to avoid self-referential hashes.

## Privacy & Portability Policy

- **Synthetic-only**: Every numerical fixture in this directory is generated exclusively from deterministic synthetic Bernoulli generators (`tests.lca.synthetic_data.generate_synthetic_lca_data` and `scripts.lca.generate_scientific_baseline_v2.generate_synthetic_null_k1_data`).
- **Zero clinical data**: No Feather files, patient-level records, clinical extracts, PII fields, serialized model artifacts, or aggregate clinical statistics (such as `clinical_sample150`) are included. Aggregate summaries derived from private pediatric SINAN samples were excluded due to small-cell disclosure considerations (e.g., `min_mm_f = 5/150`) and clean-clone non-reproducibility; clinical checks remain strictly local and untracked.
- **Automated guard disclaimer**: The fixture validation guard in `tests/lca/test_lca_scientific_baseline_v2.py` enforces an explicit extension allowlist, manifest allowlist, SHA-256 integrity checks, and rejects known sensitive schema fields. Automated guards are **not** a complete guarantee of de-identification; manual privacy review remains mandatory for any future baseline update.

## Benchmark Tiers

| Tier | Purpose | Dataset | Class Grid | Bootstrap `B` |
| --- | --- | --- | --- | --- |
| **Tier A — Fast regression** | CI-fast numerical regression for observed fit, BLRT, and percentile CIs | Synthetic true K=3 (`N=150, p=13, seed=42`) | `k = [1, 2, 3, 4]` | `bootstrap=False`, `B=6`, `B=20` |
| **Tier B — Scientific validation** | Inferential-scale BLRT & percentile CI verification (separated from fast CI runs) | Synthetic true K=3 (`N=150, p=13, seed=42`) & true K=1 null (`N=150, p=13, seed=777`) | `k = [1, 2, 3, 4]` (K=3), `k = [1, 2]` (K=1) | `B=100` |
| **Tier C — Historical invariance** | Observed-data invariance across wide class grids vs legacy `c2b15e1` | Synthetic true K=3 (`N=150, p=13, seed=42`) | `k = 1..15` (`bootstrap=False`), `k = 1..10` (`B=6`), `k = 1..4` profiles | `bootstrap=False`, `B=6` |

> **Comparison rule**: Never compare runs with different bootstrap counts `B` or different RNG streams/seeds as though they were direct numerical equivalents.

## Directory Structure

- `manifest.json`: Complete provenance, software versions, generator specs, methodology parameters, tolerances, benchmark summaries, and SHA-256 file allowlist.
- `methodology_spec.json`: Machine-readable specification of paired-H0 BLRT, Monte Carlo p-value formula, Type 7 percentile CI, replicate validity & quality rules, and affine symmetry.
- `tolerances.json`: Explicit numerical tolerances per metric family.
- `legacy_reconciliation_c2b15e1_to_v2.csv`: Synthetic-only reconciliation against legacy commit `c2b15e1` (`INVARIANT`, `EXPECTED_SCIENTIFIC_CORRECTION`, `UNINTENDED_REGRESSION`).
- `synthetic/`: Deterministic synthetic benchmark tables and class profile JSON files.

## Reproduction Instructions

All verification commands run on a clean Git clone without `artifacts/` or any clinical Feather dataset:

```bash
# 1. Fast portable scientific baseline regression suite (CI default)
.venv/bin/python -m pytest tests/lca/test_lca_scientific_baseline_v2.py -v

# 2. Verify Tier A + Tier C k=1..15 + SHA-256 integrity via reproduction script
.venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --verify

# 3. Full scientific verification including Tier B (B=100) inferential benchmarks
.venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --verify --include-tier-b

# 4. Run separated inferential B=100 baseline pytest checks explicitly
RAPID_RUN_TIER_B_BASELINE=1 .venv/bin/python -m pytest tests/lca/test_lca_scientific_baseline_v2.py -v

# 5. Regenerate all fixtures into an isolated scratch directory for diffing
.venv/bin/python scripts/lca/generate_scientific_baseline_v2.py --output-dir /tmp/rapid_lca_v2_repro
```
