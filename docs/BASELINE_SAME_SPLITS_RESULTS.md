# Baseline Same-Splits Results

Generated: 2026-05-04 UTC

## Short Answer

We do not yet have complete known-version fair baseline results for every dataset.

Submission-comparable baseline results currently available under the current policy:

- IMC: CITRUS, 50/50 splits, freshly run against the promoted split packet.

Not yet complete:

- CosMx Augur, CITRUS, CytoCommunity, and Space-GM reruns under the current known-version baseline command surface.
- IMC Augur and Space-GM full 10 x 5 historical-default runs.
- CODEX CITRUS, Augur, and Space-GM full 10 x 5 historical-default runs.
- IMC/CODEX CytoCommunity, because no same-split runner is currently implemented.

Correction: earlier language saying CosMx had complete fair baselines was too loose. Those outputs match the split files, but they were not generated in this current known-version baseline pass, so they are now excluded from the submission-facing baseline metric CSV and performance tables.

Obsolete output roots were archived out of active `outputs/` on 2026-05-04. See `docs/OBSOLETE_BASELINE_RESULTS_ARCHIVE_20260504.md`.

## Split Audit

| Dataset | Existing baseline root | Compared against | JSON files compared | Result | Current policy |
|---|---|---|---:|---|---|
| CosMx | `outputs/baselines_vs_sorbet` | `docs/external_top_models_repro/splits` | 20 | match | reference only; rerun required |
| IMC | `outputs/imc_learning_external` | promoted IMC split packet | 20 | mismatch | obsolete/reference only |
| CODEX | `outputs/codex_learning_external` | promoted CODEX split packet | 20 | mismatch | obsolete/reference only |

The existing CosMx baseline packet is no longer treated as submission-comparable even though its splits match, because it predates the current known-version baseline run policy. The existing IMC/CODEX CITRUS outputs are also reference-only and are not fair comparisons because their splits differ.

## Final Same-Split Baselines Available

Summary CSV:

- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`

Per-split CSV:

- `docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv`

| Dataset | Method | Splits | Mean AUROC | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Status |
|---|---|---:|---:|---:|---:|---:|---|
| IMC | CITRUS | 50/50 | 0.6466666667 | 0.6578333333 | 0.2684894549 | 0.3151692247 | current known-version same-split run |

## Obsolete / Reference-Only Outputs

| Dataset | Root | Reason excluded |
|---|---|---|
| CosMx | `outputs/baselines_vs_sorbet` | old run; split-compatible but not current known-version generated |
| IMC | `outputs/imc_learning_external` | old run; split JSONs differ from promoted IMC run |
| CODEX | `outputs/codex_learning_external` | old run; split JSONs differ from promoted CODEX run |

These outputs are not included in `baseline_same_splits_summary.csv` or `baseline_same_splits_per_split.csv`.
They have been moved to `/banach1/shay/obsolete_baseline_results_20260504/`.

## Smoke Results

Smoke runs use exact split files but reduced runtime settings for Augur and Space-GM, so these metrics validate wiring only.

Smoke root:

- `/banach1/shay/submission_ready_20260428/baseline_runs/submission_baselines_same_splits_20260429_001_smoke`

Smoke parameters:

- Augur: `subsample_size=5`, `n_subsamples=2`, `n_trees=25`
- Space-GM: `num_iterations=2`, `num_eval_iterations=1`

| Dataset | Method | Splits | Smoke AUROC | Smoke PR-AUC | Status |
|---|---|---:|---:|---:|---|
| IMC | CITRUS | 1/1 | 0.6666666667 | 0.7000000000 | smoke passed |
| IMC | Augur | 1/1 | 0.9166666667 | 0.9166666667 | smoke passed |
| IMC | Space-GM | 1/1 | 0.0000000000 | 0.3333333333 | smoke passed; metric not meaningful |
| CODEX | Augur | 1/1 | 0.8750000000 | 0.8875000000 | smoke passed |
| CODEX | Space-GM | 1/1 | 0.6875000000 | 0.6458333333 | smoke passed |

CODEX CITRUS was not smoke-run because the global CITRUS feature precompute is the expensive full-dataset step.

## Commands Run

```bash
make run-submission-baselines-smoke
make run-submission-baselines-smoke EXECUTE=1 RESUME=1 BASELINE_METHODS="citrus"
make run-submission-baselines-smoke EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS=imc BASELINE_METHODS="augur spacegm" BASELINE_AUGUR_WORKERS=4
make run-submission-baselines-smoke EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS=codex BASELINE_METHODS="augur spacegm" BASELINE_AUGUR_WORKERS=4
make run-submission-baselines-full EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS=imc BASELINE_METHODS=citrus
make summarize-submission-baselines
```

## Blockers Before Baseline Claims Are Complete

1. Rerun CosMx Augur, CITRUS, Space-GM, and any required CytoCommunity baseline under the current known-version command surface.
2. Run full historical-default IMC Augur and Space-GM on the promoted split packet.
3. Run full historical-default CODEX CITRUS, Augur, and Space-GM on the promoted split packet.
4. Decide whether CytoCommunity is required for IMC/CODEX; if yes, implement a same-split runner.
5. Add baseline batch holdout only if the manuscript/response claims batch robustness against baselines.
