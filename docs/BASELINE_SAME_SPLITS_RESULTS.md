# Baseline Same-Splits Results

Generated: 2026-05-09 UTC

## Short Answer

We have current known-version fair same-split classical baseline results for Augur, CITRUS, and Space-GM where supported by the current runner.

Submission-comparable baseline results currently available under the current policy:

- CosMx: Augur, CITRUS, Space-GM on the official split packet.
- IMC: Augur, CITRUS, Space-GM on the promoted other-dataset split packet.
- CODEX: Augur and Space-GM on the promoted other-dataset split packet.

Not yet complete:

- CODEX CITRUS if explicitly required; it is omitted from the current summary because the full-dataset Ward-linkage precompute is expensive and was not frozen as part of the completed runner.
- IMC/CODEX CytoCommunity, because no same-split runner is currently implemented.
- Baseline batch holdout, if the response claims baseline batch robustness.

Correction: historical baseline roots remain reference-only. The current submission-facing baseline rows are only the rows in `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`.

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
| CosMx | Augur | 50/50 | 0.6910000000 | 0.6931626984 | 0.2799879403 | 0.2062187028 | current known-version same-split run |
| CosMx | CITRUS | 50/50 | 0.7201666667 | 0.7551428571 | 0.2367015652 | 0.2676356372 | current known-version same-split run |
| CosMx | Space-GM | 50/50 | 0.6353333333 | 0.6561349206 | 0.3120343619 | 0.3723995643 | current known-version same-split run |
| IMC | Augur | 50/50 | 0.7616666667 | 0.7690555556 | 0.2582954729 | 0.1528401173 | current known-version same-split run |
| IMC | CITRUS | 50/50 | 0.6466666667 | 0.6578333333 | 0.2684894549 | 0.3151692247 | current known-version same-split run |
| IMC | Space-GM | 50/50 | 0.7947222222 | 0.7881111111 | 0.2410540629 | 0.3175905870 | current known-version same-split run |
| CODEX | Augur | 50/50 | 0.8373611111 | 0.8623769841 | 0.2713687396 | 0.1591679305 | current known-version same-split run |
| CODEX | Space-GM | 50/50 | 0.6781944444 | 0.7389246032 | 0.3427170947 | 0.3964684233 | current known-version same-split run |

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

1. Decide whether CODEX CITRUS is required; if yes, freeze the expensive full-dataset precompute and run it on the promoted split packet.
2. Decide whether CytoCommunity is required for IMC/CODEX; if yes, implement a same-split runner.
3. Add baseline batch holdout only if the manuscript/response claims batch robustness against baselines.
