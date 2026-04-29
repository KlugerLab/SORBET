# Baseline Same-Splits Results

Generated: 2026-04-29 UTC

## Short Answer

We do not yet have complete same-split baseline results for every dataset.

Submission-comparable baseline results currently available:

- CosMx: Augur, CITRUS, CytoCommunity, and Space-GM, all 50/50 splits, from `outputs/baselines_vs_sorbet`.
- IMC: CITRUS, 50/50 splits, freshly run against the promoted split packet.

Not yet complete:

- IMC Augur and Space-GM full 10 x 5 historical-default runs.
- CODEX CITRUS, Augur, and Space-GM full 10 x 5 historical-default runs.
- IMC/CODEX CytoCommunity, because no same-split runner is currently implemented.

## Split Audit

| Dataset | Existing baseline root | Compared against | JSON files compared | Result |
|---|---|---|---:|---|
| CosMx | `outputs/baselines_vs_sorbet` | `docs/external_top_models_repro/splits` | 20 | match |
| IMC | `outputs/imc_learning_external` | promoted IMC split packet | 20 | mismatch |
| CODEX | `outputs/codex_learning_external` | promoted CODEX split packet | 20 | mismatch |

The existing IMC/CODEX CITRUS outputs are historical context only. They are not fair comparisons to the promoted model because their splits differ.

## Final Same-Split Baselines Available

Summary CSV:

- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`

Per-split CSV:

- `docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv`

| Dataset | Method | Splits | Mean AUROC | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Status |
|---|---|---:|---:|---:|---:|---:|---|
| CosMx | Augur | 50/50 | 0.7403333333 | 0.7125476190 | 0.2713948513 | 0.2027867724 | final same-split historical packet |
| CosMx | CITRUS | 50/50 | 0.7206666667 | 0.7640257937 | 0.2352352320 | 0.2709342475 | final same-split historical packet |
| CosMx | CytoCommunity | 50/50 | 0.8566666667 | 0.8640297619 | 0.1952010684 | 0.2320810101 | final same-split historical packet |
| CosMx | Space-GM | 50/50 | 0.6110000000 | 0.6243611111 | 0.3192626222 | 0.3863328847 | final same-split historical packet |
| IMC | CITRUS | 50/50 | 0.6466666667 | 0.6578333333 | 0.2684894549 | 0.3151692247 | final same-split run |

## Historical Non-Comparable Context

| Dataset | Method | Splits | Mean AUROC | Mean PR-AUC | Reason not paper-comparable |
|---|---|---:|---:|---:|---|
| IMC | CITRUS | 50/50 | 0.5125000000 | 0.4926111111 | split JSONs differ from promoted IMC run |
| CODEX | CITRUS | 50/50 | 0.8447222222 | 0.8800992063 | split JSONs differ from promoted CODEX run |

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

1. Run full historical-default IMC Augur and Space-GM on the promoted split packet.
2. Run full historical-default CODEX CITRUS, Augur, and Space-GM on the promoted split packet.
3. Decide whether CytoCommunity is required for IMC/CODEX; if yes, implement a same-split runner.
4. Add baseline batch holdout only if the manuscript/response claims batch robustness against baselines.
