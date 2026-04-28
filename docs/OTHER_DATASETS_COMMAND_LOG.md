# Other Datasets Command Log

Generated: 2026-04-28 UTC

## Command Surface

Inventory and validation:

```bash
make inventory-all-references
make validate-other-dataset-inputs
make validate-regenerated-artifacts
```

Regeneration dry-run:

```bash
make regenerate-dataset-artifacts
```

Promoted-model dry-runs:

```bash
make run-promoted-other-datasets-smoke
make run-promoted-other-datasets-full
```

Explainability dry-run:

```bash
make run-promoted-explainability
```

## Corrected Promoted-Model Execution

Smoke:

```bash
python scripts/run_promoted_other_datasets.py \
  --execute \
  --smoke \
  --output-root /banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_smoke_001 \
  --artifact-root /banach1/shay/submission_ready_20260428/regenerated \
  --stage-root /banach1/shay/submission_ready_20260428 \
  --family uncertainty_heuristic \
  --gpus 0 \
  --max-parallel 1
```

Full:

```bash
python scripts/run_promoted_other_datasets.py \
  --execute \
  --output-root /banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001 \
  --artifact-root /banach1/shay/submission_ready_20260428/regenerated \
  --stage-root /banach1/shay/submission_ready_20260428 \
  --family uncertainty_heuristic \
  --gpus 0,1,2,3 \
  --max-parallel 4
```

Summary:

```bash
make summarize-promoted-other-datasets
```

## Dataset-Specific Normalization

Reference scripts under `/banach1/joe/share/SORBET` were inspected before the corrected run:

- IMC: `scripts/imc_run_perf.sh` uses `NORM_ARG="z-normalize"`
- CODEX: `scripts/codex_run_perf.sh` uses `NORM_ARG="to-range"`

The corrected promoted runs therefore used:

- IMC `--normalization_key z-normalize`
- CODEX `--normalization_key to-range`

The previous `spanorm_to_range` run is superseded and is not the paper-aligned result.

## Actual Artifact Roots

Regenerated artifacts:

- `/banach1/shay/submission_ready_20260428/regenerated`

Corrected smoke output:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_smoke_001`

Corrected full output:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`

Repeat-level logs:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/experiment_logs`

Explainability output:

- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`

## Regeneration Commands Executed

Executed in Docker using `sorbet:latest`:

- IMC graph regeneration from `/banach1/joe/projects/SORBET/data/IMC/raw_data`
- CODEX graph regeneration from `/banach1/joe/projects/SORBET/data/CODEX/raw_data`
- IMC PanCK mask regeneration
- CODEX Cytokeratin mask regeneration
- CosMx S100B fixed-mask regeneration for checksum comparison

Validation:

- `make validate-regenerated-artifacts` passed.
- Regenerated CosMx fixed mask SHA256 matched the official source-of-truth mask:
  `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`

## Run Results

Fresh promoted-model full protocol:

| Dataset | Model | Normalization | Repeats x folds | Missing splits | Mean AUROC | Mean PR-AUC | Status |
|---|---|---|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | `z-normalize` | 10 x 5 | 0 | 0.7175000000 | 0.7077777778 | Complete |
| CODEX CRC | `uncertainty_heuristic_final` | `to-range` | 10 x 5 | 0 | 0.7298611111 | 0.7824682540 | Complete |

Output CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

## Explainability Execution

Command:

```bash
make run-promoted-explainability EXECUTE=1 RESUME=1
```

After fixing a scatter-plot bug, IMC/CODEX were resumed without recomputing CosMx:

```bash
make run-promoted-explainability EXECUTE=1 RESUME=1 EXPLAINABILITY_DATASETS='imc codex'
```

CODEX then exposed the original IDWS memory bottleneck. After adding chunked Euclidean IDWS and resume-from-existing-embeddings support, CODEX was resumed only:

```bash
make run-promoted-explainability EXECUTE=1 RESUME=1 EXPLAINABILITY_DATASETS='codex'
```

The explainability target regenerates location artifacts from raw data, fits combined reasoning models, and exports embeddings/IDWS/tissue plots. Combined reasoning models are for downstream analysis only and are not held-out performance estimates.

Explainability result:

| Dataset | Normalization | Graphs | Per-graph plots | Status |
|---|---|---:|---:|---|
| CosMx | `spanorm_to_range` | 47 | 47 | Complete |
| IMC | `z-normalize` | 29 | 29 | Complete |
| CODEX | `to-range` | 35 | 35 | Complete |

Manifest:

- `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`

## Notes

- Historical IMC/CODEX graphs and masks under `/banach1/joe/projects/SORBET/data` were used only as reference comparisons.
- The promoted runs used regenerated graph/mask artifacts under `/banach1/shay/submission_ready_20260428/regenerated`.
- Large generated outputs are staged under `/banach1/shay`, not committed.
