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

Promoted-model execution:

```bash
python scripts/run_promoted_other_datasets.py \
  --execute \
  --output-root /banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001 \
  --artifact-root /banach1/shay/submission_ready_20260428/regenerated \
  --stage-root /banach1/shay/submission_ready_20260428 \
  --family uncertainty_heuristic \
  --gpus 0,1,2,3 \
  --max-parallel 4
```

Summary:

```bash
make summarize-promoted-other-datasets \
  PROMOTED_OTHER_DATASETS_RESULT_ROOT=/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001
```

## Actual Artifact Roots

Regenerated artifacts:

- `/banach1/shay/submission_ready_20260428/regenerated`

Smoke output:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_smoke_001`

Full output:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001`

Repeat-level logs:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001/experiment_logs`

## Regeneration Commands Executed

Executed in Docker using `sorbet:latest`:

- IMC graph regeneration from `/banach1/joe/projects/SORBET/data/IMC/raw_data`
- CODEX graph regeneration from `/banach1/joe/projects/SORBET/data/CODEX/raw_data`
- `spanorm_to_range` addition from regenerated `to-range` node features
- IMC PanCK mask regeneration
- CODEX Cytokeratin mask regeneration
- CosMx S100B fixed-mask regeneration for checksum comparison

Validation:

- `make validate-regenerated-artifacts` passed.
- Regenerated CosMx fixed mask SHA256 matched the official source-of-truth mask:
  `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`

## Run Results

Fresh promoted-model full protocol:

| Dataset | Model | Repeats x folds | Missing splits | Mean AUROC | Mean PR-AUC | Status |
|---|---|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | 10 x 5 | 0 | 0.3350000000 | 0.4478968254 | Complete; weak transfer |
| CODEX CRC | `uncertainty_heuristic_final` | 10 x 5 | 0 | 0.7966666667 | 0.8498452381 | Complete; supportive transfer |

Output CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

## Notes

- Historical IMC/CODEX graphs and masks under `/banach1/joe/projects/SORBET/data` were used only as reference comparisons.
- The promoted runs used regenerated graph/mask artifacts under `/banach1/shay/submission_ready_20260428/regenerated`.
- The IMC result is poor and should be disclosed rather than smoothed over.
