# Other Datasets Results

Generated: 2026-04-28 UTC

## Status

Fresh promoted-architecture IMC/CODEX runs are now complete for `uncertainty_heuristic_final`.

These runs used regenerated artifacts from raw data under `/banach1/joe/projects/SORBET/data`, staged under:

- `/banach1/shay/submission_ready_20260428/regenerated`

Full promoted-model output root:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001`

Summary CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

## Fresh Promoted-Model Results

| Dataset | Model | Protocol | Splits | Mean AUROC | AUROC SD | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Missing splits | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | 50 | 0.3350000000 | 0.2233467861 | 0.4478968254 | 0.4743654486 | 0.5440192186 | 0 | Complete; poor transfer |
| CODEX CRC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | 50 | 0.7966666667 | 0.1862018343 | 0.8498452381 | 0.2705909962 | 0.3253687554 | 0 | Complete; supportive transfer |

Interpretation:

- CODEX transfers well under the promoted CosMx architecture and regenerated dataset-specific Cytokeratin mask.
- IMC does not transfer well under the direct promoted-architecture transfer and should not be used as support for broad cross-dataset superiority without further dataset-specific investigation.
- These results should be reported separately from CosMx and framed as cross-dataset transfer/robustness, not as replacements for the official CosMx 10 x 5 benchmark.

## Regenerated Inputs

Validated manifest:

- `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv`

| Dataset | Graphs | Positive graphs | Feature dim | Normalization | Mask | Validation |
|---|---:|---:|---:|---|---|---|
| IMC NSCLC | 29 | 11 | 29 | `spanorm_to_range` | `microenvironment_Cell_148Nd_PANCK_10_50_0.p` | Passed |
| CODEX CRC | 35 | 17 | 56 | `spanorm_to_range` | `microenvironment_Cytokeratin_10_50_0.p` | Passed |

CosMx fixed-mask regeneration check:

- regenerated mask: `/banach1/shay/submission_ready_20260428/regenerated/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- result: matches official source-of-truth mask

## Smoke Runs

Smoke output root:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_smoke_001`

Smoke results:

| Dataset | Repeat | Split | AUROC | Status |
|---|---:|---:|---:|---|
| IMC NSCLC | 0 | 0 | 0.1667 | Passed plumbing/model path |
| CODEX CRC | 0 | 0 | 0.6250 | Passed plumbing/model path |

Smoke AUROCs are not final metrics; they only verified graph dimensions, masks, splits, predictions, and metric export before full runs.

## Reference Context

Historical reference artifacts were found and validated only as comparison/provenance:

| Dataset | Reference graph dir | Graphs | Positive graphs | Feature dim | Reference mask |
|---|---|---:|---:|---:|---|
| IMC | `/banach1/joe/projects/SORBET/data/IMC/graphs` | 29 | 11 | 29 | valid reference mask |
| CODEX | `/banach1/joe/projects/SORBET/data/CODEX/graphs` | 35 | 17 | 56 | valid reference mask |

The fresh promoted results above do not copy those reference graph/mask artifacts; they use regenerated graph/mask artifacts in `/banach1/shay/submission_ready_20260428/regenerated`.

## Paper Safety

Safe:

- CODEX supports a cross-dataset transfer claim for the promoted model, with 50/50 splits complete.
- IMC should be disclosed as a weak transfer result for this direct promoted architecture.
- The manuscript should avoid implying uniformly strong IMC/CODEX generalization.

Not safe:

- Do not replace the official CosMx 10 x 5 final metric with these results.
- Do not claim IMC validates the promoted architecture without caveat.
- Do not use historical inherited IMC/CODEX outputs as if they were regenerated promoted-model results.
