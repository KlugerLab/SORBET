# Other Datasets Results

Generated: 2026-04-28 UTC

## Status

Fresh promoted-architecture IMC/CODEX runs are complete for `uncertainty_heuristic_final` using regenerated graph/mask artifacts and dataset-specific normalization.

Primary output root:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`

Summary CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

Baseline same-split status:

- `docs/BASELINE_SAME_SPLITS_RESULTS.md`
- Current final same-split other-dataset baseline result is IMC CITRUS only: AUROC 0.6466666667, PR-AUC 0.6578333333.
- Existing IMC/CODEX historical CITRUS outputs used different splits and are not paper-comparable to the promoted IMC/CODEX runs.

The earlier run at `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001` used `spanorm_to_range` for IMC/CODEX and is superseded. It should be treated as a sensitivity run, not as the paper-aligned final other-dataset result.

## Corrected Promoted-Model Results

| Dataset | Model | Protocol | Normalization | Splits | Mean AUROC | AUROC SD | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Missing splits | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | `z-normalize` | 50 | 0.7175000000 | 0.2461854678 | 0.7077777778 | 0.2673626820 | 0.3068733552 | 0 | Complete; supportive but variable |
| CODEX CRC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | `to-range` | 50 | 0.7298611111 | 0.1877714400 | 0.7824682540 | 0.3020009467 | 0.3474728906 | 0 | Complete; supportive |

Interpretation:

- Both IMC and CODEX now support a cross-dataset transfer/robustness claim when their paper-aligned normalization pipelines are used.
- IMC remains more variable than CODEX and should be reported with its dispersion and calibration rather than overclaimed.
- These results are separate from the official CosMx 10 x 5 benchmark and do not replace it.

## Regenerated Inputs

Validated manifest:

- `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv`

| Dataset | Graphs | Positive graphs | Feature dim | Normalization | Mask | Validation |
|---|---:|---:|---:|---|---|---|
| IMC NSCLC | 29 | 11 | 29 | `z-normalize` | `microenvironment_Cell_148Nd_PANCK_10_50_0.p` | Passed |
| CODEX CRC | 35 | 17 | 56 | `to-range` | `microenvironment_Cytokeratin_10_50_0.p` | Passed |

CosMx fixed-mask regeneration check:

- regenerated mask: `/banach1/shay/submission_ready_20260428/regenerated/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- result: matches official source-of-truth mask

## Explainability Outputs

Promoted explainability root:

- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`

Generated/regenerated:

- CosMx polygons from raw polygon CSVs
- IMC cell locations from raw ROI CSVs
- CODEX cell locations from raw marker/neighborhood CSV
- combined reasoning model per dataset
- cell embeddings, subgraph embeddings, PCA/UMAP embedding plots, IDWS/CPS plots, and per-graph cell/tissue plots

Combined explainability models train on all graphs for reasoning only. Their train-set metrics are not held-out performance and must not be reported as final benchmark results.

## Superseded Sensitivity Result

The superseded `spanorm_to_range` IMC/CODEX direct-transfer run produced:

| Dataset | Mean AUROC | Mean PR-AUC | Status |
|---|---:|---:|---|
| IMC NSCLC | 0.3350000000 | 0.4478968254 | Superseded; wrong normalization for paper-aligned IMC |
| CODEX CRC | 0.7966666667 | 0.8498452381 | Superseded; wrong normalization for paper-aligned CODEX |

Do not use these as primary manuscript results.

## Paper Safety

Safe:

- Report corrected IMC and CODEX transfer results separately from CosMx.
- State that IMC uses `z-normalize` and CODEX uses `to-range`, following the original dataset-specific pipeline.
- State that masks were regenerated from each dataset's own graph set and marker policy.

Not safe:

- Do not claim the CosMx `spanorm_to_range` preprocessing was forced onto IMC/CODEX.
- Do not replace the official CosMx 10 x 5 final metric with other-dataset results.
- Do not treat combined explainability training metrics as held-out performance.
