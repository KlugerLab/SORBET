# Other Datasets Results

Generated: 2026-04-28 UTC

## Status

Fresh promoted-architecture IMC/CODEX results are not available yet.

The blocker is no longer missing raw data:

- IMC raw DCB/NDB CSV inputs were found and validated.
- CODEX raw `CRC_clusters_neighborhoods_markers.csv` was found and checksummed.
- Historical IMC/CODEX graph and mask artifacts were found and validated as reference comparisons.

The remaining blocker is execution/storage:

- `/banach1/joe/submission_ready_20260428/` is not writable by this session.
- local `/home/shay/SORBET` and `/tmp` have about 15 MB free, so regenerated graph/mask/training outputs cannot safely be staged locally.

Required next step:

- provide a writable large artifact root, then run `make regenerate-dataset-artifacts`, `make validate-regenerated-artifacts`, and `make run-promoted-other-datasets-smoke`.

## Validated Input/Reference Manifests

| Manifest | Purpose |
|---|---|
| `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv` | Raw IMC/CODEX input locations and CODEX raw SHA256 |
| `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv` | Historical graph/mask checksums, labels, feature dimensions, and mask counts for comparison |

Reference artifact validation:

| Dataset | Graphs | Positive graphs | Feature dim | Mask status | Paper use |
|---|---:|---:|---:|---|---|
| IMC NSCLC | 29 | 11 | 29 | reference mask matches reference graphs | comparison/provenance only |
| CODEX CRC | 35 | 17 | 56 | reference mask matches reference graphs | comparison/provenance only |

## Existing Inherited Results

Summary CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

| Dataset | Output root | Model/output dir | Protocol | Splits | Mean AUROC | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `outputs/imc_learning_external` | `pdcd1_variant_soft_labels_fixed` | inherited 10 x 5 graph CV | 50 | 0.3516666667 | 0.4383888889 | 0.4784021451 | 0.5232182928 | Not final; poor inherited result |
| IMC NSCLC | `outputs/imc_learning_external` | `pdcd1_variant_uncertainty_heuristic_fixed` | inherited 10 x 5 graph CV | 50 | 0.3516666667 | 0.4383888889 | 0.4784021451 | 0.5232182928 | Not final; poor inherited result |
| CODEX CRC | `outputs/codex_learning_external` | `pdcd1_variant_soft_labels_fixed` | inherited 10 x 5 graph CV | 50 | 0.7659722222 | 0.7997817460 | 0.2752346687 | 0.3139522086 | Context only |
| CODEX CRC | `outputs/codex_learning_external` | `pdcd1_variant_uncertainty_heuristic_fixed` | inherited 10 x 5 graph CV | 50 | 0.7659722222 | 0.7997817460 | 0.2752346687 | 0.3139522086 | Context only |

## Interpretation

- IMC inherited results are not manuscript-ready support for the promoted CosMx architecture.
- CODEX inherited results look plausible as context, but they still are not fresh promoted-architecture reruns.
- The manuscript figure `images/fig.6.additional_datasets.png` and related claims should not be updated from this pass until regenerated artifacts and promoted-model runs complete.
- Historical reference graphs use `spanorm`, while the promoted run plan adds `spanorm_to_range` to regenerated graphs from `to-range` features.

## Required To Mark Final

- Provide a writable large staging root.
- Regenerate IMC/CODEX graph files from raw data.
- Add `spanorm_to_range` to regenerated graphs.
- Regenerate dataset-specific subgraph masks.
- Run `make validate-regenerated-artifacts`.
- Run smoke test repeat 0 split 0 for each dataset.
- Run the agreed full protocol for promoted `uncertainty_heuristic_final`.
- Compare against existing paper baselines.
- Update this file and `docs/FIGURE_DELIVERABLES_STATUS.md` with final artifact paths, metrics, and hashes.
