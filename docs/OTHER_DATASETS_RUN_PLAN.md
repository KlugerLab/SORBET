# Other Datasets Run Plan

Generated: 2026-04-28 UTC

## Goal

Evaluate the promoted CosMx top-model architecture on the paper's additional datasets:

- IMC NSCLC response to PD-1 / PD-L1 immunotherapy
- CODEX colorectal cancer CLR versus DII histologic phenotype

Primary promoted model:

- `uncertainty_heuristic_final`

Policy:

- Regenerate graph and mask artifacts from raw data with this repo whenever possible.
- Use historical SORBET, SORBET-rev, and `/banach1/joe` derived artifacts only as reference/provenance comparisons.
- Do not copy historical graph/mask artifacts into the promoted-model run unless regeneration is blocked and the exception is documented.

## Raw And Reference Inputs Found

Inventory source:

- `docs/SHARED_STORAGE_ASSET_INVENTORY.md`

Raw inputs found:

| Dataset | Raw input location | Raw validation |
|---|---|---|
| IMC | `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB`, `/banach1/joe/projects/SORBET/data/IMC/raw_data/NDB` | 11 responder CSVs, 18 non-responder CSVs |
| CODEX | `/banach1/joe/projects/SORBET/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` | SHA256 recorded in `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv` |

Historical derived reference artifacts found and validated:

| Dataset | Reference graph dir | Graphs | Positive graphs | Feature dim | Reference mask |
|---|---|---:|---:|---:|---|
| IMC | `/banach1/joe/projects/SORBET/data/IMC/graphs` | 29 | 11 | 29 | `/banach1/joe/projects/SORBET/data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p` |
| CODEX | `/banach1/joe/projects/SORBET/data/CODEX/graphs` | 35 | 17 | 56 | `/banach1/joe/projects/SORBET/data/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p` |

Reference manifest:

- `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`

Important distinction:

- The reference graphs contain historical normalization keys including `spanorm`, `to-range`, and `z-normalize`.
- The promoted regenerated run plan adds `spanorm_to_range` from regenerated `to-range` features using `scripts/add_spanorm_to_graphs.py`.
- This is intentional: reference graphs validate expected counts/shapes, while regenerated graphs define the promoted-model inputs.

## Current Execution Blocker

Fresh regeneration did not run in this pass because no writable large-artifact root is available:

- `/banach1/joe/submission_ready_20260428/` could not be created: permission denied.
- `/home/shay/SORBET` and `/tmp` have about 15 MB free and cannot hold regenerated graph/mask/output artifacts.

Before running regeneration, provide a writable large filesystem and set:

```bash
SUBMISSION_STAGE_ROOT=/path/to/writable/submission_ready_20260428
REGENERATED_ARTIFACT_ROOT=$SUBMISSION_STAGE_ROOT/regenerated
```

## Regeneration Commands

Dry-run command surface:

```bash
make regenerate-dataset-artifacts
```

The target prints commands that:

1. regenerate IMC graphs from `/banach1/joe/projects/SORBET/data/IMC/raw_data`
2. regenerate CODEX graphs from `/banach1/joe/projects/SORBET/data/CODEX/raw_data`
3. add `spanorm_to_range` from `to-range` with `scripts/add_spanorm_to_graphs.py`
4. regenerate IMC/CODEX masks with dataset-specific markers
5. regenerate the CosMx fixed-mask pipeline for checksum comparison
6. validate the regenerated artifact packet

Dataset mask policy:

| Dataset | Marker | Mask command source | Expected mask name |
|---|---|---|---|
| IMC | `Cell_148Nd_PANCK` | `scripts/0_1_preprocess_subgraph_extraction.py` | `microenvironment_Cell_148Nd_PANCK_10_50_0.p` |
| CODEX | `Cytokeratin` | `scripts/0_1_preprocess_subgraph_extraction.py` | `microenvironment_Cytokeratin_10_50_0.p` |
| CosMx checksum comparison | `Mean.S100B` | `scripts/0_1_preprocess_subgraph_extraction.py` | `microenvironment_Mean.S100B_10_50_0.p` |

Do not force the CosMx S100B mask onto IMC or CODEX.

## Validation Commands

Raw inputs:

```bash
make validate-other-dataset-inputs
```

Regenerated artifacts after successful regeneration:

```bash
make validate-regenerated-artifacts
```

The regenerated validator checks:

- graph count
- graph labels
- feature dimensions
- `spanorm_to_range` availability
- mask existence
- mask graph set
- subgraph counts
- mask lengths versus graph vertex counts

## Promoted-Model Run Commands

Smoke dry-run:

```bash
make run-promoted-other-datasets-smoke
```

Full dry-run:

```bash
make run-promoted-other-datasets-full
```

Both targets use:

- family: `uncertainty_heuristic`
- selected config: `docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json`
- search space: `docs/external_top_models_repro/search_spaces/final/uncertainty_heuristic.json`
- final mode: `--no_validation`
- normalization key: `spanorm_to_range`
- regenerated graph/mask paths under `REGENERATED_ARTIFACT_ROOT`
- non-overwriting output root under `SUBMISSION_STAGE_ROOT/other_dataset_runs/`

Full results should be marked final only after:

- regeneration succeeds
- `make validate-regenerated-artifacts` passes
- smoke runs produce predictions and metrics for IMC and CODEX
- the agreed full protocol completes without missing folds
- `docs/OTHER_DATASETS_RESULTS.md` is updated with final metrics and artifact hashes
