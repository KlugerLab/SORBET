# Other Datasets Run Plan

Generated: 2026-04-28 UTC

## Goal

Evaluate the promoted CosMx top-model architecture on the paper's additional datasets:

- IMC NSCLC response to PD-1 / PD-L1 immunotherapy
- CODEX colorectal cancer CLR versus DII histologic phenotype

The current promoted CosMx model policy is in `docs/MODEL_PROMOTION_DECISION.md`.

## Current Local Data Inventory

| Dataset | Graph directory | Local status | Dataset-specific mask path expected by existing scripts | Local status |
|---|---|---|---|---|
| IMC | `data/IMC/graphs` | Directory exists but contains 0 `.h5py` files | `data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p` | Missing |
| CODEX | `data/CODEX/graphs` | Directory exists but contains 0 `.h5py` files | `data/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p` | Missing |

Fresh IMC/CODEX training is therefore blocked in this checkout until graph files and dataset-specific masks are restored or regenerated.

## Shared Storage Restoration Check

Inventory source:

- `docs/SHARED_STORAGE_ASSET_INVENTORY.md`
- scanned root: `/banach1/joe/share`

Shared-storage result:

| Required input | Shared-storage status | Interpretation |
|---|---|---|
| IMC graph `.h5py` files | 0 found | Fresh IMC smoke/full runs cannot start from shared storage as scanned |
| CODEX graph `.h5py` files | 0 found | Fresh CODEX smoke/full runs cannot start from shared storage as scanned |
| IMC/CODEX dataset masks | 0 found | Must regenerate after graphs exist |
| IMC previous learning outputs | present under `/banach1/joe/share/outputs/IMC/learning` | Useful comparison/provenance only |
| CODEX previous learning outputs | present under `/banach1/joe/share/outputs/CODEX/learning` | Useful comparison/provenance only |
| Downstream reasoning outputs | reasoning directories exist but contain 0 files | Figure/downstream packets still blocked |

Regeneration scripts and required raw inputs:

| Dataset | Graph generation script | Raw input expected by script | Current local/shared status |
|---|---|---|---|
| IMC | `scripts/0_preprocess_imc_nsclc.py` | `data/IMC/raw_data/DCB/*.csv` and `data/IMC/raw_data/NDB/*.csv` | not found locally or in scanned shared storage |
| CODEX | `scripts/0_preprocess_codex_crc.py` | `data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` | not found locally or in scanned shared storage |
| IMC/CODEX masks | `scripts/0_1_preprocess_subgraph_extraction.py` | populated graph directories | blocked until graphs exist |

## Manuscript Dataset Requirements

From `Wrteup/sn-article.tex` at writeup commit `a9c58c81ad313c19823fb4b3453f4edfb972e817`:

| Dataset | Task | Technology | Samples / features stated in manuscript | Graph/mask policy |
|---|---|---|---|---|
| IMC NSCLC | immunotherapy response | Imaging Mass Cytometry | 29 patients, 29 retained protein markers, 11 responders / 18 non-responders | Cell contacts pre-annotated; PanCK anchor marker; per-graph to-range normalization |
| CODEX CRC | CLR versus DII phenotype | CODEX | 35 patients / 140 tissues, 49 retained features in manuscript table, 17 CLR / 18 DII | Cytokeratin anchors; no CosMx fixed masks |

Do not force the CosMx S100B mask onto IMC or CODEX. Use the dataset-specific graph and mask generation paths already established for those datasets.

## Existing Local Protocol Surface

Relevant scripts:

- `scripts/0_preprocess_imc_nsclc.py`
- `scripts/0_preprocess_codex_crc.py`
- `scripts/0_1_preprocess_subgraph_extraction.py`
- `scripts/run_baseline_export_perf.py`
- `scripts/run_baselines_vs_sorbet_all_datasets.py`
- `scripts/summarize_other_dataset_results.py`

Existing output roots:

- `outputs/imc_learning_external`
- `outputs/codex_learning_external`

These existing outputs contain 10 repeats x 5 folds of `pdcd1_variant_soft_labels_fixed` and `pdcd1_variant_uncertainty_heuristic_fixed`, but they are inherited previous-protocol results, not fresh promoted-model reruns from this pass.

## Fresh Run Policy

Starting model:

- Primary: `uncertainty_heuristic_final`, using the selected config and search-space files in `docs/external_top_models_repro/`
- Optional top-CV comparator: `subgraph_attention_final`, because it remains the highest final CosMx 10 x 5 CV AUROC by 0.001

Dataset-required adaptations only:

- infer `input_dims` from the dataset graph node feature key at runtime
- use IMC/CODEX graph directories
- use IMC/CODEX masks
- use IMC/CODEX normalization keys already established locally
- preserve graph-level split separation

Evaluation protocol:

- Preferred: 10 repeats x 5 folds, matching manuscript and existing output roots
- Smoke test first: repeat 0, split 0 only
- Full run only after smoke verifies graph count, labels, feature dimensions, masks, predictions, and metric export

## Command Surface

Dry-run command:

```bash
make run-other-datasets
```

The target prints non-overwriting Docker commands under a timestamped output root:

- `outputs/submission_uncertainty_heuristic_other_datasets_<timestamp>/imc`
- `outputs/submission_uncertainty_heuristic_other_datasets_<timestamp>/codex`

Because the current graph directories are empty and shared storage did not contain usable graph/mask inputs, these commands must not be executed until raw data are restored and graph/mask generation succeeds.

## Required Before Fresh Execution

- Restore raw IMC/CODEX source CSVs or locate a different shared-storage input root.
- Regenerate `data/IMC/graphs/*.h5py`
- Regenerate `data/CODEX/graphs/*.h5py`
- Restore or regenerate dataset-specific subgraph masks
- Confirm node feature keys include `spanorm_to_range` or adjust normalization key honestly
- Confirm split policy and whether splits should be copied from existing output roots or regenerated
- Run smoke commands for repeat 0 split 0
- Only then run the 10 x 5 protocol
