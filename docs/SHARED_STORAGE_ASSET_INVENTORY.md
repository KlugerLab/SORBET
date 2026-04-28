# Shared Storage Asset Inventory

Generated: 2026-04-28 UTC

This inventory records metadata only. No reference artifacts were copied into this repo.

## Regeneration-First Interpretation

- Raw data under `/banach1/joe` are preferred inputs for regeneration.
- The current `/home/shay/SORBET` codebase is the preferred generation source.
- Historical SORBET, SORBET-rev, and shared outputs are reference/provenance sources, not artifact authorities.
- Existing derived graphs, masks, embeddings, and figures may be used to compare counts, shapes, checksums, and expected metrics, but should not be promoted as regenerated submission artifacts unless regeneration is blocked and the exception is documented.
- Masks must be regenerated from the same graph set and dataset-specific marker policy used by the model pipeline.

## Reference Roots

| Path | Exists | Git status | File count | Size | Latest mtime | Role |
|---|---|---|---:|---:|---|---|
| `/home/shay/SORBET` | yes | external-top-models-submission-ready @ cc3634b3f306 | 0 | 0 B | n/a | current codebase and source-of-truth docs |
| `/banach1/joe/share` | yes | not a git checkout | 906 | 206.1 MB | 2026-04-21 21:10 UTC | previous shared outputs/context |
| `/banach1/joe/projects/SORBET` | yes | not a git checkout | 5925 | 88.4 GB | 2026-04-26 00:26 UTC | historical raw data and derived artifact reference |
| `/banach1/joe/SORBET_raw` | yes | not a git checkout | 532 | 16.5 GB | 2026-02-11 14:43 UTC | raw data reference |
| `/banach1/joe/omics/IMC/reasoning` | yes | not a git checkout | 117 | 328.8 MB | 2026-04-10 22:00 UTC | downstream IMC reasoning asset reference |
| `/banach1/joe/projects/tmp_spatial_omics_reimp` | yes | git checkout, commit unavailable | 132 | 17.4 MB | 2026-03-19 13:41 UTC | historical downstream code reference |
| `/banach1/joe/projects/tmp_spatial_omics_reimp_1` | yes | git checkout, commit unavailable | 146 | 17.6 MB | 2026-04-16 19:57 UTC | historical downstream code/run-script reference |

## SORBET-rev Search

| Candidate path | Status |
|---|---|
| `/home/shay/SORBET-rev` | not found |
| `/banach1/joe/projects/SORBET-rev` | not found |
| `/banach1/joe/SORBET-rev` | not found |
| `/banach1/joe/share/SORBET-rev` | not found |

No local SORBET-rev checkout was found in the configured candidate paths. Locate or clone it before manuscript edits are finalized.

## Asset Categories

| Category | File count | Size | Latest mtime | Use policy |
|---|---:|---:|---|---|
| IMC raw DCB/NDB CSV inputs | 58 | 52.4 MB | 2026-02-11 14:35 UTC | Preferred input for regeneration |
| CODEX raw CSV inputs | 10 | 1.7 GB | 2026-02-11 14:43 UTC | Preferred input for regeneration |
| CosMx raw/processed CSV inputs | 90 | 7.5 GB | 2026-02-11 14:42 UTC | Preferred input for regeneration or provenance comparison |
| IMC graph .h5py files | 29 | 50.1 MB | 2026-03-24 03:17 UTC | Reference comparison only |
| CODEX graph .h5py files | 35 | 683.4 MB | 2026-03-24 03:16 UTC | Reference comparison only |
| CosMx graph .h5py files | 94 | 6.5 GB | 2026-04-12 19:24 UTC | Reference comparison only |
| Dataset subgraph masks | 19 | 22.8 MB | 2026-03-24 03:37 UTC | Reference comparison only unless regenerated here |
| Previous learning perf JSONs | 305 | 3.8 MB | 2026-04-26 00:26 UTC | Comparison/provenance only |
| Previous trained model checkpoints | 610 | 256.0 MB | 2026-04-26 00:26 UTC | Do not commit; reference only |
| Manuscript figure image assets | 3 | 14.1 MB | 2026-04-16 19:57 UTC | Use only with provenance validation |
| Embedding / CNE / SE assets | 21 | 154.0 MB | 2026-04-10 21:27 UTC | Candidate downstream inputs; regenerate when feasible |
| IDWS / CPS assets | 16 | 90.9 MB | 2026-04-10 21:28 UTC | Candidate downstream inputs |
| Sparse CCA assets | 0 | 0 B | n/a | Absent in scanned reference roots |
| TCN assets | 0 | 0 B | n/a | Absent in scanned reference roots |
| T-cell analysis assets | 1 | 544.2 KB | 2026-03-24 03:33 UTC | Candidate downstream inputs |
| Mislabeling / PCA assets | 14 | 71.6 MB | 2026-04-10 20:55 UTC | Candidate downstream inputs |
| Downstream analysis scripts | 81 | 1.5 MB | 2026-04-16 19:57 UTC | Useful lineage; current repo scripts remain preferred |

## Representative Paths

### IMC raw DCB/NDB CSV inputs
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI020_S14_15842.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI009_S08_8134.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI012_S13_07196.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI018_S14_10489.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI005_S11_32143.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI008_S10_27490.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI013_S16_02440.csv`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data/DCB/ROI015_S14_31136.csv`

### CODEX raw CSV inputs
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data/Suppl.Table2.CODEX_paper_MRLdatasetexpression.csv`
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data/CODEX_MRLdataset_neighborhood_graph.csv`
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv`
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data/__MACOSX/._CODEX_MRLdataset_neighborhood_graph.csv`
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data/__MACOSX/._Suppl.Table2.CODEX_paper_MRLdatasetexpression.csv`
- `/banach1/joe/SORBET_raw/data/CODEX/raw_data/Suppl.Table2.CODEX_paper_MRLdatasetexpression.csv`
- `/banach1/joe/SORBET_raw/data/CODEX/raw_data/CODEX_MRLdataset_neighborhood_graph.csv`
- `/banach1/joe/SORBET_raw/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv`

### CosMx raw/processed CSV inputs
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/processed_metadata.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/miniQC_table.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5612_TMA1/Run5612_TMA1_tx_file.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5612_TMA1/Run5612_TMA1_metadata_file.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5612_TMA1/Run5612_TMA1_fov_positions_file.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5612_TMA1/Run5612_TMA1_exprMat_file.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5612_TMA1/Run5612_TMA1-polygons.csv`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/5 Raw data/Run5619_TMA2/Run5619_TMA2_tx_file.csv`

### IMC graph .h5py files
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI020_S14_15842.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI009_S08_8134.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI012_S13_07196.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI018_S14_10489.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI005_S11_32143.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI008_S10_27490.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI013_S16_02440.h5py`
- `/banach1/joe/projects/SORBET/data/IMC/graphs/ROI015_S14_31136.h5py`

### CODEX graph .h5py files
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_1_label_1.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_2_label_0.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_3_label_0.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_4_label_0.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_5_label_0.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_6_label_1.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_7_label_0.h5py`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs/patient_8_label_0.h5py`

### CosMx graph .h5py files
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_1.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_2.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_3.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_4.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_5.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_6.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_7.h5py`
- `/banach1/joe/projects/SORBET/data/CosMx/graphs/run_5612_fov_8.h5py`

### Dataset subgraph masks
- `/banach1/joe/projects/SORBET/data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_CCND1_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_PDCD1_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_PTPRC_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_CTNNB1_10_50_0.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_-2.p`
- `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_-1.p`

### Previous learning perf JSONs
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/perf/default/split_0.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/perf/default/split_1.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/perf/default/split_2.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/perf/default/split_3.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/perf/default/split_4.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_1/perf/default/split_0.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_1/perf/default/split_1.json`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_1/perf/default/split_2.json`

### Previous trained model checkpoints
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_0_model_statedict.pt`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_0_model_init.p`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_1_model_statedict.pt`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_1_model_init.p`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_2_model_statedict.pt`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_2_model_init.p`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_3_model_statedict.pt`
- `/banach1/joe/share/outputs/CODEX/learning/repeat_0/models/default/split_3_model_init.p`

### Manuscript figure image assets
- `/banach1/joe/share/SORBET/assets/Overview.png`
- `/banach1/joe/projects/tmp_spatial_omics_reimp/assets/Overview.png`
- `/banach1/joe/projects/tmp_spatial_omics_reimp_1/assets/Overview.png`

### Embedding / CNE / SE assets
- `/banach1/joe/omics/IMC/reasoning/embeddings/cell_embeddings.npz`
- `/banach1/joe/omics/IMC/reasoning/embeddings/sg_embeddings.npz`
- `/banach1/joe/omics/IMC/reasoning/embeddings/cell_niche_embedding_dimred_coords.npz`
- `/banach1/joe/omics/IMC/reasoning/embeddings/subgraph_embedding_dimred_coords.npz`
- `/banach1/joe/omics/IMC/reasoning/embeddings/idw_scores.npz`
- `/banach1/joe/omics/IMC/reasoning/plots/cell_niche_pca_explained_variance_ratio.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/cell_niche_pca_explained_variance_ratio.png`
- `/banach1/joe/omics/IMC/reasoning/plots/cell_niche_pca_top_k_components.svg`

### IDWS / CPS assets
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_sweep.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_sweep.png`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_0.5.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_0.5.png`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_1.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_1.png`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_2.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/idws_umap_2.png`

### Sparse CCA assets
- None found

### TCN assets
- None found

### T-cell analysis assets
- `/banach1/joe/projects/SORBET/data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p`

### Mislabeling / PCA assets
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_XY_raw__expressionPlot.png`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_UMAP_expressionPlot.png`
- `/banach1/joe/projects/SORBET/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_XY_viz__expressionPlot.png`
- `/banach1/joe/SORBET_raw/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_XY_raw__expressionPlot.png`
- `/banach1/joe/SORBET_raw/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_UMAP_expressionPlot.png`
- `/banach1/joe/SORBET_raw/data/CosMx/raw_data/6 Analysis/Pipeline_output/EPCAM_XY_viz__expressionPlot.png`
- `/banach1/joe/omics/IMC/reasoning/plots/cell_niche_pca_explained_variance_ratio.svg`
- `/banach1/joe/omics/IMC/reasoning/plots/cell_niche_pca_explained_variance_ratio.png`

### Downstream analysis scripts
- `/banach1/joe/share/SORBET/3_3_sub_pca_mislabelling.py`
- `/banach1/joe/share/SORBET/5_1_fit_sparse_cca_cv.py`
- `/banach1/joe/share/SORBET/set_enrichment_cca.py`
- `/banach1/joe/share/SORBET/4_tcn_analysis_combined_script.py`
- `/banach1/joe/share/SORBET/5_3_analyze_cca_models.py`
- `/banach1/joe/share/SORBET/3_3_sub_tcell_analysis.py`
- `/banach1/joe/share/SORBET/5_2_fit_sparse_cca_combined.py`
- `/banach1/joe/share/SORBET/3_1_plot_idws_embeddings.py`

## Submission Interpretation

- IMC and CODEX raw inputs are present under `/banach1/joe/projects/SORBET/data` and/or `/banach1/joe/SORBET_raw/data`.
- IMC and CODEX historical graph/mask artifacts are present under `/banach1/joe/projects/SORBET/data`, but they should be used as reference comparisons after regeneration from raw data.
- CosMx historical raw/processed inputs, graphs, and masks are present under `/banach1/joe/projects/SORBET/data/CosMx`; the official source-of-truth benchmark remains `outputs/model_search_10x5_docker`.
- `/banach1/joe/omics/IMC/reasoning` contains candidate downstream IMC embeddings/plots; use them for provenance comparison or inherited-context labeling only unless regenerated.
- New regenerated artifacts should be written outside this repo. The active writable staging root for this pass is `/banach1/shay/submission_ready_20260428/`, with committed small manifests and checksums.
