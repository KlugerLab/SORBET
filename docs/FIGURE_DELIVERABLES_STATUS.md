# Figure Deliverables Status

Generated: 2026-04-28 UTC

## Evidence Source

Exact manuscript/review source inspected:

- `https://github.com/jmcunnin/SORBET_writeup/commit/a9c58c81ad313c19823fb4b3453f4edfb972e817`
- manuscript source: `Wrteup/sn-article.tex`
- response source: `reviews/nature_communications/round_1/reviews.tex`

Critical status:

- The manuscript source references final figure images under `Wrteup/images/`.
- This repository does not contain those manuscript image files, except for unrelated/local `assets/Overview.png`.
- `/banach1/joe/share` was scanned on 2026-04-28 and did not contain manuscript figure image assets, downstream reasoning output packets, embeddings, IDWS/CPS outputs, sparse CCA outputs, TCN outputs, T-cell outputs, or mislabeling/PCA outputs.
- Several manuscript/response figure references still use `***` placeholders.
- Therefore figures are mapped but not regenerated or fully validated.

## Command Surface

Dry-run command:

```bash
make generate-paper-figures
make regenerate-figures
```

This target prints candidate local scripts. It does not regenerate final manuscript figures because final figure inputs/assets are not present in this checkout.

## Exact Manuscript Figure Matrix

| Manuscript artifact | Required image path in writeup | Content | Local source script / command | Local status |
|---|---|---|---|---|
| Main Figure 1 | `images/fig.1.overview_perf.png` | SORBET overview, CosMx performance, subgraph predictions | `make summarize-top-models`; plotting lineage not frozen | Blocked: final image absent locally; performance table validated |
| Main Figure 3 | `images/fig.3.tissue_prioritization.png` | CPS, CNE UMAP, tissue maps, PCA/mislabeling, T-cell activation | `scripts/3_1_plot_idws_embeddings.py`, `scripts/3_2_plot_idws_cell_plots.py`, `scripts/3_3_sub_pca_mislabelling.py`, `scripts/3_3_sub_tcell_analysis.py` | Blocked: input embeddings/CPS artifacts not frozen |
| Main Figure 4 | `images/fig.4.tcn_analysis.png` | TCN patterns, CT-distance significance, marker heatmaps/violins | `scripts/4_tcn_analysis_combined_script.py` | Blocked: TCN input packet not frozen |
| Main Figure 5 | `images/fig.5.marker_prioritization.png` | sCCA marker programs and Local Moran's I | `scripts/5_1_fit_sparse_cca_cv.py`, `scripts/5_2_fit_sparse_cca_combined.py` | Blocked: sCCA inputs/model lineage not frozen |
| Main Figure 6 | `images/fig.6.additional_datasets.png` | IMC/CODEX performance, CPS, tissue plots, marker importance | `make summarize-other-datasets`; fresh run commands via `make run-other-datasets` | Blocked for fresh promoted `uncertainty_heuristic_final`; inherited results summarized |
| Supplementary Fig. 1 | `images/graph_predictions.validation.png` | CosMx held-out batch ROC | `scripts/run_top_model_batch_holdout.py`; `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` | Data ready; final image absent |
| Supplementary Fig. 2 | `images/sfig.2.cosmx_tissue.png` | CosMx CPS exponent/tissue plots | `scripts/3_1_plot_idws_embeddings.py`, `scripts/3_2_plot_idws_cell_plots.py` | Blocked: figure inputs absent |
| Supplementary Fig. 3 | `images/sfig.3.c1_tissue.png` | IMC CPS exponent/tissue plots | same reasoning scripts, IMC inputs | Blocked: IMC graph/mask inputs absent |
| Supplementary Fig. 4 | `images/sfig.4.CODEX_tissue.png` | CODEX CPS exponent/tissue plots | same reasoning scripts, CODEX inputs | Blocked: CODEX graph/mask inputs absent |
| Supplementary Fig. 5 | `images/sfig.5.cell_niche_embeddings.png` | CNE embeddings for CosMx, IMC, CODEX | `scripts/2_2_plot_cell_subgraph_embeddings.py` | Blocked: combined embedding artifacts absent |
| Supplementary Fig. 6 | `images/sfig.6.subgraph_embeddings.png` | SE embeddings for CosMx, IMC, CODEX | `scripts/2_2_plot_cell_subgraph_embeddings.py` | Blocked: combined embedding artifacts absent |
| Supplementary Fig. 7 | `images/sfig.7.marker_programs.png` | Complete sCCA marker programs for all datasets | `scripts/5_2_fit_sparse_cca_combined.py` | Blocked: sCCA artifacts absent |
| Supplementary Fig. 8 | `images/sfig.8.tcell_analysis.png` | Additional T-cell activation CPS analyses | `scripts/3_3_sub_tcell_analysis.py` | Blocked: T-cell analysis inputs absent |
| Supplementary Fig. 9 | `images/sfig.9.pca_center.png` | PCA/mislabeling analysis | `scripts/3_3_sub_pca_mislabelling.py` | Blocked: embedding/profile inputs absent |
| Supplementary Fig. 10 | `images/sfig.9.cosmx_qc.png` | CosMx QC and clinical/data characteristics | preprocessing/QC plotting lineage not identified | Blocked: final image absent |
| Supplementary Fig. 11 | `images/sfig.10.TCN_patterns.png` | Significant TCN pattern heatmaps | `scripts/4_tcn_analysis_combined_script.py` | Blocked |
| Supplementary Fig. 12 | `images/sfig.11.TCN_ct_significance.png` | TCN CT-distance significance | `scripts/4_tcn_analysis_combined_script.py` | Blocked |
| Supplementary Fig. 13a | `images/sfig.12.TCN_marker_heatmap.a.png` | TCN marker heatmap part A | `scripts/4_tcn_analysis_combined_script.py` | Blocked |
| Supplementary Fig. 13b | `images/sfig.12.TCN_marker_heatmap.b.png` | TCN marker heatmap part B | `scripts/4_tcn_analysis_combined_script.py` | Blocked |
| Supplementary Fig. 14 | `images/sfig.14.TCN_Marker_Per_CT.png` | Top ten markers per cell type | `scripts/4_tcn_analysis_combined_script.py` | Blocked |
| Commented-out supplementary figure | `images/sfig.13.TCN_classifier_perf.png` | Cell-origin classifier performance | commented out in manuscript | Not required unless uncommented |

## Exact Manuscript Table Matrix

| Manuscript table | Label | Content | Local status |
|---|---|---|---|
| Supplementary Table: melanoma characteristics | `suppl:tables:cosmx_summary` | 47-patient clinical/demographic summary | Present in manuscript source; source data not independently validated here |
| Supplementary Table: dataset summary | `suppl:tables:datasets` | IMC/CODEX/CosMx sample and feature counts | Present in manuscript source; IMC/CODEX local graph data absent |
| Supplementary Table: model search spaces | `suppl:tables:models` | per-dataset model structure search space | Present in manuscript source; does not match final source-of-truth selected config language without editing |
| Hyperparameter table | `tab:hyperparameters` | referenced by methods for graph/model/reasoning parameters | Referenced in manuscript; table content not fully validated in this pass |
| Per-dataset performance summary | reviewer-requested | N, cells, markers, mAUROC, PR-AUC, operating point, calibration, enriched patterns | Partial: CosMx final and inherited IMC/CODEX summaries exist; F1/operating-point/enriched-pattern table not ready |
| Reproducibility appendix/table | reviewer-requested | seeds, versions, exact configs, preprocessing, baseline commands | Partial: CosMx packet ready; full all-dataset appendix incomplete |
| sCCA ranked lists | reviewer-requested | top pathways/gene families/ranked marker lists | Blocked: sCCA final artifacts absent |

## Validated Deliverables

| Deliverable | Output |
|---|---|
| CosMx final top-model performance table | `docs/external_top_models_repro/metrics/final_summary.csv` |
| CosMx per-fold final metrics | `docs/external_top_models_repro/metrics/per_fold_metrics.csv` |
| CosMx separate batch holdout table | `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` |
| Existing inherited IMC/CODEX metric summary | `docs/external_top_models_repro/metrics/other_datasets_summary.csv` |

Current promoted model for figure/table defaults:

- Primary promoted model: `uncertainty_heuristic_final`
- Top-CV comparator: `subgraph_attention_final`

## Figure Asset Restoration Result

Shared storage was searched before attempting regeneration. No manuscript-ready figure images or downstream output packets were found under `/banach1/joe/share`. No figures were restored or regenerated in this pass because the required graph/mask inputs and downstream analysis inputs remain absent.

## Reviewer-Driven Analyses Status

| Analysis | Status | Notes |
|---|---|---|
| Embeddings | Blocked | CNE/SE artifacts not frozen locally |
| IDWS/CPS plots | Blocked | final CPS/input lineage absent locally and in scanned shared storage |
| Cell/subgraph visualization | Blocked | final figure assets absent |
| Mislabeling/PCA analysis | Blocked | script exists, inputs not frozen |
| T-cell analysis | Blocked | script exists, inputs not frozen |
| Sparse CCA | Blocked | scripts exist, final sCCA inputs/outputs absent |
| TCN figures | Blocked | script exists, final TCN packet absent |
| Final performance summaries | Done for CosMx; partial for IMC/CODEX | Other datasets are inherited previous-protocol summaries only |
| Robustness/sensitivity analyses | Partial | CosMx batch holdout done; whole-graph/permutation/marker/k/MS/aggregation sweeps not frozen |

## Safe Figure Claims Today

- CosMx final 10 x 5 table values are validated.
- CosMx batch holdout table values are available separately.
- Existing IMC/CODEX inherited output summaries are available.
- Exact manuscript figure IDs and requested image paths are mapped.

## Not Safe Today

- Do not claim all figures were regenerated.
- Do not claim reviewer-requested ablation/sensitivity figures are complete.
- Do not use inherited IMC/CODEX results as fresh promoted-architecture results.
- Do not leave manuscript `***` placeholders in any submission artifact.
