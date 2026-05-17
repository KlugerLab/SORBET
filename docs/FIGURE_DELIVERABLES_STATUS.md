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
- `/banach1/joe` was scanned on 2026-04-28. Raw IMC/CODEX inputs and historical graph/mask reference artifacts were found under `/banach1/joe/projects/SORBET/data`; candidate IMC reasoning assets were found under `/banach1/joe/omics/IMC/reasoning`.
- Fresh promoted IMC/CODEX performance runs are complete from regenerated artifacts under `/banach1/shay/submission_ready_20260428/`.
- Reference derived artifacts are not promoted as regenerated figure inputs unless regeneration remains blocked and the exception is explicitly labeled.
- Several manuscript/response figure references still use `***` placeholders.
- Fresh promoted explainability artifacts were first regenerated for CosMx, IMC, and CODEX under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`.
- The IDWS-dependent explainability artifacts were then superseded by the model-faithful all-dataset rerun under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`; see `docs/MODEL_FAITHFUL_EXPLAINABILITY_RERUN_20260516.md`.
- Therefore figure inputs are substantially improved. A combined T-cell/MHC
  association panel has been assembled, but the remaining final multi-panel
  manuscript image files still need writeup-specific layout/export validation.

## Command Surface

Figure input packet generation:

```bash
make generate-paper-figures
make regenerate-figures
```

This target writes a non-overwriting figure input packet under `/banach1/shay/submission_ready_20260428/paper_figures/` and records checksums in `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`. It does not perform the final multi-panel manuscript layout/export by itself.

## Exact Manuscript Figure Matrix

| Manuscript artifact | Required image path in writeup | Content | Local source script / command | Local status |
|---|---|---|---|---|
| Main Figure 1 | `images/fig.1.overview_perf.png` | SORBET overview, CosMx performance, subgraph predictions | `make summarize-top-models`; plotting lineage not frozen | Blocked: final image absent locally; performance table validated |
| Main Figure 3 | `images/fig.3.tissue_prioritization.png` | CPS, CNE UMAP, tissue maps, PCA/mislabeling, T-cell activation | `make run-model-faithful-explainability`; `scripts/3_3_sub_pca_mislabelling.py`; `make run-tcell-activation-recovery`; `make run-tcell-style-biology`; `make assemble-tcell-panel` | Partial: model-faithful IDWS/CPS and per-graph tissue plots regenerated for CosMx/IMC/CODEX; CosMx PCA/mislabeling rerun with p=3 model-faithful scores; CosMx/IMC/CODEX T-cell/MHC association panels generated with cautious association-only interpretation; final full Figure 3 assembled image absent |
| Main Figure 4 | `images/fig.4.tcn_analysis.png` | TCN patterns, CT-distance significance, marker heatmaps/violins | `make validate-cell-typing-inputs`; `make run-model-faithful-explainability`; `make run-tcn-analysis-model-faithful`; `scripts/4_tcn_analysis_combined_script.py` | Regenerated with model-faithful, attribution-weighted CNE CPS anchors: Integrated Gradients through the set2set readout/head, p=3, `|CPS|>=0.5`; current all-dataset-score TCN root produced 6 promoted-IDWS TCN combinations, 1,620 IDWS signature rows, 97 figure/table artifacts under `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001`; final assembled image still absent |
| Main Figure 5 | `images/fig.5.marker_prioritization.png` | sCCA marker programs and Local Moran's I | `scripts/5_1_fit_sparse_cca_cv.py`, `scripts/5_2_fit_sparse_cca_combined.py` | Blocked: sCCA inputs/model lineage not frozen |
| Main Figure 6 | `images/fig.6.additional_datasets.png` | IMC/CODEX performance, CPS, tissue plots, marker importance | `make regenerate-dataset-artifacts`; `make run-promoted-other-datasets-smoke`; `make summarize-promoted-other-datasets`; `make run-promoted-explainability` | Partial: fresh promoted metrics and IMC/CODEX explainability artifacts complete; final rendered image and marker-importance panel assembly still absent |
| Supplementary Fig. 1 | `images/graph_predictions.validation.png` | CosMx held-out batch ROC | `scripts/run_top_model_batch_holdout.py`; `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` | Data ready; final image absent |
| Supplementary Fig. 2 | `images/sfig.2.cosmx_tissue.png` | CosMx CPS exponent/tissue plots | `make run-model-faithful-explainability` | Partial: model-faithful CosMx IDWS/CPS and 47 per-graph tissue plots regenerated; final assembled image absent |
| Supplementary Fig. 3 | `images/sfig.3.c1_tissue.png` | IMC CPS exponent/tissue plots | `make run-model-faithful-explainability` | Partial: model-faithful IMC IDWS/CPS and 29 per-graph tissue plots regenerated; final assembled image absent |
| Supplementary Fig. 4 | `images/sfig.4.CODEX_tissue.png` | CODEX CPS exponent/tissue plots | `make run-model-faithful-explainability` | Partial: model-faithful CODEX IDWS/CPS and 35 per-graph tissue plots regenerated; final assembled image absent |
| Supplementary Fig. 5 | `images/sfig.5.cell_niche_embeddings.png` | CNE embeddings for CosMx, IMC, CODEX | `make run-promoted-explainability`; `scripts/2_2_plot_cell_subgraph_embeddings.py` | Partial: combined CNE coordinates/plots regenerated for all three datasets; final assembled image absent |
| Supplementary Fig. 6 | `images/sfig.6.subgraph_embeddings.png` | SE embeddings for CosMx, IMC, CODEX | `make run-promoted-explainability`; `scripts/2_2_plot_cell_subgraph_embeddings.py` | Partial: combined SE coordinates/plots regenerated for all three datasets; final assembled image absent |
| Supplementary Fig. 7 | `images/sfig.7.marker_programs.png` | Complete sCCA marker programs for all datasets | `scripts/5_2_fit_sparse_cca_combined.py` | Blocked: sCCA artifacts absent |
| Supplementary Fig. 8 | `images/sfig.8.tcell_analysis.png` | Additional T-cell/MHC CPS association analyses | `make run-tcell-activation-recovery`; `make run-tcell-style-biology`; `make assemble-tcell-panel`; `scripts/run_tcell_activation_recovery.py`; `scripts/run_tcell_style_biology.py`; `scripts/assemble_tcell_biology_panel.py` | Recovered for CosMx, IMC, and CODEX: model-faithful CPS T-cell/MHC or immune-marker association tables and heatmaps generated; combined panel assembled at `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png`; manuscript text must avoid causal activation wording |
| Supplementary Fig. 9 | `images/sfig.9.pca_center.png` | PCA/mislabeling analysis | `scripts/3_3_sub_pca_mislabelling.py` | Input ready for CosMx promoted packet: PCA/mislabeling plots regenerated with model-faithful p=3 scores and copied into the figure packet; final assembled image absent |
| Supplementary Fig. 10 | `images/sfig.9.cosmx_qc.png` | CosMx QC and clinical/data characteristics | preprocessing/QC plotting lineage not identified | Blocked: final image absent |
| Supplementary Fig. 11 | `images/sfig.10.TCN_patterns.png` | Significant TCN pattern heatmaps | `make run-tcn-analysis-model-faithful`; `make summarize-tcn-analysis-model-faithful` | Regenerated with model-faithful attribution-weighted CNE CPS anchors; current all-dataset-score root has `tcn_panels/combination_heatmap_1.svg` through `_6.svg`; final assembled image still absent |
| Supplementary Fig. 12 | `images/sfig.11.TCN_ct_significance.png` | TCN CT-distance significance | `make run-tcn-analysis-model-faithful` | Regenerated with model-faithful attribution-weighted CNE CPS anchors; current all-dataset-score root has `tcn_panels/ct_sig_1.svg` through `_6.svg`; final assembled image still absent |
| Supplementary Fig. 13a | `images/sfig.12.TCN_marker_heatmap.a.png` | TCN marker heatmap part A | `make run-tcn-analysis-model-faithful` | Regenerated with model-faithful attribution-weighted CNE CPS anchors; marker heatmaps/signature CSVs for combinations 1-6 available; final assembled image still absent |
| Supplementary Fig. 13b | `images/sfig.12.TCN_marker_heatmap.b.png` | TCN marker heatmap part B | `make run-tcn-analysis-model-faithful` | Regenerated with model-faithful attribution-weighted CNE CPS anchors; marker heatmaps/signature CSVs for combinations 1-6 available; final assembled image still absent |
| Supplementary Fig. 14 | `images/sfig.14.TCN_Marker_Per_CT.png` | Top ten markers per cell type | `make run-tcn-analysis-model-faithful` | Regenerated with model-faithful attribution-weighted CNE CPS anchors; top-marker effect-size tables/forest plots available for Mal, T.CD8, T.CD4, T.cell, B.cell, Macrophage, and CAF; final assembled image still absent |
| Commented-out supplementary figure | `images/sfig.13.TCN_classifier_perf.png` | Cell-origin classifier performance | commented out in manuscript | Not required unless uncommented |

## Exact Manuscript Table Matrix

| Manuscript table | Label | Content | Local status |
|---|---|---|---|
| Supplementary Table: melanoma characteristics | `suppl:tables:cosmx_summary` | 47-patient clinical/demographic summary | Present in manuscript source; source data not independently validated here |
| Supplementary Table: dataset summary | `suppl:tables:datasets` | IMC/CODEX/CosMx sample and feature counts | Present in manuscript source; IMC/CODEX raw and reference graph counts validated, regenerated artifact counts pending |
| Supplementary Table: model search spaces | `suppl:tables:models` | per-dataset model structure search space | Present in manuscript source; does not match final source-of-truth selected config language without editing |
| Hyperparameter table | `tab:hyperparameters` | referenced by methods for graph/model/reasoning parameters | Referenced in manuscript; table content not fully validated in this pass |
| Per-dataset performance summary | reviewer-requested | N, cells, markers, mAUROC, PR-AUC, operating point, calibration, enriched patterns | Partial: CosMx final and fresh IMC/CODEX AUROC/PR-AUC/Brier/ECE summaries exist; F1/operating-point/enriched-pattern table not ready |
| Reproducibility appendix/table | reviewer-requested | seeds, versions, exact configs, preprocessing, baseline commands | Partial: CosMx packet ready; full all-dataset appendix incomplete |
| sCCA ranked lists | reviewer-requested | top pathways/gene families/ranked marker lists | Blocked: sCCA final artifacts absent |

## Validated Deliverables

| Deliverable | Output |
|---|---|
| CosMx final top-model performance table | `docs/external_top_models_repro/metrics/final_summary.csv` |
| CosMx per-fold final metrics | `docs/external_top_models_repro/metrics/per_fold_metrics.csv` |
| CosMx separate batch holdout table | `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` |
| Fresh promoted IMC/CODEX metric summary | `docs/external_top_models_repro/metrics/other_datasets_summary.csv` |
| Promoted CosMx/IMC/CODEX explainability artifact manifest | `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv` |
| Model-faithful CPS attribution summary | `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv` |
| Model-faithful CPS artifact manifest | `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv` |
| Model-faithful TCN summary | `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv` |
| Model-faithful TCN artifact manifest | `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv` |
| All-dataset model-faithful CPS/IDWS summary | `docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv` |
| All-dataset model-faithful explainability manifest | `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv` |
| Current CosMx model-faithful TCN summary from all-dataset CPS root | `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv` |
| Current CosMx model-faithful TCN artifact manifest from all-dataset CPS root | `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_by_dataset_artifacts_20260516.csv` |
| IMC/CODEX T-cell-style association summary | `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv` |
| IMC/CODEX T-cell-style association tests | `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_tests_20260517.csv` |
| IMC/CODEX T-cell-style artifact manifest | `docs/external_top_models_repro/manifests/tcell_style_biology_imc_codex_artifacts_20260517.csv` |
| Combined CosMx/IMC/CODEX T-cell-style panel manifest | `docs/external_top_models_repro/manifests/tcell_style_biology_panel_artifacts_20260517.csv` |
| CosMx T-cell/MHC recovery summary | `docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv` |
| CosMx T-cell/MHC recovery tests | `docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv` |
| CosMx T-cell/MHC recovery artifact manifest | `docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv` |

Current promoted model for figure/table defaults:

- Primary promoted model: `uncertainty_heuristic_final`
- Top-CV comparator: `subgraph_attention_final`

## Figure Asset Restoration Result

Shared storage was searched before attempting regeneration. Raw IMC/CODEX inputs and historical graph/mask references were found, candidate IMC downstream reasoning assets were found, and fresh promoted IMC/CODEX performance runs were completed from regenerated artifacts.

Fresh explainability outputs were regenerated rather than copied:

- Root: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`
- Manifest: `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`
- CosMx: 47 per-graph tissue plots, cell embeddings `158777x64`, subgraph embeddings `430x64`
- IMC: 29 per-graph tissue plots, cell embeddings `52286x64`, subgraph embeddings `378x64`
- CODEX: 35 per-graph tissue plots, cell embeddings `512614x64`, subgraph embeddings `1255x64`

No final multi-panel manuscript figure images were restored or assembled in this pass. The generated plot files are downstream artifacts and figure-packet inputs; final layout/export still needs manuscript-facing assembly.

## Figure Packet Generated 2026-05-11

A manuscript-facing figure input packet was generated from the promoted `uncertainty_heuristic_final` performance tables and regenerated explainability outputs:

- Root: `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260511T214916Z`
- Repo manifest: `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`
- Packet manifest: `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260511T214916Z/figure_packet_manifest.csv`
- Files under packet root: 133, including 132 manifest rows plus the packet manifest

Included:

- CosMx top-3 final AUROC summary plot.
- Promoted SORBET versus same-split baseline AUROC summary plot for CosMx/IMC/CODEX.
- CNE UMAP, subgraph UMAP, IDWS UMAP, positive/negative IDWS subset plots for CosMx, IMC, and CODEX.
- Per-graph tissue/IDWS plots for all 47 CosMx, 29 IMC, and 35 CODEX graphs.
- CosMx PCA/mislabeling propensity and top-5 biplot outputs as PNG and SVG files.

This packet supplies figure inputs with explicit `.png` extensions and checksums. It is not yet the final multi-panel manuscript layout; that assembly step remains separate.

## Figure Packet Refreshed 2026-05-16

The figure input packet was refreshed after the model-faithful IDWS rerun:

- Root: `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`
- Repo manifest: `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`
- Manifest status: `132/132` generated, `0` missing
- IDWS/tissue sources: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`
- CNE/SE embedding plot sources: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001` because embeddings did not change and rerunning `2_2_plot_cell_subgraph_embeddings.py` would overwrite symlinked coordinate files.

The refreshed packet includes model-faithful p=3 IDWS UMAPs and tissue plots for
CosMx, IMC, and CODEX, plus CosMx PCA/mislabeling panels rerun with the same
model-faithful score file.

## Reviewer-Driven Analyses Status

| Analysis | Status | Notes |
|---|---|---|
| Embeddings | Done for promoted combined reasoning runs | regenerated for CosMx, IMC, and CODEX under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`; reused unchanged in the model-faithful packet |
| IDWS/CPS plots | Done with model-faithful set2set correction | regenerated for CosMx, IMC, and CODEX under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001` |
| Cell/subgraph visualization | Partial | CNE/SE embedding plots and per-graph tissue plots regenerated; final manuscript panels absent |
| Mislabeling/PCA analysis | Done for CosMx promoted packet | `scripts/3_3_sub_pca_mislabelling.py` repaired and rerun in Docker using `model_faithful_idw_scores.npz`, p=3 |
| T-cell analysis | Recovered for CosMx, IMC, and CODEX; combined panel assembled | CosMx recovery completed from current graphs, h5ad cell typing, and model-faithful CPS scores with 15 BY-significant q <= 0.05 associations. IMC/CODEX extension completed from regenerated graphs and dataset-specific annotation files with 1 IMC and 19 CODEX BY-significant associations. Combined panel assembled under `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002`; present as association-only and not as causal activation |
| Sparse CCA | Partial | full-data CV completed for CosMx, IMC, and CODEX; the IDWS correction does not change CCA inputs because CCA uses CNE embeddings and marker features; combined marker-program fits remain blocked by dense multi-hour runtime |
| TCN figures | Regenerated; assembly pending | Cell-typing h5ad inputs were validated and TCN completed from current CosMx embeddings/current `.h5py` graphs using the all-dataset model-faithful CPS score file; 6 promoted-IDWS combinations, 1,620 IDWS signature rows, and 97 figure/table artifacts are available; final manuscript panel assembly is still pending |
| Final performance summaries | Done for CosMx, IMC, and CODEX | Fresh promoted IMC/CODEX AUROC/PR-AUC/Brier/ECE complete; operating-point metrics and final rendered figure still pending |
| Robustness/sensitivity analyses | Partial | CosMx batch holdout done; whole-graph/permutation/marker/k/MS/aggregation sweeps not frozen |

## Safe Figure Claims Today

- CosMx final 10 x 5 table values are validated.
- CosMx batch holdout table values are available separately.
- IMC/CODEX raw inputs and reference graph/mask artifacts are available and checksummed for comparison.
- Fresh promoted IMC/CODEX output summaries are available.
- Promoted combined-model embeddings are regenerated for CosMx, IMC, and CODEX.
- Model-faithful IDWS/CPS and per-graph tissue plots are regenerated for CosMx, IMC, and CODEX.
- CosMx model-faithful TCN, marker, performance, and PCA/mislabeling inputs are regenerated from the same p=3 CPS score file.
- CosMx T-cell/MHC recovery tables and heatmaps are regenerated from current
  graphs, current h5ad cell typing, and the same model-faithful CPS score root.
- IMC/CODEX T-cell-style association tables and heatmaps are regenerated from
  current graphs, model-faithful CPS scores, and dataset-specific annotation
  files; the combined CosMx/IMC/CODEX panel is assembled.
- Exact manuscript figure IDs and requested image paths are mapped.

## Not Safe Today

- Do not claim all figures were regenerated.
- Do not claim reviewer-requested ablation/sensitivity figures are complete.
- Do not claim all final multi-panel manuscript figures were assembled from the regenerated explainability outputs; only the T-cell-style panel is assembled.
- Do not claim IMC/CODEX are uniformly strong; IMC is supportive but variable under the direct promoted architecture.
- Do not claim IMC/CODEX TCN biological cell-type analyses are complete; only numeric cluster pickles were found for those datasets.
- Do not claim the T-cell/MHC recovery proves T-cell activation; it is an
  association analysis and the old macrophage-naive CD4+ headline is weak under
  the current recovered run.
- Do not leave manuscript `***` placeholders in any submission artifact.
