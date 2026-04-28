# Figure Deliverables Status

Generated: 2026-04-28 UTC

## Evidence Status

The requested writeup/review commit is inaccessible in this environment, so exact figure numbering, panel labels, and reviewer-specific response commitments are provisional. This table is built from local scripts, the current README, and the canonical reference notes.

## Command Surface

Safe dry-run command:

```bash
make generate-paper-figures
```

This target prints figure-generation commands and refuses to write into an existing output root. It does not regenerate all figures because several manuscript assets and the writeup commit are not present in this repo.

## Deliverable Matrix

| Deliverable | Script / command | Primary input | Expected output | Status | Paper/reviewer link |
|---|---|---|---|---|---|
| Final top-model performance table | `make summarize-top-models` | `outputs/model_search_10x5_docker/final_summary.csv` | stdout table; tracked CSV in `docs/external_top_models_repro/metrics/final_summary.csv` | Ready | Main performance claim |
| Per-fold top-model metrics | `scripts/validate_submission_artifacts.py` | raw final JSONs under `outputs/model_search_10x5_docker/repeat_*/perf/*_final/` | `docs/external_top_models_repro/metrics/per_fold_metrics.csv` | Ready | Main performance/statistical support |
| Batch holdout robustness table | `scripts/run_top_model_batch_holdout.py --execute` | `run_5612` train, `run_5619` test, fixed mask | `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` | Ready as separate robustness result | Reviewer/protocol robustness |
| Overview figure | existing asset | `assets/Overview.png` | existing bitmap | Existing, not regenerated | Intro/overview |
| CV summary plot | `python scripts/1_2_plot_cv_summary.py` | learning outputs / perf JSONs | manuscript figure path TBD | Script exists, not rerun in this pass | Performance figure |
| Cell/subgraph embeddings | `python scripts/2_2_plot_cell_subgraph_embeddings.py` | trained combined model, cell/subgraph embeddings | embedding plots | Script exists, input lineage not frozen | Interpretability figure |
| IDWS embeddings | `python scripts/3_1_plot_idws_embeddings.py` | embeddings and IDWS scores | IDWS embedding plots | Script exists, input lineage not frozen | Reasoning/IDWS figure |
| IDWS cell plots | `python scripts/3_2_plot_idws_cell_plots.py` | graph files, embeddings, IDWS scores | cell-level spatial plots | Script exists, input lineage not frozen | Cell visualization |
| Mislabeling analysis | `python scripts/3_3_sub_pca_mislabelling.py` | subgraph/cell embeddings and labels | PCA/mislabeling figure | Script exists, input lineage not frozen | Reviewer concern on labels/failures |
| T-cell analysis | `python scripts/3_3_sub_tcell_analysis.py` | embeddings, graph metadata, T-cell marker data | T-cell analysis figure | Script exists, input lineage not frozen | Biological interpretation |
| Sparse CCA CV | `python scripts/5_1_fit_sparse_cca_cv.py` | embeddings and marker matrix | sparse CCA CV outputs | Script exists, not rerun | Reasoning/sparse CCA |
| Sparse CCA combined | `python scripts/5_2_fit_sparse_cca_combined.py` | combined embeddings and marker matrix | sparse CCA model/plots | Script exists, not rerun | Reasoning/sparse CCA |
| TCN figures | `python scripts/4_tcn_analysis_combined_script.py` | TCN analysis inputs, patient folds | TCN figures | Script exists, not rerun | TCN reviewer/paper section |
| Additional dataset tables | existing baseline scripts | `outputs/codex_learning_external`, `outputs/imc_learning_external`, baseline outputs | table/plots TBD | Needs writeup commit mapping | Additional datasets |

## Current Blockers

- The writeup/review commit must be made available to map exact figure/table requirements.
- The final manuscript figure output directory and naming convention are not available locally.
- Several interpretability figures depend on combined-model embedding artifacts whose exact paper-facing lineage is not frozen in the current source-of-truth top-model packet.
- TCN inputs are external to the top-model run and need a separate provenance packet before the TCN figures can be marked ready.

## Safe Figure Claims Today

- Final top-model performance table is validated.
- Batch holdout robustness table is available separately.
- Scripts exist for embeddings, IDWS, mislabeling, T-cell, sparse CCA, and TCN deliverables.

## Not Safe Today

- Do not claim all figures have been regenerated.
- Do not claim reviewer-requested figure/table items are complete until the writeup commit is reviewed.
- Do not mix combined-model interpretability outputs with final held-out performance claims without explaining the different protocols.
