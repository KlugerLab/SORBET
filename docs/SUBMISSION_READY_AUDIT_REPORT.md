# Submission Ready Audit Report

Generated: 2026-04-28 UTC

## Overall Status

Not fully submission-ready yet.

The core CosMx top-model reproducibility packet is frozen and validated. The promoted model is now `uncertainty_heuristic_final`. The writeup/review commit is inspected, exact reviewer/figure requirements are mapped, shared storage has been inventoried, and protocol corrections are documented.

The repo is still not fully submission-ready because manuscript-response placeholders remain, most final multi-panel manuscript figures are not assembled, and several reviewer-requested ablations are not frozen at full 10 x 5 scale. Core top-model validation, dataset-specific IMC/CODEX transfer runs, same-split classical baselines, IMC/CODEX regression checks, promoted explainability artifacts, the CosMx PCA/mislabeling figure inputs, CosMx/IMC/CODEX T-cell-style association panels, a CosMx model-faithful TCN pass, and reviewer-ablation smoke checks are now regenerated or validated.

2026-05-11 update:

- Local legacy outputs were archived to `/banach1/shay/SORBET_submission_cleanup_20260511/outputs`.
- `data/CosMx/graphs` now symlinks to the hash-matched external graph copy at `/banach1/shay/CosMx_graphs`.
- Promoted explainability was revalidated in resume mode after the symlink change.
- A figure input packet was generated at `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260511T214916Z`.
- The final multi-panel manuscript figures still need layout/export and manuscript insertion.

## Paper / Review Commit Inspected

- Repo: `https://github.com/jmcunnin/SORBET_writeup`
- Commit: `a9c58c81ad313c19823fb4b3453f4edfb972e817`
- Commit date: `2026-03-31T21:10:49Z`
- Commit message: `changes due to new revision.`
- Files inspected:
  - `Wrteup/sn-article.tex`
  - `reviews/nature_communications/round_1/README.md`
  - `reviews/nature_communications/round_1/TODO.md`
  - `reviews/nature_communications/round_1/reviews.tex`

Requirement matrix:

- `docs/SUBMISSION_REQUIREMENTS.md`

Protocol correction memo:

- `docs/MANUSCRIPT_PROTOCOL_CORRECTIONS.md`

## Source-Of-Truth Experiment

- Source-of-truth root: `outputs/model_search_10x5_docker`
- Tracked provenance packet: `docs/external_top_models_repro/`
- Runtime: `sorbet:latest`, image ID `sha256:a97dbbb786404d265950ff20e23365156f43b0f2fa4944c1632ea3faadc4b6cc`
- Fixed mask: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- Fixed mask SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- Graph checksums: `outputs/model_search_10x5_docker/reproduction_bundle/provenance/input_file_inventory.csv`
- Validator: `make validate-submission-artifacts`
- Primary promoted model: `uncertainty_heuristic_final`

Important mismatch with writeup text:

- The writeup commit describes stochastic S100B-weighted anchor sampling and 10 subgraphs per slide per epoch.
- The validated final 0.8+ top-model runs used a fixed mask, no `--stochastic_anchors`, copied split JSONs, and `--no_validation`.
- The manuscript/response must be edited to match the validated protocol or the final experiment must be rerun under the manuscript protocol.

## Promoted Model Decision

Decision file:

- `docs/MODEL_PROMOTION_DECISION.md`

Decision:

- Primary promoted model: `uncertainty_heuristic_final`.
- Report `subgraph_attention_final` alongside it as the top-CV comparator.

Reason:

- `uncertainty_heuristic_final` has nearly identical final 10 x 5 CV AUROC to `subgraph_attention_final` (0.8116666667 versus 0.8126666667).
- `uncertainty_heuristic_final` is materially stronger in the separate batch holdout (0.7435897436 versus 0.6752136752).
- The paper should prioritize robustness/generalization over a 0.001 CV difference and should disclose this tension explicitly.

## Final CosMx 10 x 5 Results

| Family | Final output dir | Mean graph AUROC | Status |
|---|---|---:|---|
| `subgraph_attention` | `subgraph_attention_final` | 0.8126666667 | Official final held-out result / top-CV comparator |
| `uncertainty_heuristic` | `uncertainty_heuristic_final` | 0.8116666667 | Official final held-out result / primary promoted model |
| `dispersion_shrinkage` | `dispersion_shrinkage_final` | 0.77125 | Official final held-out result |

Do not report `0.8223` as final performance. It is validation/rescore-stage selection evidence.

## CosMx Batch Holdout

Separate run:

- Output root: `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`
- Train: `run_5612`, 25 graphs
- Test: `run_5619`, 22 graphs, 9 positives
- Summary: `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv`

| Family | Graph AUROC | Graph PR-AUC |
|---|---:|---:|
| `subgraph_attention` | 0.6752136752 | 0.7538645088 |
| `uncertainty_heuristic` | 0.7435897436 | 0.7106227106 |
| `dispersion_shrinkage` | 0.7264957265 | 0.8240740741 |

These are robustness results only and do not replace the official 10 x 5 final metric.

## IMC / CODEX Status

Run plan:

- `docs/OTHER_DATASETS_RUN_PLAN.md`

Command log:

- `docs/OTHER_DATASETS_COMMAND_LOG.md`

Results:

- `docs/OTHER_DATASETS_RESULTS.md`
- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

Fresh promoted-architecture runs are now complete for `uncertainty_heuristic_final` using regenerated graph/mask artifacts.

Shared-storage inventory:

- `docs/SHARED_STORAGE_ASSET_INVENTORY.md`
- scanned roots: `/banach1/joe/share`, `/banach1/joe/projects/SORBET`, `/banach1/joe/SORBET_raw`, `/banach1/joe/omics/IMC/reasoning`, and historical reimplementation roots.
- result: raw IMC/CODEX inputs and historical graph/mask reference artifacts were found and validated; candidate IMC reasoning assets were found; manuscript-ready final figure set was not found.

Validated manifests:

- `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`
- `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`
- `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv`

Active staging roots:

- regenerated artifacts: `/banach1/shay/submission_ready_20260428/regenerated`
- promoted full run: `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`
- promoted explainability run: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`
- `/banach1/joe/submission_ready_20260428/` is not writable and remains reference storage only.

Fresh promoted results:

| Dataset | Model/output dir | Splits | Mean AUROC | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Status |
|---|---|---:|---:|---:|---:|---:|---|
| IMC | `uncertainty_heuristic_final` | 50 | 0.7175000000 | 0.7077777778 | 0.2673626820 | 0.3068733552 | complete; below Space-GM baseline |
| CODEX | `uncertainty_heuristic_final` | 50 | 0.7298611111 | 0.7824682540 | 0.3020009467 | 0.3474728906 | complete; below Augur baseline |

Current-code IMC/CODEX regression checks are complete:

- `docs/IMC_CODEX_REGRESSION_AUDIT.md`
- `docs/external_top_models_repro/metrics/imc_codex_sorbet_regression_matrix_20260509.csv`

Bottom line: restoring historical-simple configs, one-draw stochastic masks, dynamic per-epoch resampling, and old-semantics regenerated graphs did not recover the older IMC/CODEX dominance.

The earlier `spanorm_to_range` IMC/CODEX direct-transfer run is superseded and retained only as a sensitivity/context run:

| Dataset | Mean AUROC | Mean PR-AUC | Status |
|---|---:|---:|---|
| IMC | 0.3350000000 | 0.4478968254 | superseded; wrong normalization for paper-aligned IMC |
| CODEX | 0.7966666667 | 0.8498452381 | superseded; wrong normalization for paper-aligned CODEX |

Existing inherited results retained as context only:

| Dataset | Model/output dir | Splits | Mean AUROC | Mean PR-AUC | Status |
|---|---|---:|---:|---:|---|
| IMC | `pdcd1_variant_soft_labels_fixed` | 50 | 0.3516666667 | 0.4383888889 | inherited, not final |
| IMC | `pdcd1_variant_uncertainty_heuristic_fixed` | 50 | 0.3516666667 | 0.4383888889 | inherited, not final |
| CODEX | `pdcd1_variant_soft_labels_fixed` | 50 | 0.7659722222 | 0.7997817460 | inherited context |
| CODEX | `pdcd1_variant_uncertainty_heuristic_fixed` | 50 | 0.7659722222 | 0.7997817460 | inherited context |

## Baseline Same-Split Status

Baseline plan and results:

- `docs/BASELINE_SAME_SPLITS_RUN_PLAN.md`
- `docs/BASELINE_SAME_SPLITS_RESULTS.md`
- `docs/OBSOLETE_BASELINE_RESULTS_ARCHIVE_20260504.md`
- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`
- `docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv`

Split audit:

| Dataset | Existing baseline packet | Split audit result | Paper-comparable status |
|---|---|---|---|
| CosMx | `outputs/baselines_vs_sorbet` | 20/20 split JSONs match official packet | reference only; rerun required under current known-version policy |
| IMC | `outputs/imc_learning_external` | 20/20 split JSONs differ from promoted split packet | obsolete/reference only |
| CODEX | `outputs/codex_learning_external` | 20/20 split JSONs differ from promoted split packet | obsolete/reference only |

Current known-version same-split baseline results available:

| Dataset | Method | Splits | Mean AUROC | Mean PR-AUC | Status |
|---|---|---:|---:|---:|---|
| CosMx | Augur | 50/50 | 0.6910000000 | 0.6931626984 | current known-version same-split run |
| CosMx | CITRUS | 50/50 | 0.7201666667 | 0.7551428571 | current known-version same-split run |
| CosMx | Space-GM | 50/50 | 0.6353333333 | 0.6561349206 | current known-version same-split run |
| IMC | Augur | 50/50 | 0.7616666667 | 0.7690555556 | current known-version same-split run |
| IMC | CITRUS | 50/50 | 0.6466666667 | 0.6578333333 | current known-version same-split run |
| IMC | Space-GM | 50/50 | 0.7947222222 | 0.7881111111 | current known-version same-split run |
| CODEX | Augur | 50/50 | 0.8373611111 | 0.8623769841 | current known-version same-split run |
| CODEX | Space-GM | 50/50 | 0.6781944444 | 0.7389246032 | current known-version same-split run |

Previously listed CosMx baseline rows from `outputs/baselines_vs_sorbet` are now excluded from submission-facing metrics. They are split-compatible reference results, not current known-version generated baseline results.
The old CosMx/IMC/CODEX baseline roots were moved from active `outputs/` to `/banach1/shay/obsolete_baseline_results_20260504/`.

Remaining baseline blockers:

- CODEX CITRUS if required by the response. A smoke attempt on 2026-05-18 remained in global Ward hierarchical clustering and produced no split-level result.
- CytoCommunity if required by the response. Docker smoke passes for one IMC/CODEX split, but full 10 x 5 results are not frozen and would require a long batch run.
- baseline batch holdout if the response claims baseline batch robustness

## Figure / Table Manifest

Figure status:

- `docs/FIGURE_DELIVERABLES_STATUS.md`

Mapped from manuscript:

- Main figures: `fig.1.overview_perf.png`, `fig.3.tissue_prioritization.png`, `fig.4.tcn_analysis.png`, `fig.5.marker_prioritization.png`, `fig.6.additional_datasets.png`
- Supplementary figures: batch holdout, CosMx/IMC/CODEX tissue plots, CNE/SE embeddings, marker programs, T-cell analysis, PCA/mislabeling, CosMx QC, TCN patterns/significance/marker heatmaps, marker-per-cell-type violins
- Supplementary tables: melanoma characteristics, dataset summary, model search spaces, hyperparameters, per-dataset performance, reproducibility appendix, ranked sCCA lists

Validated:

- CosMx final performance table
- CosMx per-fold metrics
- CosMx batch holdout table
- fresh promoted IMC/CODEX metric summary
- promoted CosMx/IMC/CODEX combined explainability artifact manifest
- model-faithful CosMx/IMC/CODEX IDWS/tissue rerun manifest
- CosMx TCN pipeline execution from h5ad cell typing, current `.h5py` graphs, and the all-dataset model-faithful CPS score file
- CosMx T-cell/MHC recovery summary, tests, manifest, and heatmap inputs
- operating-point metric tables from frozen predictions
- subgraph-mask coverage/overlap summaries for CosMx, IMC, and CODEX
- effect-size/CI manifests for regenerated TCN and T-cell/MHC analyses
- writeup figure-path checksum manifest

Blocked / pending:

- final manuscript image regeneration
- sparse CCA figures/tables
- final rendered IMC/CODEX Figure 6 layout audit/update

Figure restoration result:

- Raw IMC/CODEX inputs and historical graph/mask reference artifacts were found under `/banach1/joe/projects/SORBET/data`.
- Candidate IMC downstream reasoning assets were found under `/banach1/joe/omics/IMC/reasoning`.
- Fresh promoted explainability artifacts were regenerated under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`.
- IDWS-dependent figure inputs were superseded by the model-faithful all-dataset rerun under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`.
- The explainability manifest is committed at `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`.
- The latest figure input packet is staged at `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260518T054658Z` and its manifest has `132/132` generated sources.
- The primary model-faithful CPS attribution run is staged at `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001`; targeted occlusion confirms top-attribution CNEs reduce the class logit more than random or low-attribution CNEs.
- The current CosMx model-faithful CPS/TCN run tied to the all-dataset CPS score file is staged at `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001` and produced 6 promoted-IDWS TCN combinations, 1,620 IDWS signature rows, and 97 figure/table artifacts. The earlier single-dataset model-faithful TCN run produced 7 combinations and remains a cross-check.
- The earlier CNE-max CPS/TCN run remains staged at `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001` as a sensitivity/sanity-check result, not the primary set2set explainability claim.
- A CosMx T-cell/MHC recovery pass is staged at `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_activation_model_faithful_cps_20260516_001` and summarized in `docs/TCELL_ACTIVATION_RECOVERY_20260516.md`. It processed 47 graphs, 16,296 T-cell centers, 174,430 event rows, and 172 tested comparisons, with 15 BY-significant q <= 0.05 associations.
- IMC/CODEX T-cell-style association outputs are staged at `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_style_biology_imc_codex_20260517_002` and summarized in `docs/TCELL_STYLE_BIOLOGY_IMC_CODEX_20260517.md`. IMC produced 53 tested comparisons with 1 BY-significant association; CODEX produced 127 tested comparisons with 19 BY-significant associations.
- A combined CosMx/IMC/CODEX T-cell-style panel was assembled at `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png` and `.svg`.
- Most final multi-panel manuscript figure images remain to be assembled. Figure 6 still needs to be rendered from the updated results and should report IMC as supportive but variable.

## T-cell / MHC Recovery

Command surface:

- `make run-tcell-activation-recovery-smoke`
- `make run-tcell-activation-recovery`

Small tracked outputs:

- `docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv`
- `docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv`
- `docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv`
- `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_tests_20260517.csv`
- `docs/external_top_models_repro/manifests/tcell_style_biology_imc_codex_artifacts_20260517.csv`
- `docs/external_top_models_repro/manifests/tcell_style_biology_panel_artifacts_20260517.csv`

Interpretation:

- The strongest positive-label effects were CD8 T cells near HLA-B/HLA-C-expressing endothelial cells.
- The previously claimed macrophage-naive CD4+ signal is weaker under the current model-faithful recovery pass: only `CD4_Naive`/`Macrophage`/`HLA-DPB1` in graph-label 0 is BY-significant, and its median CPS shift is very small.
- The IMC/CODEX extension uses dataset-specific annotations and marker proxies. CODEX uses `ClusterName` as the per-cell type and retains `neighborhood name` / `neighborhood number final` as context metadata; IMC uses the typed CK/CD68/CD4/CD8 cutpoint file supplied under `data/IMC`.
- The manuscript draft in `/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex` has been edited to describe this as a T-cell/MHC marker-proximity association analysis, not as proof of T-cell activation or response mechanism.

## Reviewer Ablations

Status document:

- `docs/REVIEWER_ABLATION_STATUS.md`

Ready:

- source-of-truth CosMx 10 x 5 final performance
- separate SORBET batch holdout for top families
- artifact validation
- operating-point metrics from frozen predictions
- final-mask coverage/overlap summaries
- effect-size/CI manifests for regenerated TCN and T-cell/MHC analyses
- CPS p-selection sensitivity table for the legacy IDWS exponent choice
- whole-graph/no-subgraph, graph-label permutation, and readout-sensitivity smoke checks for IMC/CODEX repeat 0 split 0

Not frozen:

- marker/k/MS/sampling sensitivity with non-leaky inputs
- full 10 x 5 whole-graph/no-subgraph ablation if claimed
- full 10 x 5 graph-label permutation control if claimed
- full 10 x 5 aggregation/pooling sensitivity if claimed
- baseline batch holdout
- CODEX CITRUS full same-split baseline
- full CytoCommunity same-split baseline

Reviewer-ablation smoke summary:

- `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv`
- Whole graph/no-subgraph smoke AUROC: IMC `0.6666666667`, CODEX `0.5625`
- Graph-label permutation smoke AUROC: IMC `0.3000`, CODEX `0.3333333333`
- Readout smoke AUROC:
  - `global_mean`: IMC `0.3333333333`, CODEX `0.8125`
  - `global_max`: IMC `0.4166666667`, CODEX `0.7500`

These are feasibility checks only and should not be described as final reviewer-response effect estimates.

## Artifact Hashes

Validated or documented:

- 47 graph file SHA256s in `input_file_inventory.csv`
- fixed mask SHA256 in `mask_manifest.json`
- selected config SHA256s in `model_search_manifest.json`
- final summary SHA256 in `input_file_inventory.csv`
- Docker runtime in `docker_runtime_manifest.json`
- raw IMC/CODEX input manifest in `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`
- historical IMC/CODEX reference graph/mask checksum manifest in `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`
- regenerated IMC/CODEX graph/mask checksum manifest in `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv`
- fresh IMC/CODEX promoted-result summary in `docs/external_top_models_repro/metrics/other_datasets_summary.csv`
- promoted CosMx/IMC/CODEX explainability checksum manifest in `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`
- promoted figure packet checksum manifest in `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`
- operating-point metric summary in `docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv`
- operating-point split metrics in `docs/external_top_models_repro/metrics/operating_point_metrics_per_split_20260518.csv`
- subgraph-mask overlap summary in `docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv`
- subgraph-mask overlap per-graph table in `docs/external_top_models_repro/metrics/subgraph_mask_overlap_per_graph_20260518.csv`
- effect-size summary in `docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv`
- effect-size artifact manifest in `docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv`
- writeup figure-path manifest in `docs/external_top_models_repro/manifests/writeup_figure_paths_20260518.csv`
- all-dataset model-faithful CPS/IDWS summary in `docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv`
- all-dataset model-faithful explainability manifest in `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv`
- current CosMx model-faithful TCN summary from the all-dataset CPS root in `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv`
- current CosMx model-faithful TCN artifact manifest from the all-dataset CPS root in `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_by_dataset_artifacts_20260516.csv`
- CosMx T-cell/MHC recovery summary in `docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv`
- CosMx T-cell/MHC recovery tests in `docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv`
- CosMx T-cell/MHC recovery artifact manifest in `docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv`
- downstream pre-text status and CosMx PCA/mislabeling checksums in `docs/DOWNSTREAM_ANALYSES_PRE_TEXT_STATUS.md`
- sparse CCA CV summary in `docs/external_top_models_repro/metrics/sparse_cca_cv_summary_20260512.csv`
- sparse CCA CV artifact manifest in `docs/external_top_models_repro/manifests/sparse_cca_cv_artifacts_20260512.csv`
- blocked-analysis reference search in `docs/BLOCKED_ANALYSES_REFERENCE_SEARCH_20260512.md`
- CosMx cell-typing input manifest in `docs/external_top_models_repro/manifests/cosmx_cell_typing_inputs_20260513.csv`
- IDWS p-selection policy and sensitivity summary in `docs/IDWS_P_SELECTION_AND_TCN_SENSITIVITY_20260513.md`
- IDWS p-selection metrics in `docs/external_top_models_repro/metrics/idws_p_selection_metrics_20260513.csv`
- IDWS p cell-score distribution in `docs/external_top_models_repro/metrics/idws_p_cell_distribution_20260513.csv`
- IDWS p-selection summary in `docs/external_top_models_repro/manifests/idws_p_selection_summary_20260513.json`
- promoted TCN summary in `docs/external_top_models_repro/metrics/tcn_promoted_summary_20260513.csv`
- promoted TCN artifact manifest in `docs/external_top_models_repro/manifests/tcn_promoted_artifacts_20260513.csv`
- CPS/IDWS architecture correction in `docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`
- corrected CNE-space CPS TCN summary in `docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv`
- corrected CNE-space CPS TCN artifact manifest in `docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv`
- model-faithful CPS attribution summary in `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv`
- model-faithful CPS attribution manifest in `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv`
- model-faithful CPS/TCN summary in `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv`
- model-faithful CPS/TCN artifact manifest in `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv`

## Command Reproducibility

Available targets:

- `make validate-submission-artifacts`
- `make summarize-top-models`
- `make reproduce-top-models`
- `make inventory-all-references`
- `make validate-other-dataset-inputs`
- `make regenerate-dataset-artifacts`
- `make validate-regenerated-artifacts`
- `make run-other-datasets`
- `make run-promoted-other-datasets`
- `make run-promoted-other-datasets-smoke`
- `make run-promoted-other-datasets-full`
- `make summarize-other-datasets`
- `make summarize-promoted-other-datasets`
- `make run-promoted-explainability`
- `make run-model-faithful-explainability-smoke`
- `make run-model-faithful-explainability`
- `make validate-cell-typing-inputs`
- `make select-idws-p`
- `make run-tcn-analysis`
- `make summarize-tcn-analysis`
- `make run-tcell-activation-recovery-smoke`
- `make run-tcell-activation-recovery`
- `make run-model-faithful-cps-smoke`
- `make run-model-faithful-cps`
- `make run-tcn-analysis-model-faithful`
- `make summarize-tcn-analysis-model-faithful`
- `make run-submission-baselines-smoke`
- `make run-submission-baselines-full`
- `make summarize-submission-baselines`
- `make inventory-shared-assets`
- `make generate-paper-figures`
- `make regenerate-figures`
- `make reviewer-ablation-status`
- `make submission-audit`
- `make batch-holdout-top-models`

All run command surfaces are designed not to overwrite existing outputs. Full reproduction commands use timestamped output roots or refuse to run when the target output root already exists.

## Limitations

- The writeup/review commit still contains unresolved `***` placeholders.
- The paper protocol text and validated final top-model protocol do not currently match.
- Protocol replacement language is documented, but the manuscript itself has not been edited in this repo.
- The original model-search run depends on a dirty external repo state.
- Exact reproduction requires copied split JSONs; current seeded split regeneration does not match.
- The fixed mask was generated before fold subsetting. It appears deterministic and per graph, but it is not fold-local preprocessing.
- GPU determinism is not bitwise guaranteed because PyTorch Geometric emits `scatter_reduce_cuda` deterministic warnings.
- Batch holdout performance is lower than the official mixed-batch 10 x 5 CV scores and should not be used as the final primary metric.
- IMC/CODEX regenerated promoted-model runs are complete with dataset-specific preprocessing; they should be reported as non-dominant same-split transfer results.
- Promoted explainability outputs are regenerated and copied into an extensioned figure input packet, but final manuscript panel assembly/export remains outstanding except for the assembled T-cell-style panel.
- Sparse CCA CV and combined marker-program fits are complete for CosMx, IMC, and CODEX. The manuscript-facing selection rule now treats relaxed $\ell_0$ sCCA weights as ranked continuous weights: the primary CosMx selected set is the top 30 markers by aggregate weight norm across hops/components, and the comparison set is all remaining profiled markers. Local Moran source tables and the full same-split 10 x 5 marker-subset ROC have been regenerated under this rule, and `make qa-marker-prioritization` passes. The Local Moran pipeline was corrected to use the original pooled-null permutation behavior and sparse adjacency neighborhood sums; the corrected top-30 marker table has 124,221 significant cells total, averaging 4,141 per marker versus 1,542 for the remaining-marker average. A faithful Fig. 5/Supplementary Fig. 7 packet was exported to `/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260527T145819Z`, and `make qa-faithful-figures` passes for those two figures. The marker-subset ROC is a stress test, not a reduced-panel superiority result: full promoted model AUROC 0.8117, top-30 sCCA markers 0.7438, all remaining markers 0.8273. The IDWS correction does not change CCA inputs because CCA uses CNE embeddings and marker features.
- TCN now runs from the supplied h5ad cell-typing files, but the h5ad packet covers only 64,405 of 88,660 unique promoted CosMx embedding centers with non-unknown cell types. The old model-SE IDWS run produced zero BY-significant IDWS TCN combinations because saved set2set SEs are not safe same-space CPS anchors. The current all-dataset-score model-faithful Integrated-Gradients CPS/TCN run produced 6 promoted-IDWS combinations and 1,620 IDWS signature rows; the manuscript methods must be updated before using those panels. IMC/CODEX biological TCN analyses remain blocked because only numeric cluster pickles were found for those datasets.
- The CosMx/IMC/CODEX T-cell-style association passes are complete but should be presented as association-only. CosMx CD4 subtype calls are based on sparse marker detection in `non_normalized` counts, so the old macrophage-naive CD4+ activation language is not safe without caveats.
- Classical same-split baseline comparisons are complete for Augur/CITRUS/Space-GM where supported. CODEX CITRUS remains blocked by global hierarchical clustering at CODEX scale. CytoCommunity has passing Docker smoke results but no frozen full 10 x 5 run. Baseline batch holdout remains unresolved if needed by response claims.
- Fixed-threshold and split-descriptive operating-point metrics are generated. The `youden_test_descriptive` threshold is selected on the held-out split and must not be described as a prospective clinical decision threshold.
- `/banach1/joe/submission_ready_20260428/` is not writable by this session; active large staging is under `/banach1/shay/submission_ready_20260428/`.

## Claims Safe For The Paper

- The official final CosMx top-model benchmark is the held-out 10 x 5 result from `outputs/model_search_10x5_docker`.
- The primary promoted model is `uncertainty_heuristic_final`, selected because it is near-tied in final 10 x 5 CV and materially stronger in the separate batch holdout.
- The best final held-out mean graph AUROC remains 0.8126666667 for `subgraph_attention_final`; this is the top-CV comparator, not the promoted paper model.
- IMC and CODEX promoted transfer runs must be reported with dataset-specific normalization: IMC `z-normalize` and CODEX `to-range`.
- Promoted combined explainability artifacts are available for CosMx, IMC, and CODEX, but combined-model training metrics are reasoning-only and not held-out benchmark metrics.
- The primary CosMx TCN/explainability route for the promoted set2set model now uses model-faithful CNE attributions and attribution-weighted CNE anchors, validated by targeted occlusion and rerun through the all-dataset IDWS/tissue packet.
- The CosMx T-cell/MHC recovery pass is regenerated from current graphs, h5ad cell typing, and model-faithful CPS scores; it supports cautious proximity-association language.
- The IMC/CODEX T-cell-style biology pass is regenerated from current graphs, dataset-specific annotations, and model-faithful CPS scores; it supports cautious cross-dataset marker-proximity association language.
- Reviewer-facing F1/sensitivity/specificity/PPV/NPV tables are available as descriptive metrics from frozen predictions.
- Reviewer-facing final-mask overlap/coverage summaries are available for CosMx, IMC, and CODEX.
- Regenerated TCN and T-cell/MHC analyses have effect-size/CI manifests.
- The current writeup manuscript has 21/21 `\includegraphics` paths present and checksummed in the writeup figure-path manifest.
- Final source-of-truth runs used fixed selected configs, `--no_validation`, copied split JSONs, the fixed S100B mask, and no stochastic anchors.
- Batch holdout was run separately and should be interpreted cautiously.
- Reference storage was searched broadly under `/banach1/joe`; raw IMC/CODEX inputs and historical graph/mask references were found.
- Fresh promoted IMC/CODEX runs are complete from regenerated artifacts, but do not beat the strongest same-split baselines.
- Current same-split classical baselines are stronger than SORBET on IMC (Space-GM AUROC 0.7947222222) and CODEX (Augur AUROC 0.8373611111).

## Claims Not Safe For The Paper

- "The final AUROC is 0.8223."
- "All reviewer-requested figures are regenerated."
- "The promoted model has proven cross-batch generalization at 0.81 AUROC."
- "`subgraph_attention_final` is the promoted paper model."
- "The final top-model runs used stochastic anchors."
- "The source-of-truth run is reproducible from a clean checkout at commit `9957a92` alone."
- "Masks were generated fold-locally."
- "The promoted model dominates IMC and CODEX baselines."
- "Reviewer-requested whole-graph, permutation, marker/k/MS, edge-threshold, and readout ablations are complete."
- "The complete reviewer-required baseline suite, including CytoCommunity and batch holdout, is frozen."
- "Old split-compatible CosMx baseline outputs are submission-comparable without rerunning."
- "The recovered T-cell/MHC analysis proves causal T-cell activation or validates the old macrophage-naive CD4+ headline without caveats."

## Remaining Blockers

1. Edit manuscript/response to replace all `***`, `TODO: Insert`, figure ID, table ID, and URL placeholders.
2. Apply the protocol corrections in `docs/MANUSCRIPT_PROTOCOL_CORRECTIONS.md` to the manuscript/response.
3. Assemble remaining final multi-panel manuscript figures from the promoted figure packet, CosMx PCA/mislabeling outputs, and regenerated T-cell-style panel.
4. Regenerate Figure 6 layout from the fresh promoted outputs, explicitly showing dataset-specific preprocessing and IMC variability.
5. Either freeze or explicitly drop reviewer-requested ablations not yet source-of-truth: whole graph, permutation, marker choice, k/MS/sampling density, aggregation/readout, edge-threshold sensitivity, and baseline batch holdout.
6. Add CODEX CITRUS/CytoCommunity full runs only if the response requires those claims; otherwise explicitly scope baseline claims to the completed same-split classical baselines.
