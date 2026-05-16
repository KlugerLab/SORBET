# Submission Requirements

Generated: 2026-04-28 UTC

## Source Inspected

Primary requested writeup/review source:

- `https://github.com/jmcunnin/SORBET_writeup/commit/a9c58c81ad313c19823fb4b3453f4edfb972e817`

Access result:

- Commit inspected through authenticated GitHub CLI/API.
- Commit SHA: `a9c58c81ad313c19823fb4b3453f4edfb972e817`
- Commit date: `2026-03-31T21:10:49Z`
- Commit message: `changes due to new revision.`
- Full clone was blocked by a full local filesystem; raw source files were downloaded and inspected through GitHub API.

Writeup files inspected:

- `Wrteup/sn-article.tex`
- `reviews/nature_communications/round_1/README.md`
- `reviews/nature_communications/round_1/TODO.md`
- `reviews/nature_communications/round_1/preamble.tex`
- `reviews/nature_communications/round_1/reviews.tex`

Important source-status caveat:

- The response letter and manuscript at this exact commit still contain many `***` placeholders for metrics, figure IDs, data links, and supplemental table IDs.
- The manuscript text describes stochastic S100B-weighted anchors and 10 subgraphs per slide per epoch, while the validated 0.8+ source-of-truth final runs used a fixed mask, no `--stochastic_anchors`, copied split JSONs, and `--no_validation`.
- Therefore this repo can validate the external top-model packet, but the paper/reviewer response must be edited before submission to align claims with the validated protocol.

## Required Deliverables Checklist

| Deliverable | Status | Evidence / output |
|---|---|---|
| Freeze source-of-truth top-model experiment | Done | `docs/SOURCE_OF_TRUTH_MODEL_SEARCH_10X5_DOCKER.md` |
| Validate graph files, fixed mask, splits, configs, raw metrics, and final AUROCs | Done | `scripts/validate_submission_artifacts.py`, `make validate-submission-artifacts` |
| Preserve official final 10 x 5 held-out graph AUROCs | Done | `docs/external_top_models_repro/metrics/final_summary.csv` |
| Prevent validation/rescore AUROC from being reported as final | Done | `docs/LEAKAGE_AND_PROTOCOL_AUDIT.md` |
| Add non-overwriting reproducibility command surface | Done | `Makefile`, `scripts/submission_command_surface.py` |
| Inventory `outputs/` before deletion | Done | `docs/OUTPUTS_CLEANUP_PLAN.md` |
| Run batch holdout as separate robustness analysis | Done | `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` |
| Map exact reviewer concerns and response commitments | Done with blockers | This file; source contains unresolved placeholders |
| Decide promoted model policy | Done | `docs/MODEL_PROMOTION_DECISION.md` |
| Inventory IMC/CODEX data and plan runs | Done | `docs/OTHER_DATASETS_RUN_PLAN.md`; raw inputs found under `/banach1/joe/projects/SORBET/data` |
| Inventory reference storage for missing inputs/assets | Done | `docs/SHARED_STORAGE_ASSET_INVENTORY.md`; broader `/banach1/joe` scan complete |
| Define regeneration-first artifact policy | Done | `docs/ARTIFACT_STORAGE_POLICY.md` |
| Add IMC/CODEX regeneration and command surface | Done | `make regenerate-dataset-artifacts`, `make run-promoted-other-datasets-smoke`, `make run-promoted-other-datasets-full`; Docker dry-runs plus executable runner |
| Regenerate IMC/CODEX graph and mask artifacts | Done | `/banach1/shay/submission_ready_20260428/regenerated`; `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv` |
| Run fresh promoted-architecture IMC/CODEX evaluations | Done with mixed results | `docs/OTHER_DATASETS_RESULTS.md`, `docs/external_top_models_repro/metrics/other_datasets_summary.csv`; both supportive under dataset-specific normalization, with IMC more variable |
| Summarize existing IMC/CODEX outputs | Done | Fresh promoted summary is current; inherited outputs remain context only |
| Validate raw/reference IMC/CODEX inputs | Done | `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`, `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv` |
| Regenerate promoted explainability artifacts | Done with assembly remaining | `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`; model-faithful IDWS/tissue rerun in `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv`; CosMx/IMC/CODEX embeddings, IDWS/CPS, and per-graph plots regenerated |
| Document figure/table deliverable status by manuscript ID | Done with blockers | `docs/FIGURE_DELIVERABLES_STATUS.md` |
| Document manuscript protocol corrections | Done | `docs/MANUSCRIPT_PROTOCOL_CORRECTIONS.md` |
| Resolve promoted CPS/TCN anchor-space mismatch | Done with manuscript text update required | `docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`; all-dataset model-faithful Integrated-Gradients CPS/IDWS rerun complete; current CosMx TCN from the all-dataset CPS score file generated 6 promoted-IDWS combinations and 1,620 IDWS signature rows; CNE-max retained as sensitivity/sanity check |
| Recover T-cell/MHC downstream analysis | Done for CosMx with wording caveat | `docs/TCELL_ACTIVATION_RECOVERY_20260516.md`; `scripts/run_tcell_activation_recovery.py`; 47 graphs, 16,296 T-cell centers, 174,430 event rows, 172 tested comparisons, 15 BY-significant q <= 0.05 associations |
| Inventory reviewer-requested ablation status | Done with blockers | `docs/REVIEWER_ABLATION_STATUS.md` |
| Final submission audit | Done with blockers | `docs/SUBMISSION_READY_AUDIT_REPORT.md` |
| End-to-end regeneration of all manuscript figures | Blocked | Required source assets and figure inputs absent from this repo |
| Fresh promoted-architecture IMC/CODEX runs | Done with mixed results | IMC AUROC 0.7175000000; CODEX AUROC 0.7298611111; see `docs/OTHER_DATASETS_RESULTS.md` |
| Same-split baseline audit and runs | Partial | Old CosMx baseline outputs match official splits but are now reference-only under the current known-version policy. Fresh same-split IMC CITRUS is complete. CosMx reruns and IMC/CODEX remaining baselines remain. See `docs/BASELINE_SAME_SPLITS_RESULTS.md`. |

## Reviewer Requirement Matrix

| ID | Reviewer concern / promised analysis | Required deliverable | Current repo status |
|---|---|---|---|
| R1.1 | Justify subgraph extraction as data augmentation with randomness/diversity and empirical evidence. | Whole-graph/no-augmentation ablation, permutation control, manuscript text. | Partial. Top-model packet validates fixed-mask subgraph models; no whole-graph ablation packet is frozen. Writeup response still has `***` AUROCs and figure ID. |
| R1.2 | Quantify overlap/oversampling of subgraphs. | Subgraph overlap or cell sampling frequency summary. | Partial. Fixed mask manifest gives 47 graphs and 430 subgraphs; no reviewer-ready overlap/sampling frequency figure is frozen. |
| R1.3 | Clarify multiple-testing correction for CT-distance pairs. | TCN method text and figure captions with adjusted p-values. | Partial. Manuscript states Benjamini-Hochberg for TCN marker aggregation and Benjamini-Yekutieli in figure captions; consistency needs review. |
| R1.4 | Fix ROC/AUROC terminology. | Text edits using receiver operating characteristic curve and AUROC scalar language. | Partial. Validated docs use AUROC correctly; manuscript still includes at least one caption saying `Receiver-Operator Characteristic`. |
| R1.5 | Add micro/macro F1 and broader metrics. | Supplementary metric tables with AUROC, PR-AUC, F1, Brier/ECE or calibration. | Partial. CosMx and fresh IMC/CODEX summaries include AUROC, PR-AUC, Brier, ECE where raw scores exist; F1/operating-point metrics not yet frozen. |
| R1.6 | Quantify tissue heterogeneity and relate to predictions. | Heterogeneity metric/table/figure. | Not started in frozen packet. Response contains `See ***`. |
| R1.7 | Batch CosMx comparison and baseline drops. | Batch holdout for SORBET and baselines. | Partial. SORBET batch holdout complete; baseline batch-holdout comparison not frozen. |
| R1.8 | Remove inline comments/placeholders and finish edits. | Clean manuscript/response. | Blocked. The inspected commit still contains multiple `***` and `TODO: Insert` placeholders. |
| R1.9 | Cite datasets and code properly. | Data/code availability with persistent links. | Partial. Response contains data URL placeholder `***`; repo has reproducibility packet but no permanent data link. |
| R1.M1 | Justify k-hop/minimum-size parameters by biology or sensitivity. | Sensitivity over radius and sampling/subgraph count. | Partial. Local docs mention old/canonical risks; no final frozen sensitivity table is ready. |
| R1.M2-R1.M7 | Typographical, panel, colorbar, legend and formatting fixes. | Clean figure captions, Fig. 1 panel lettering, error bar/colorbar definitions. | Partial. Figure manifest exists; manuscript assets not regenerated here. |
| R1.C | Code availability and exact reproducibility. | Data/splits/configs/runtime, one-command or command surfaces. | Partial. Top-model command surface and validator are ready; full reproduce-all and trained weights are not packaged. |
| R2.1 | Tone down novelty or broaden related work. | Revised introduction/discussion. | Manuscript text revised, but final editorial review still needed. |
| R2.2 | Methodology: graph thresholds, GAT/GIN/model choices, marker choice, k/MS, aggregation, calibration, cell typing, annotation details. | Hyperparameter/sensitivity tables, cell typing table, annotation methods. | Partial. Top-model configs are frozen; broader sensitivity/cell typing/annotation tables not frozen. |
| R2.3 | External validation, batch/site generalization, label permutation. | Batch holdout, confounding checks, permutation controls. | Partial. Batch holdout done separately; permutation and baseline batch comparisons are not frozen. |
| R2.4 | Add PR-AUC, sensitivity/specificity, PPV/NPV, calibration, CIs. | Metric tables and calibration plots. | Partial. PR-AUC/Brier/ECE summaries exist for available raw scores; CIs and operating-point metrics are not frozen. |
| R2.5 | Systematic ablation of subgraph parameters, edge thresholds, CPS exponent, aggregation, label noise. | Sensitivity/ablation figures and tables. | Partial/blocked. Some older outputs exist; not source-of-truth and not mapped to final figures. |
| R2.6 | Consolidated reproducibility appendix/table. | Seeds, software versions, exact configs, preprocessing/QC, run scripts. | Partial. CosMx source-of-truth packet has runtime/config/split details; IMC/CODEX raw/reference/regenerated manifests and fresh promoted runs are ready, but figure/downstream artifacts remain incomplete. |
| R2.7 | Baseline parity and additional baselines. | Baseline configs/results and fair-comparison explanation. | Partial. Only current known-version IMC CITRUS is complete. Old CosMx baselines are split-compatible reference only; CosMx reruns and remaining IMC/CODEX baselines require full scheduled runs. |
| R2.8 | Effect sizes and CIs with multiple-testing family definitions. | TCN/CPS statistical tables. | Partial. Current model-faithful CPS/TCN run generated marker signatures with BY q-values, Cliff's delta, and CIs. The CosMx T-cell/MHC recovery pass also reports BY q-values, Cliff's delta, and bootstrap median-difference CIs. Sparse CCA and broader effect-size tables remain incomplete. |
| R2.9 | Figures/tables: colorbars, CPS exponent p, sCCA annotations/ranked lists, Fig. 1 lettering. | Regenerated figure set and supplemental ranked lists. | Partial. Model-faithful CPS/TCN p=3 artifacts now exist and figure-packet sources are complete; final multi-panel assembly, sCCA ranked lists, and Fig. 1 lettering remain blocked/pending. |
| R2.10 | Language/terminology/reorder methods/study design diagram/dataset summary table. | Edited manuscript, study design supplement, per-dataset summary table. | Partial. Per-dataset summary table exists in manuscript source and this repo has other-dataset summaries; study design figure not found. |
| R2.11 | Minor suggestions: abstract, intro, methods defaults, results metrics, limitations, conclusion, references. | Edited manuscript and final limitation text. | Partial. This repo documents safe/unsafe claims; manuscript still needs final replacement of placeholders. |
| R2.Code | Reproducibility from GitHub repo: datasets/weights, one-command experiments, releases/tags/CI. | Public data/weights, scripts, release tag, tests. | Partial. Command surfaces exist; no trained weights or release/CI changes made in this pass. |
| R3.1 | Add CosMx method details, panel/RNA/protein info. | Dataset/method text and panel table. | Partial. Manuscript text includes 960 transcripts and 4 protein markers; panel table not validated here. |
| R3.2 | Add complete clinical data and address imbalance/current-care relevance. | Clinical summary table and caveat language. | Partial. Manuscript has melanoma demographic/clinical table; source data not independently validated here. |
| R3.3 | Address S100B marker-dependence and dedifferentiated melanoma concern. | Marker sensitivity analysis and limitation text. | Partial. Response promises marker comparisons; final numbers/figure IDs remain placeholders. |

## Manuscript Figure/Table Requirements

See `docs/FIGURE_DELIVERABLES_STATUS.md` for the exact manuscript image list from `Wrteup/sn-article.tex`. Required top-level artifacts include:

- Main Figure 1: `images/fig.1.overview_perf.png`
- Main Figure 3: `images/fig.3.tissue_prioritization.png`
- Main Figure 4: `images/fig.4.tcn_analysis.png`
- Main Figure 5: `images/fig.5.marker_prioritization.png`
- Main Figure 6: `images/fig.6.additional_datasets.png`
- Supplementary figures for batch holdout, CosMx/IMC/CODEX tissue plots, cell/subgraph embeddings, marker programs, T-cell analysis, PCA/mislabeling, CosMx QC, TCN patterns, CT significance, TCN marker heatmaps, and top marker violins.
- Supplementary tables for melanoma characteristics, dataset summary, model search spaces, hyperparameters, and marker/signature tables.

## Claims Safe For The Paper Today

- The official final CosMx benchmark is the held-out `10 repeats x 5 folds` run in `outputs/model_search_10x5_docker`.
- Final top-model graph AUROCs are:
  - `subgraph_attention_final`: 0.8126666667
  - `uncertainty_heuristic_final`: 0.8116666667
  - `dispersion_shrinkage_final`: 0.77125
- The primary promoted model is `uncertainty_heuristic_final`, chosen because it is near-tied in final 10 x 5 CV and materially stronger in the separate batch holdout.
- Fresh promoted IMC/CODEX runs are complete from regenerated artifacts with dataset-specific preprocessing: IMC AUROC 0.7175000000 and CODEX AUROC 0.7298611111.
- Promoted combined-model embeddings, model-faithful IDWS/CPS plots, per-graph plots, CosMx model-faithful CPS/TCN artifacts, and CosMx PCA/mislabeling inputs are regenerated; final multi-panel manuscript figure panels are not assembled.
- CosMx T-cell/MHC recovery outputs are regenerated from current graphs, h5ad cell typing, and model-faithful CPS scores, but they support association-only language.
- The `0.8223` value is validation/rescore evidence, not the final held-out benchmark.
- Batch holdout is separate robustness evidence and does not replace the official 10 x 5 final metric.
- The current top 10 x 5 model is `subgraph_attention_final`; it should be disclosed as the top-CV comparator, not promoted silently over the robustness choice.

## Claims Not Safe For The Paper Today

- Do not claim the final model used stochastic anchors unless the final source-of-truth experiment is changed or rerun.
- Do not report `0.8223` as final held-out performance.
- Do not claim all reviewer-requested figures were regenerated.
- Do not claim proven 0.81 AUROC cross-batch generalization.
- Do not claim uniformly strong cross-dataset generalization without reporting dispersion/calibration; IMC is more variable than CODEX under the direct promoted architecture.
- Do not claim final multi-panel manuscript figure panels have been assembled from the regenerated explainability outputs.
- Do not claim historical IMC/CODEX reference graphs/masks are regenerated submission artifacts.
- Do not claim masks were generated fold-locally.
- Do not claim `subgraph_attention_final` is the promoted paper model under the 2026-04-28.v2 decision.
- Do not claim the recovered T-cell/MHC analysis proves causal activation or preserves the old macrophage-naive CD4+ headline without caveats.

## Minimum Submission Gate

Before submission, all of the following must be true:

- `make validate-submission-artifacts` passes on the target submission machine.
- The manuscript and response letter replace all metric, figure ID, table ID, and URL placeholders.
- The paper text reports only final held-out 10 x 5 metrics as final CosMx performance.
- Batch holdout is clearly labeled as a separate robustness result.
- `docs/FIGURE_DELIVERABLES_STATUS.md` has no blocker for every figure/table required by the writeup commit.
- IMC/CODEX claims are either backed by fresh promoted-architecture runs or explicitly described as inherited/previous-protocol/reference results.
