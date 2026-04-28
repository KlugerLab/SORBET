# Submission Ready Audit Report

Generated: 2026-04-28 UTC

## Overall Status

Not fully submission-ready yet.

The core CosMx top-model reproducibility packet is frozen and validated. The promoted model is now `uncertainty_heuristic_final`. The writeup/review commit is inspected, exact reviewer/figure requirements are mapped, shared storage has been inventoried, and protocol corrections are documented.

The repo is still not fully submission-ready because manuscript-response placeholders remain, final figure/downstream assets are not regenerated, fresh IMC/CODEX promoted-model runs are blocked by the lack of a writable large staging root, and several reviewer-requested ablations are not frozen.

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

Fresh promoted-architecture runs are blocked because regenerated graph/mask artifacts have not yet been produced from raw data.

Shared-storage inventory:

- `docs/SHARED_STORAGE_ASSET_INVENTORY.md`
- scanned roots: `/banach1/joe/share`, `/banach1/joe/projects/SORBET`, `/banach1/joe/SORBET_raw`, `/banach1/joe/omics/IMC/reasoning`, and historical reimplementation roots.
- result: raw IMC/CODEX inputs and historical graph/mask reference artifacts were found and validated; candidate IMC reasoning assets were found; manuscript-ready final figure set was not found.

Validated input/reference manifests:

- `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`
- `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`

Current execution blocker:

- `/banach1/joe/submission_ready_20260428/` is not writable by this session.
- local `/home/shay/SORBET` and `/tmp` have about 15 MB free, so regenerated graph/mask/training artifacts cannot safely be staged locally.

Existing inherited results:

| Dataset | Model/output dir | Splits | Mean AUROC | Mean PR-AUC | Status |
|---|---|---:|---:|---:|---|
| IMC | `pdcd1_variant_soft_labels_fixed` | 50 | 0.3516666667 | 0.4383888889 | inherited, not final |
| IMC | `pdcd1_variant_uncertainty_heuristic_fixed` | 50 | 0.3516666667 | 0.4383888889 | inherited, not final |
| CODEX | `pdcd1_variant_soft_labels_fixed` | 50 | 0.7659722222 | 0.7997817460 | inherited context |
| CODEX | `pdcd1_variant_uncertainty_heuristic_fixed` | 50 | 0.7659722222 | 0.7997817460 | inherited context |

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
- inherited IMC/CODEX metric summary

Blocked:

- final manuscript image regeneration
- embeddings/CPS/IDWS plots
- cell/subgraph visualization
- mislabeling/PCA figure
- T-cell analysis figure
- sparse CCA figures/tables
- TCN figures/tables
- IMC/CODEX promoted-architecture Figure 6 update

Figure restoration result:

- Raw IMC/CODEX inputs and historical graph/mask reference artifacts were found under `/banach1/joe/projects/SORBET/data`.
- Candidate IMC downstream reasoning assets were found under `/banach1/joe/omics/IMC/reasoning`.
- No figures were regenerated in this pass because regenerated promoted-model artifacts require a writable large staging root.

## Reviewer Ablations

Status document:

- `docs/REVIEWER_ABLATION_STATUS.md`

Ready:

- source-of-truth CosMx 10 x 5 final performance
- separate SORBET batch holdout for top families
- artifact validation

Not frozen:

- whole-graph/no-subgraph ablation
- label permutation control
- marker/k/MS/sampling sensitivity with non-leaky inputs
- aggregation/pooling sensitivity as a response-ready ablation
- baseline batch holdout
- effect sizes/confidence intervals
- operating-point metrics beyond available PR-AUC/Brier/ECE summaries

## Artifact Hashes

Validated or documented:

- 47 graph file SHA256s in `input_file_inventory.csv`
- fixed mask SHA256 in `mask_manifest.json`
- selected config SHA256s in `model_search_manifest.json`
- final summary SHA256 in `input_file_inventory.csv`
- Docker runtime in `docker_runtime_manifest.json`
- raw IMC/CODEX input manifest in `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`
- historical IMC/CODEX reference graph/mask checksum manifest in `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`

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
- IMC/CODEX raw inputs and historical reference graph/mask artifacts are available under `/banach1/joe`, but they have not yet been regenerated by this checkout for promoted-model runs.
- `/banach1/joe/submission_ready_20260428/` is not writable by this session, and local disk space is nearly exhausted, so regenerated artifacts could not be staged.

## Claims Safe For The Paper

- The official final CosMx top-model benchmark is the held-out 10 x 5 result from `outputs/model_search_10x5_docker`.
- The primary promoted model is `uncertainty_heuristic_final`, selected because it is near-tied in final 10 x 5 CV and materially stronger in the separate batch holdout.
- The best final held-out mean graph AUROC remains 0.8126666667 for `subgraph_attention_final`; this is the top-CV comparator, not the promoted paper model.
- Final source-of-truth runs used fixed selected configs, `--no_validation`, copied split JSONs, the fixed S100B mask, and no stochastic anchors.
- Batch holdout was run separately and should be interpreted cautiously.
- Reference storage was searched broadly under `/banach1/joe`; raw IMC/CODEX inputs and historical graph/mask references were found, but final regenerated promoted-model outputs and full manuscript figure artifacts remain pending.

## Claims Not Safe For The Paper

- "The final AUROC is 0.8223."
- "All reviewer-requested figures are regenerated."
- "The promoted model has proven cross-batch generalization at 0.81 AUROC."
- "`subgraph_attention_final` is the promoted paper model."
- "The final top-model runs used stochastic anchors."
- "The source-of-truth run is reproducible from a clean checkout at commit `9957a92` alone."
- "Masks were generated fold-locally."
- "IMC/CODEX promoted-architecture reruns are complete."
- "Reviewer-requested whole-graph, permutation, sensitivity, and CI/effect-size ablations are complete."

## Remaining Blockers

1. Edit manuscript/response to replace all `***`, `TODO: Insert`, figure ID, table ID, and URL placeholders.
2. Apply the protocol corrections in `docs/MANUSCRIPT_PROTOCOL_CORRECTIONS.md` to the manuscript/response.
3. Restore/regenerate final manuscript figure inputs and image assets.
4. Provide a writable large staging root, regenerate IMC/CODEX graph files and masks from raw data, then run smoke and full promoted-architecture evaluations.
5. Freeze reviewer-requested ablations not yet source-of-truth: whole graph, permutation, marker choice, k/MS/sampling density, aggregation, baseline batch holdout, effect sizes/CIs.
