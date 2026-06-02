# Reviewer Ablation Status

Generated: 2026-05-18 UTC

## Scope

This document inventories reviewer-requested ablations and sensitivity analyses across local `outputs/` and `/banach1/joe`. It does not promote historical runs to paper-ready status unless they are regenerated or frozen, validated, and aligned with the source-of-truth protocol.

Primary promoted model:

- `uncertainty_heuristic_final`

Source-of-truth benchmark:

- `outputs/model_search_10x5_docker`

## Status Matrix

| Reviewer-requested analysis | Evidence found | Current status | Paper-safe use |
|---|---|---|---|
| Whole graph / no-subgraph ablation | Whole-graph mask generator added and IMC/CODEX repeat-0 split-0 smoke completed under `/banach1/shay/submission_ready_20260428/reviewer_ablation_runs/promoted_uncertainty_heuristic_ablation_20260518_001_whole_graph_smoke`; summary: `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv` | Smoke complete; full 10 x 5 not frozen | Safe only as a smoke feasibility/control result. Do not use as a final reviewer-response ablation until full protocol is run |
| Label permutation control | `run_baseline_export_perf.py --permute_labels graph` added; IMC/CODEX repeat-0 split-0 smoke completed under `/banach1/shay/submission_ready_20260428/reviewer_ablation_runs/promoted_uncertainty_heuristic_ablation_20260518_001_permuted_labels_smoke` | Smoke complete; full 10 x 5 not frozen | Safe only to state the null-control command path works. Do not report as final permutation ablation until full protocol is run |
| Marker sensitivity | Candidate local roots: `outputs/compare_marker_sets`, `outputs/pdcd1_variants_experiment`; some logs mention leaky marker sets | Historical/candidate only | Do not use without re-audit and leakage screen |
| k / minimum-size / sampling density sensitivity | Candidate generation support in `scripts/0_1_preprocess_subgraph_extraction.py`; response text promises sweeps; no frozen final table found | Not frozen | Do not report final claims |
| Aggregation / pooling sensitivity | Fixed-config pooling override now works for `global_mean` and `global_max`; IMC/CODEX repeat-0 split-0 smokes completed under the reviewer-ablation root and summarized in `reviewer_ablation_summary_20260518.csv` | Smoke complete; full 10 x 5 not frozen | Safe only as smoke sensitivity. Do not use split-0 results as response-ready effect estimates |
| Baseline 10 x 5 comparison | Current known-version Augur/CITRUS/Space-GM same-split summaries are complete where supported in `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`; CODEX CITRUS smoke was attempted and blocked in global Ward clustering; CytoCommunity smoke passes in Docker for IMC/CODEX but full 10 x 5 is not frozen | Complete for scoped methods; missing baselines formally blocked | Paper-safe for Augur/CITRUS/Space-GM where rows exist. Do not claim CODEX CITRUS or CytoCommunity full results unless a long batch run is completed |
| Baseline batch holdout | SORBET batch holdout exists; no baseline batch-holdout packet found | Absent for baselines | Do not claim SORBET retains baseline advantage in batch holdout |
| Effect sizes and confidence intervals | `make collect-effect-size-artifacts` collects regenerated TCN marker effect sizes and T-cell/MHC association effect-size/CI tables into `docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv` and `docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv` | Complete for regenerated TCN and T-cell/MHC analyses; not global for every historical panel | Safe for TCN marker signatures and T-cell/MHC association tables. Do not imply every figure/table has effect sizes unless listed in the manifest |
| Calibration / PR-AUC / operating-point metrics | `make summarize-operating-point-metrics` generated AUROC, PR-AUC, Brier, ECE, F1, sensitivity, specificity, PPV, and NPV from frozen SORBET/baseline predictions | Complete for frozen prediction rows | Safe as descriptive split-level operating metrics. The `youden_test_descriptive` threshold is chosen on the held-out split and must not be described as deployment-tuned |
| Subgraph overlap / sampling frequency | `make summarize-subgraph-overlap` generated mask coverage and overlap summaries for CosMx, IMC, and CODEX | Complete for final fixed masks | Safe for mask coverage/overlap description; not a performance ablation by itself |
| IMC/CODEX promoted-model robustness | Regenerated artifacts and fresh promoted runs complete under `/banach1/shay/submission_ready_20260428/` | Complete with mixed result | Both support transfer under dataset-specific normalization; IMC is more variable and calibration-limited |
| Promoted explainability artifacts | CosMx/IMC/CODEX combined embeddings, IDWS/CPS, per-graph plots, and CosMx PCA/mislabeling outputs regenerated under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001` | Complete for scoped downstream inputs; final manuscript panels not assembled | Use as regenerated figure inputs, not as held-out performance evidence |
| Sparse CCA, TCN, and T-cell downstream analyses | TCN is now regenerated with model-faithful CPS and non-overwriting wrappers; sparse CCA CV/combined fits, rank-thresholded marker programs, Local Moran source tables, and same-split marker-subset ROC are complete; CosMx/IMC/CODEX T-cell-style association panels are regenerated; effect-size manifests are now collected | TCN complete, sparse CCA complete but claim constrained, T-cell complete as association-only | TCN and T-cell panels can be used with updated methods/text; sparse CCA can be used as marker ranking/interpretability, but the selected top-30 marker panel must not be claimed to outperform the remaining-marker panel; do not claim T-cell panels prove causal activation |

## Reviewer Metrics Added 2026-05-18

New small, committed summaries:

- Operating-point metrics: `docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv`
- Split-level operating metrics: `docs/external_top_models_repro/metrics/operating_point_metrics_per_split_20260518.csv`
- Subgraph-mask overlap summary: `docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv`
- Subgraph-mask overlap per graph: `docs/external_top_models_repro/metrics/subgraph_mask_overlap_per_graph_20260518.csv`
- Effect-size/CI summary: `docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv`
- Effect-size artifact manifest: `docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv`
- Writeup figure-path manifest: `docs/external_top_models_repro/manifests/writeup_figure_paths_20260518.csv`
- Reviewer-ablation smoke summary: `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv`
- Whole-graph mask manifests:
  - `docs/external_top_models_repro/manifests/reviewer_ablation_whole_graph_imc_20260518.csv`
  - `docs/external_top_models_repro/manifests/reviewer_ablation_whole_graph_codex_20260518.csv`

Important interpretation:

- The fixed `0.5` operating threshold is reported as a transparent descriptive cutoff. Some baselines have undefined NPV under this cutoff because they predicted no negatives on those splits.
- The `youden_test_descriptive` rows optimize the threshold on the same held-out split; these rows are useful for reviewer sensitivity tables but are not a prospective clinical operating point.
- The mask-overlap table summarizes final masks and supports the subgraph-overlap/sampling-frequency response. It is not evidence that a different overlap policy improves performance.

## Reviewer Ablation Smoke Runs Added 2026-05-18

These are repeat-0 split-0 smoke checks on the regenerated IMC/CODEX artifacts and promoted `uncertainty_heuristic_final` config. They validate the command paths and expose obvious failures before full 10 x 5 jobs; they are not final reviewer-response effect estimates.

| Ablation | IMC AUROC | CODEX AUROC | Status |
|---|---:|---:|---|
| Whole graph / no subgraph | 0.6666666667 | 0.5625 | Smoke passed |
| Graph-label permutation | 0.3000 | 0.3333333333 | Smoke passed; null-like |
| Readout override: `global_mean` | 0.3333333333 | 0.8125 | Smoke passed; split-level only |
| Readout override: `global_max` | 0.4166666667 | 0.7500 | Smoke passed; split-level only |

Command surface:

- `make create-reviewer-ablation-masks`
- `make run-reviewer-ablation-whole-graph-smoke`
- `make run-reviewer-ablation-permutation-smoke`
- `make run-reviewer-ablation-readout-mean-smoke`
- `make run-reviewer-ablation-readout-max-smoke`
- `make summarize-reviewer-ablations`

Full-run decision:

- If these ablations remain in the response, run the full same-split 10 x 5 protocol for at least whole graph/no-subgraph, graph-label permutation, and readout sensitivity.
- The split-0 CODEX readout results are not stable evidence by themselves and should not drive model choice.

## Missing Baseline Attempts 2026-05-18

CODEX CITRUS:

- Dry-run command: `make run-submission-baselines-smoke BASELINE_DATASETS="codex" BASELINE_METHODS="citrus cytocommunity"`
- Executed smoke command: `make run-submission-baselines-smoke BASELINE_DATASETS="codex" BASELINE_METHODS="citrus cytocommunity" EXECUTE=1 RESUME=1`
- Outcome: terminated manually after the CITRUS runner remained in global Ward hierarchical clustering and produced no split-level `citrus` result.
- Reason: current CITRUS implementation computes a dense global hierarchical clustering before split-level training; this is not a practical smoke path for CODEX-scale cell counts.
- Paper-safe decision: do not claim CODEX CITRUS unless a deliberate sampled-CITRUS variant is defined, documented, and run on the same splits.

CytoCommunity:

- Local Python smoke failed because the non-Docker environment lacks `torch`.
- Docker smoke command passed: `make run-submission-baselines-smoke BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS="imc codex" BASELINE_METHODS="cytocommunity" EXECUTE=1 RESUME=1`
- Output root: `/banach1/shay/submission_ready_20260428/baseline_runs/submission_baselines_same_splits_20260429_001_smoke`
- Status: one smoke split exists for IMC and CODEX.
- Full-run decision: not frozen. CODEX smoke timing was about 27 seconds for two epochs on one split, implying a 100-epoch 50-split run is a long batch job, not a quick submission-finalization command.

## Local Candidate Roots

Candidate evidence exists locally but is not automatically paper-ready:

- `outputs/baselines_vs_sorbet`
- `outputs/baselines_vs_sorbet_joe_cytocommunity`
- `outputs/compare_marker_sets`
- `outputs/diff_hpo_vs_fixed`
- `outputs/hpo_vs_fixed`
- `outputs/learned_aggregators_full`
- `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`
- `outputs/pdcd1_variants_experiment`
- `outputs/spanorm_variations`

Current known-version baseline status is now documented in:

- `docs/BASELINE_SAME_SPLITS_RUN_PLAN.md`
- `docs/BASELINE_SAME_SPLITS_RESULTS.md`
- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`

Known caveats:

- Some marker-set outputs are explicitly leaky or exploratory by naming and must not be reused without audit.
- Several roots contain logs/splits but no committed summary manifest.
- These roots were not validated against the final promoted-model protocol in this pass, except for the fresh IMC/CODEX promoted run documented separately.

## Shared-Storage Candidate Roots

Shared/reference storage contains previous learning outputs and raw/reference inputs:

- `/banach1/joe/share/outputs/CosMx/learning`
- `/banach1/joe/share/outputs/IMC/learning`
- `/banach1/joe/share/outputs/CODEX/learning`
- `/banach1/joe/projects/SORBET/data/IMC/raw_data`
- `/banach1/joe/projects/SORBET/data/CODEX/raw_data`
- `/banach1/joe/projects/SORBET/data/IMC/graphs`
- `/banach1/joe/projects/SORBET/data/CODEX/graphs`

Shared/reference storage did not provide regenerated submission-ready:

- baseline batch-holdout packets
- reviewer-ready ablation summary tables
- complete manuscript figure image set

Regenerated promoted IMC/CODEX graph, mask, and run artifacts were produced by this checkout under `/banach1/shay/submission_ready_20260428/`, not copied from shared/reference storage.

## Commands To Prepare Before Launching Large Jobs

No additional full reviewer ablation jobs were launched in this pass beyond the promoted IMC/CODEX transfer run, same-split classical baselines, CosMx PCA/mislabeling, model-faithful CPS/TCN, and the reviewer-ablation smoke checks listed above. Before launching any remaining full ablation job, confirm the smoke path and output root.

Candidate command surfaces/scripts to audit:

```bash
python scripts/run_hpo_vs_fixed_experiment.py --help
python scripts/run_spanorm_variations_experiment.py --help
python scripts/run_pdcd1_variants_experiment.py --help
python scripts/run_learned_aggregators_experiment.py --help
python scripts/run_baselines_vs_sorbet_all_datasets.py --help
python scripts/1_2_fit_permuted_model.py --help
```

Minimum smoke requirements:

- use copied source-of-truth split JSONs when testing CosMx final claims
- use the promoted `uncertainty_heuristic_final` selected config where applicable
- confirm no validation/rescore metric is used as final
- write to a new timestamped output root
- write outside the repo on a writable large filesystem
- summarize one split before scaling to 10 x 5

## Reviewer-Ready Conclusion

Only the following robustness items are currently ready:

- source-of-truth CosMx 10 x 5 final performance
- separate SORBET batch holdout for the three top families
- top-model artifact validation
- fresh promoted IMC/CODEX transfer results, with both supportive under dataset-specific preprocessing and IMC more variable
- promoted CosMx/IMC/CODEX explainability artifacts for embeddings, IDWS/CPS, and per-graph visualization
- CosMx PCA/mislabeling figure inputs generated from the promoted reasoning packet
- model-faithful CPS/TCN artifacts generated from the promoted set2set model, with targeted occlusion validation
- CosMx/IMC/CODEX T-cell-style CPS association tables, heatmaps, and combined panel, with association-only interpretation
- current same-split Augur/CITRUS/Space-GM baseline summaries where supported
- reviewer-ablation smoke command paths for whole-graph, graph-label permutation, and readout sensitivity

The following remain blockers for response-ready claims:

- full 10 x 5 whole-graph ablation if claimed
- full 10 x 5 label permutation control if claimed
- marker/k/MS/sampling sensitivity with non-leaky inputs if claimed
- full 10 x 5 aggregation/readout sensitivity if claimed
- baseline batch holdout
- CODEX CITRUS and full CytoCommunity same-split baseline claims
- effect sizes/CIs outside the regenerated TCN and T-cell/MHC manifests

## 2026-05-20 Full Sensitivity Relaunch

The full sensitivity block was relaunched in a durable tmux session:

- Session: `sorbet_sensitivity_20260520`
- Log: `/banach1/shay/submission_ready_20260428/logs/reviewer_ablation_sensitivity_full_20260520.log`
- Root: `/banach1/shay/submission_ready_20260428/reviewer_ablation_runs/promoted_uncertainty_heuristic_ablation_20260518_002`
- Mode: `EXECUTE=1 RESUME=1`

The main runtime risk is CODEX `k=5`: the regenerated mask contains 3,422
subgraphs, much larger than the other CODEX sensitivity masks. This condition is
best interpreted as a dense low-k stress test. It is required only if the final
response keeps a complete marker/k/MS/sampling sensitivity claim.

At relaunch, existing split counts were `k5` IMC `50/50` and CODEX `1/50`;
all other sensitivity conditions were still `0/50` per dataset. Summarize after
completion with:

```bash
make summarize-reviewer-ablations
```

## 2026-05-21 Full Sensitivity Completion

The full sensitivity block completed and `make summarize-reviewer-ablations`
refreshed `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv`.

Completed 10 x 5 sensitivity results:

| Condition | IMC AUROC | CODEX AUROC |
|---|---:|---:|
| Default promoted model | 0.7175 | 0.7299 |
| `k=5` | 0.6799 | 0.6561 |
| `k=15` | 0.6661 | 0.7180 |
| `MS=25` | 0.6751 | 0.6797 |
| `MS=100` | 0.6931 | 0.6794 |
| `SO=2` | 0.6907 | 0.6865 |
| Alternate marker | 0.6622 | 0.7058 |
| Whole graph | 0.6617 | 0.7968 |
| Mean readout | 0.6983 | 0.7183 |
| Max readout | 0.7275 | 0.7203 |
| Permuted labels | 0.5134 | 0.4606 |

Interpretation: the promoted subgraph setting remains the best balanced default.
CODEX whole-graph performance is higher than the promoted subgraph model, while
IMC whole-graph performance is lower. This should be reported as a dataset-level
nuance rather than hidden or converted into a model switch.
