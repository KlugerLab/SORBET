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
| Whole graph / no-subgraph ablation | No frozen whole-graph source-of-truth packet found | Absent | Do not claim until run or located |
| Label permutation control | `scripts/1_2_fit_permuted_model.py` exists; no frozen final output root found | Command exists, result not frozen | Do not report |
| Marker sensitivity | Candidate local roots: `outputs/compare_marker_sets`, `outputs/pdcd1_variants_experiment`; some logs mention leaky marker sets | Historical/candidate only | Do not use without re-audit and leakage screen |
| k / minimum-size / sampling density sensitivity | Candidate generation support in `scripts/0_1_preprocess_subgraph_extraction.py`; response text promises sweeps; no frozen final table found | Not frozen | Do not report final claims |
| Aggregation / pooling sensitivity | Candidate roots: `outputs/learned_aggregators_full`, `outputs/hpo_vs_fixed`, `outputs/diff_hpo_vs_fixed`; source-of-truth top families include uncertainty, attention, dispersion | Partial candidate evidence | Report only source-of-truth top-family results unless ablation packet is validated |
| Baseline 10 x 5 comparison | Current known-version Augur/CITRUS/Space-GM same-split summaries are complete where supported in `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`; CODEX CITRUS smoke was attempted and blocked in global Ward clustering; CytoCommunity smoke passes in Docker for IMC/CODEX but full 10 x 5 is not frozen | Complete for scoped methods; missing baselines formally blocked | Paper-safe for Augur/CITRUS/Space-GM where rows exist. Do not claim CODEX CITRUS or CytoCommunity full results unless a long batch run is completed |
| Baseline batch holdout | SORBET batch holdout exists; no baseline batch-holdout packet found | Absent for baselines | Do not claim SORBET retains baseline advantage in batch holdout |
| Effect sizes and confidence intervals | `make collect-effect-size-artifacts` collects regenerated TCN marker effect sizes and T-cell/MHC association effect-size/CI tables into `docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv` and `docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv` | Complete for regenerated TCN and T-cell/MHC analyses; not global for every historical panel | Safe for TCN marker signatures and T-cell/MHC association tables. Do not imply every figure/table has effect sizes unless listed in the manifest |
| Calibration / PR-AUC / operating-point metrics | `make summarize-operating-point-metrics` generated AUROC, PR-AUC, Brier, ECE, F1, sensitivity, specificity, PPV, and NPV from frozen SORBET/baseline predictions | Complete for frozen prediction rows | Safe as descriptive split-level operating metrics. The `youden_test_descriptive` threshold is chosen on the held-out split and must not be described as deployment-tuned |
| Subgraph overlap / sampling frequency | `make summarize-subgraph-overlap` generated mask coverage and overlap summaries for CosMx, IMC, and CODEX | Complete for final fixed masks | Safe for mask coverage/overlap description; not a performance ablation by itself |
| IMC/CODEX promoted-model robustness | Regenerated artifacts and fresh promoted runs complete under `/banach1/shay/submission_ready_20260428/` | Complete with mixed result | Both support transfer under dataset-specific normalization; IMC is more variable and calibration-limited |
| Promoted explainability artifacts | CosMx/IMC/CODEX combined embeddings, IDWS/CPS, per-graph plots, and CosMx PCA/mislabeling outputs regenerated under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001` | Complete for scoped downstream inputs; final manuscript panels not assembled | Use as regenerated figure inputs, not as held-out performance evidence |
| Sparse CCA, TCN, and T-cell downstream analyses | TCN is now regenerated with model-faithful CPS and non-overwriting wrappers; sparse CCA CV is complete but combined marker-program fits remain incomplete; CosMx/IMC/CODEX T-cell-style association panels are regenerated; effect-size manifests are now collected | TCN complete, sparse CCA partial, T-cell complete as association-only | TCN and T-cell panels can be used with updated methods/text; do not claim sparse CCA marker programs are complete or that T-cell panels prove causal activation |

## Reviewer Metrics Added 2026-05-18

New small, committed summaries:

- Operating-point metrics: `docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv`
- Split-level operating metrics: `docs/external_top_models_repro/metrics/operating_point_metrics_per_split_20260518.csv`
- Subgraph-mask overlap summary: `docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv`
- Subgraph-mask overlap per graph: `docs/external_top_models_repro/metrics/subgraph_mask_overlap_per_graph_20260518.csv`
- Effect-size/CI summary: `docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv`
- Effect-size artifact manifest: `docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv`
- Writeup figure-path manifest: `docs/external_top_models_repro/manifests/writeup_figure_paths_20260518.csv`

Important interpretation:

- The fixed `0.5` operating threshold is reported as a transparent descriptive cutoff. Some baselines have undefined NPV under this cutoff because they predicted no negatives on those splits.
- The `youden_test_descriptive` rows optimize the threshold on the same held-out split; these rows are useful for reviewer sensitivity tables but are not a prospective clinical operating point.
- The mask-overlap table summarizes final masks and supports the subgraph-overlap/sampling-frequency response. It is not evidence that a different overlap policy improves performance.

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

No additional full reviewer ablation jobs were launched in this pass beyond the promoted IMC/CODEX transfer run, same-split classical baselines, CosMx PCA/mislabeling, and model-faithful CPS/TCN. Before launching any remaining full ablation job, create a smoke command for one repeat and one fold.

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

The following remain blockers for response-ready claims:

- whole-graph ablation
- label permutation control
- marker/k/MS/sampling sensitivity with non-leaky inputs
- baseline batch holdout
- CODEX CITRUS and full CytoCommunity same-split baseline claims
- effect sizes/CIs outside the regenerated TCN and T-cell/MHC manifests
