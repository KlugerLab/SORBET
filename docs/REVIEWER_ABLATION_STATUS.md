# Reviewer Ablation Status

Generated: 2026-04-28 UTC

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
| Baseline 10 x 5 comparison | Current known-version Augur/CITRUS/Space-GM same-split summaries are complete where supported in `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv` | Complete for scoped methods | Paper-safe for Augur/CITRUS/Space-GM where rows exist; CytoCommunity and baseline batch holdout remain outside the frozen claim |
| Baseline batch holdout | SORBET batch holdout exists; no baseline batch-holdout packet found | Absent for baselines | Do not claim SORBET retains baseline advantage in batch holdout |
| Effect sizes and confidence intervals | No frozen CI/effect-size tables found for final analyses | Absent | Do not report unless generated |
| Calibration / PR-AUC / operating-point metrics | PR-AUC, Brier, ECE exist for selected summaries; F1/sensitivity/specificity/PPV/NPV not frozen | Partial | PR-AUC/Brier/ECE can be used where raw-score summaries are validated; operating-point metrics remain missing |
| Subgraph overlap / sampling frequency | Mask manifest gives 47 graphs and 430 subgraphs; no reviewer-ready overlap/frequency figure found | Partial | Use counts only; do not claim overlap/frequency analysis is complete |
| IMC/CODEX promoted-model robustness | Regenerated artifacts and fresh promoted runs complete under `/banach1/shay/submission_ready_20260428/` | Complete with mixed result | Both support transfer under dataset-specific normalization; IMC is more variable and calibration-limited |
| Promoted explainability artifacts | CosMx/IMC/CODEX combined embeddings, IDWS/CPS, per-graph plots, and CosMx PCA/mislabeling outputs regenerated under `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001` | Complete for scoped downstream inputs; final manuscript panels not assembled | Use as regenerated figure inputs, not as held-out performance evidence |
| Sparse CCA, TCN, and T-cell downstream analyses | TCN is now regenerated with model-faithful CPS and non-overwriting wrappers; sparse CCA CV is complete but combined marker-program fits remain incomplete; CosMx/IMC/CODEX T-cell-style association panels are regenerated | TCN complete, sparse CCA partial, T-cell complete as association-only | TCN and T-cell panels can be used after manuscript methods/text are updated; do not claim sparse CCA marker programs are complete or that T-cell panels prove causal activation |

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
- confidence intervals/effect sizes outside the regenerated TCN marker-signature tables
- operating-point metrics beyond PR-AUC/Brier/ECE
