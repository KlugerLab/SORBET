# Submission Ready Audit Report

Generated: 2026-04-28 UTC

## Overall Status

Not fully submission-ready yet.

The core external top-model performance claim is now frozen and validated, and a separate batch holdout has been run. The remaining blockers are the inaccessible writeup/review commit and incomplete end-to-end manuscript figure validation.

## Source-Of-Truth Experiment

- Source-of-truth root: `outputs/model_search_10x5_docker`
- Tracked provenance packet: `docs/external_top_models_repro/`
- Runtime: `sorbet:latest`, image ID `sha256:a97dbbb786404d265950ff20e23365156f43b0f2fa4944c1632ea3faadc4b6cc`
- Fixed mask: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- Fixed mask SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- Graph checksums: `outputs/model_search_10x5_docker/reproduction_bundle/provenance/input_file_inventory.csv`
- Validator: `make validate-submission-artifacts`

## Final 10 x 5 Results

| Family | Final output dir | Mean graph AUROC | Status |
|---|---|---:|---|
| `subgraph_attention` | `subgraph_attention_final` | 0.8126666667 | Official final held-out result |
| `uncertainty_heuristic` | `uncertainty_heuristic_final` | 0.8116666667 | Official final held-out result |
| `dispersion_shrinkage` | `dispersion_shrinkage_final` | 0.77125 | Official final held-out result |

Do not report `0.8223` as final performance. It is validation/rescore-stage selection evidence.

## Batch Holdout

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

## Artifact Hashes

Validated or documented:

- 47 graph file SHA256s in `input_file_inventory.csv`
- fixed mask SHA256 in `mask_manifest.json`
- selected config SHA256s in `model_search_manifest.json`
- final summary SHA256 in `input_file_inventory.csv`
- Docker runtime in `docker_runtime_manifest.json`

## Command Reproducibility

Available targets:

- `make validate-submission-artifacts`
- `make summarize-top-models`
- `make reproduce-top-models`
- `make generate-paper-figures`
- `make submission-audit`
- `make batch-holdout-top-models`

All command surfaces are designed not to overwrite existing outputs. Full reproduction commands use a timestamped output root or refuse to run when the target output root already exists.

## Figure/Table Manifest

Figure status is tracked in:

- `docs/FIGURE_DELIVERABLES_STATUS.md`

Ready:

- final performance table
- per-fold metric table
- separate batch holdout robustness table

Blocked/not regenerated:

- exact reviewer-specific figure/table list
- embeddings figures
- IDWS figures
- cell/subgraph visualizations
- mislabeling analysis figure
- T-cell analysis figure
- sparse CCA outputs
- TCN figures

## Limitations

- The writeup/review commit is inaccessible in this environment, so exact reviewer commitments cannot yet be certified.
- The original model-search run depends on a dirty external repo state.
- Exact reproduction requires copied split JSONs; current seeded split regeneration does not match.
- The fixed mask was generated before fold subsetting. It appears deterministic and per graph, but it is not fold-local preprocessing.
- GPU determinism is not bitwise guaranteed because PyTorch Geometric emits `scatter_reduce_cuda` deterministic warnings.
- Batch holdout performance is lower than the official mixed-batch 10 x 5 CV top score, so cross-batch generalization should be described cautiously.

## Claims Safe For The Paper

- The official final CosMx top-model benchmark is the held-out 10 x 5 result from `outputs/model_search_10x5_docker`.
- The best final held-out mean graph AUROC is 0.8126666667 for `subgraph_attention_final`.
- Final runs used fixed selected configs, `--no_validation`, copied split JSONs, the fixed S100B mask, and no stochastic anchors.
- Batch holdout was run separately and is lower than the mixed-batch 10 x 5 top score.

## Claims Not Safe For The Paper

- "The final AUROC is 0.8223."
- "All reviewer-requested figures are regenerated."
- "The final model has proven cross-batch generalization at 0.81 AUROC."
- "The source-of-truth run is reproducible from a clean checkout at commit `9957a92` alone."
- "Masks were generated fold-locally."

## Remaining Blockers

1. Make the writeup/review commit available and update `docs/SUBMISSION_REQUIREMENTS.md`.
2. Confirm exact manuscript figure/table numbering and captions.
3. Regenerate or verify all manuscript figures from frozen inputs.
4. Decide whether batch holdout belongs in main text, supplement, or response only.
