# Large Artifact Storage Cleanup

Generated: 2026-04-28 UTC

## Summary

Large local derived artifacts were moved or removed to bring `/home/shay/SORBET` back under control without deleting the source-of-truth metrics, configs, split JSONs, manifests, or graph/mask validation packet.

Before cleanup:

- `/home/shay/SORBET`: 99% used, about 32 GB free
- `outputs/`: about 667 GB
- `data/`: about 26 GB

After cleanup:

- `/home/shay/SORBET`: 58% used, about 702 GB free
- `outputs/`: about 16 GB
- `data/`: about 6 GB
- moved archive root: `/banach1/shay/SORBET_large_artifacts_20260428` at about 20 GB

## Moved To `/banach1/shay`

The following large data directories were moved to `/banach1/shay/SORBET_large_artifacts_20260428/` and replaced with symlinks from their original paths:

- `data/CosMx/graphs_qc`
- `data/CosMx/graphs_scvi`
- `data/CosMx/graphs_scvi_ref`
- `data/CosMx/graphs_scvi_50`
- `data/CosMx/graphs_scvi_100`
- `data/CosMx/graphs_scvi_150`
- `data/CosMx/graphs_scvi_200`
- `data/CosMx/graphs_leaky50`
- `data/CosMx/graphs_leaky_two_stage_75`
- `data/CosMx/graphs_overlap17`
- `data/CosMx/graphs_differential`
- `data/CosMx/scvi_embeddings`
- `data/CosMx/scvi_embeddings_ref`
- `data/ref_dataset`
- `data/cosmx_processed`

These are not part of the official source-of-truth CosMx final packet.

## Deleted Derived Scratch Caches

The following `_subgraphs_tmp` directories were deleted because they are reproducible PyTorch subgraph caches, not canonical metrics or raw/graph/mask artifacts:

- `outputs/model_search_10x5_docker/_subgraphs_tmp`
- `outputs/baselines_vs_sorbet/_subgraphs_tmp`
- `outputs/codex_learning_external/_subgraphs_tmp`
- `outputs/imc_learning_external/_subgraphs_tmp`
- `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z/_subgraphs_tmp`

## Post-Cleanup Validation

`make validate-submission-artifacts` passed after cleanup, confirming that the official CosMx source-of-truth packet still has its expected graphs, fixed mask, split JSONs, selected configs, raw metric JSONs, and final summary aggregation.

## Policy

Keep large regenerated artifacts under `/banach1/shay/submission_ready_20260428/` or another explicit `/banach1/shay` staging root. Commit only small configs, manifests, command logs, metrics, checksums, and reports.

## 2026-05-11 Submission Cleanup Pass

A second cleanup pass was run after selecting `uncertainty_heuristic_final` as the primary paper model.

Local results kept online:

- `outputs/model_search_10x5_docker`
- `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`
- `outputs/submission_ready_artifacts_20260428`

Legacy/non-promoted local output directories were moved, not irreversibly deleted, to:

- `/banach1/shay/SORBET_submission_cleanup_20260511/outputs`

The local source-of-truth CosMx graph directory was replaced with a symlink after all 47 graph files hash-matched the external copy:

- `data/CosMx/graphs -> /banach1/shay/CosMx_graphs`

Post-cleanup size:

- `outputs/`: 162 MB
- `data/`: 92 MB
- archive root: 558 MB
- external CosMx graph root: 5.9 GB

New manifests:

- `docs/external_top_models_repro/manifests/submission_cleanup_20260511.csv`
- `docs/external_top_models_repro/manifests/cosmx_graphs_local_to_banach_manifest.csv`

Post-cleanup validation:

- `make validate-submission-artifacts` passed with all 47 graph SHA256 checks through the symlinked graph path.
- `make validate-regenerated-artifacts` passed for regenerated IMC/CODEX graph and mask artifacts.
