# External Top Models Reproduction Assets

This is the small tracked provenance package for porting the external fixed-mask top-model run into the canonical SORBET revision repo.

Use these files as source-of-truth:

- `selected_configs/`: frozen top-3 configs
- `search_spaces/final/`: final runner params carrying `input_dims`, `is_set_model`, and `random_seed`
- `splits/repeat_*`: exact copied split JSONs used by the run
- `metrics/final_summary.csv`: official final held-out graph AUROC summary
- `metrics/per_fold_metrics.csv`: derived per-fold AUROC and PR-AUC table
- `manifests/mask_manifest.json`: fixed-mask checksum and subgraph counts
- `manifests/final_command_audit.json`: parsed final logs proving fixed-mask, non-stochastic final commands
- `manifests/docker_runtime_manifest.json`: Docker image and key package versions
- `manifests/tracked_asset_checksums.csv`: SHA256 checksums for the tracked assets in this folder, excluding the checksum manifest itself

The full raw bundle lives at:

- `outputs/model_search_10x5_docker/reproduction_bundle/`
