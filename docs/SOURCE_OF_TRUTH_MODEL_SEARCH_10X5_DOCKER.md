# Source Of Truth: `model_search_10x5_docker`

Generated: 2026-04-28 UTC

## Verdict

`outputs/model_search_10x5_docker` is the source-of-truth experiment for the high-performing external CosMx top models. The official final metrics are the final held-out `10 repeats x 5 folds` results in `final_summary.csv`, not the validation/rescore metrics.

## Git State

Original run provenance recorded by the audit:

- Repository: `/home/shay/SORBET`
- Remote: `https://github.com/KlugerLab/SORBET.git`
- Branch at run/audit time: `rev-exp`
- Commit at run/audit time: `9957a9242b65c14d55553fed6f3d3704cb6a45d9`
- Dirty-state caveat: the run depended on modified and untracked files documented in `outputs/model_search_10x5_docker/reproduction_bundle/git_state/`.

Submission packaging branch:

- Branch: `external-top-models-submission-ready`
- Baseline packaging commits already present before this pass: `f7c6b3d`, `f5575e7`
- New validation/command commit in this pass: `47b9c98`

## Docker / Runtime

Runtime manifest:

- `docs/external_top_models_repro/manifests/docker_runtime_manifest.json`

Key values:

- Image: `sorbet:latest`
- Image ID: `sha256:a97dbbb786404d265950ff20e23365156f43b0f2fa4944c1632ea3faadc4b6cc`
- Image created UTC: `2026-04-16T20:26:44.795741464Z`
- Python: `/usr/local/bin/python`, version `3.10.20`
- Torch: `1.13.1+cu117`
- Torch Geometric: `2.7.0`
- Ray: `2.6.2`
- NumPy: `1.26.4`
- pandas: `2.3.3`
- scikit-learn: `1.7.2`

## Input Artifacts

Graphs:

- Directory: `data/CosMx/graphs`
- Count: 47 `.h5py` files
- Expected SHA256s: `outputs/model_search_10x5_docker/reproduction_bundle/provenance/input_file_inventory.csv`
- Validator: `make validate-submission-artifacts`

Fixed subgraph mask:

- Path: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- Manifest: `docs/external_top_models_repro/manifests/mask_manifest.json`
- Graph count in mask: 47
- Total subgraphs: 430

Overlap edges:

- Path: `data/CosMx/subgraph_masks/overlap_edges_microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `01d190539c3d1e620775e9cd921ffd572a23b8f33750668f2ab40be3633af27f`
- Note: overlap edges are present for provenance, but the top three final configs use `set2set` paths and do not depend on a SubgraphGNN overlap readout.

Normalization key:

- `spanorm_to_range`

## Splits

Final runs used copied split JSONs from:

- `outputs/baselines_vs_sorbet/repeat_{0..9}/data_split.json`
- `outputs/baselines_vs_sorbet/repeat_{0..9}/data_split_no_val.json`

Copied source-of-truth split locations:

- `outputs/model_search_10x5_docker/repeat_{0..9}/data_split.json`
- `outputs/model_search_10x5_docker/repeat_{0..9}/data_split_no_val.json`
- tracked copy: `docs/external_top_models_repro/splits/repeat_{0..9}/`

Important reproducibility note:

- These copied split JSONs are internally consistent but do not match current seeded regeneration via `stratified_kfold_split(..., random_state=42+repeat)`.
- Exact reproduction must copy these split JSONs; it must not regenerate them.

## Selected Configs

| Family | Final output dir | Selected config | SHA256 |
|---|---|---|---|
| `subgraph_attention` | `subgraph_attention_final` | `docs/external_top_models_repro/selected_configs/subgraph_attention.json` | `fe20d3d34972f7e692cd64077d2cbf40fc757639aa77981989688ac6937b7ea5` |
| `uncertainty_heuristic` | `uncertainty_heuristic_final` | `docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json` | `94a814e407bbfaf5bedc511855de85322f25ef74b4aa0f86bc6bcc4aff95534b` |
| `dispersion_shrinkage` | `dispersion_shrinkage_final` | `docs/external_top_models_repro/selected_configs/dispersion_shrinkage.json` | `15e884ecb71a5a3d3a7521ee9661e38b9800d6a283c953a8a1f389baa59b083c` |

Final search-space files that carry runtime defaults:

- `docs/external_top_models_repro/search_spaces/final/subgraph_attention.json`
- `docs/external_top_models_repro/search_spaces/final/uncertainty_heuristic.json`
- `docs/external_top_models_repro/search_spaces/final/dispersion_shrinkage.json`

## Final Commands

Command audit:

- `docs/external_top_models_repro/manifests/final_command_audit.json`

All final commands have:

- `--fixed_config`
- `--no_validation`
- fixed mask `microenvironment_Mean.S100B_10_50_0.p`
- `--stage2_readout none`
- no `--stochastic_anchors`

Template:

```bash
docker run --rm --gpus all --shm-size=16g \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e XDG_CACHE_HOME=/tmp/.cache \
  -e NUMBA_CACHE_DIR=/tmp/numba-cache \
  -v /home/shay/SORBET:/workspace \
  -w /workspace \
  sorbet:latest \
  python scripts/run_baseline_export_perf.py \
    --graphs_dir /workspace/data/CosMx/graphs \
    --output_dir /workspace/outputs/model_search_10x5_docker_REPRO_TIMESTAMP \
    --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
    --normalization_key spanorm_to_range \
    --params_file /workspace/docs/external_top_models_repro/search_spaces/final/FAMILY.json \
    --output_dirname FAMILY_final \
    --repeat REPEAT \
    --splits 0,1,2,3,4 \
    --stage2_readout none \
    --fixed_config /workspace/docs/external_top_models_repro/selected_configs/FAMILY.json \
    --no_validation
```

Non-overwriting command surface:

- `make reproduce-top-models`

## Official Final Metrics

Official final held-out summary:

- `outputs/model_search_10x5_docker/final_summary.csv`
- tracked copy: `docs/external_top_models_repro/metrics/final_summary.csv`

| Family | Final output dir | Folds | Mean graph AUROC | Std graph AUROC |
|---|---|---:|---:|---:|
| `subgraph_attention` | `subgraph_attention_final` | 50 | 0.8126666667 | 0.1586946754 |
| `uncertainty_heuristic` | `uncertainty_heuristic_final` | 50 | 0.8116666667 | 0.1674315781 |
| `dispersion_shrinkage` | `dispersion_shrinkage_final` | 50 | 0.77125 | 0.1513670346 |

Raw metric JSONs:

- `outputs/model_search_10x5_docker/repeat_{0..9}/perf/{family}_final/split_{0..4}.json`

Derived per-fold table:

- `docs/external_top_models_repro/metrics/per_fold_metrics.csv`

Validation/rescore caveat:

- The `0.8223` value belongs to rescore-stage validation for `dispersion_shrinkage`.
- It is not the final held-out benchmark and should not be reported as the final performance number.

## Separate Batch Holdout

Batch holdout was absent from the source-of-truth run and was run separately on 2026-04-28:

- Train selector: `run_5612`
- Test selector: `run_5619`
- Output root: `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`
- Summary: `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv`

Batch holdout is a robustness analysis only. It does not replace the official 10 x 5 final metric.
