# External Top Models to Canonical SORBET Porting Plan

Generated: 2026-04-28 UTC

Target canonical repo:

- `https://github.com/shayshimonov/SORBET-revision`
- Expected canonical branch: `revision-first-draft`
- Relevant canonical commits named by user: `665e0ca`, `3636575`

Local availability note:

- This shell could not access `https://github.com/shayshimonov/SORBET-revision.git` without credentials.
- `/banach1/joe/share/Sorbet` was not present.
- `/banach1/joe/share/outputs/CosMx/learning` exists and may be useful as output/split reference material, but not as a code reference.

The active source of truth for this package is therefore the external workspace at `/home/shay/SORBET`.

Submission-ready external branch:

- Branch: `external-top-models-submission-ready`
- Package commit: `f7c6b3d11c283b5fb07e0cf8530d735c842e20b3`
- Commit purpose: preserve the run-critical dirty/untracked code paths plus a compact tracked provenance package under `docs/external_top_models_repro/`
- Note: a later documentation-only commit may sit on top of this package commit; use the branch HEAD for porting and use this commit hash to identify the first complete code/provenance snapshot.

## 1. Fixed Mask Conclusion

The external top-model final runs used a fixed precomputed mask file, not stochastic anchors.

Evidence:

- Final command audit: `docs/external_top_models_repro/manifests/final_command_audit.json`
- Number of final logs audited: `30` = 3 finalist families x 10 repeats
- All final commands include:
  - `--subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
  - `--no_validation`
  - `--fixed_config <selected_config>`
- No final command includes:
  - `--stochastic_anchors`

Mask metadata:

- External path: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- Size: `873308` bytes
- Included in full output bundle: `outputs/model_search_10x5_docker/reproduction_bundle/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- Tracked manifest: `docs/external_top_models_repro/manifests/mask_manifest.json`

Mask counts:

- Graphs in mask: `47`
- Total subgraphs: `430`
- Subgraphs per graph: min `5`, max `14`, mean `9.1489`
- Subgraph cell counts: min `52`, max `1307`, mean `369.2488`

## 2. Official Final Results

Final held-out metric:

- Mean graph AUROC across `10 repeats x 5 folds = 50` final test folds
- Final stage trains on `train + val` from `data_split_no_val.json`
- Final stage evaluates only the held-out `test` fold

Official top 3:

| Rank | Family | Final run ID | Mean graph AUROC | Std |
|---|---|---|---:|---:|
| 1 | `subgraph_attention` | `subgraph_attention_final` | `0.8126666667` | `0.1586946754` |
| 2 | `uncertainty_heuristic` | `uncertainty_heuristic_final` | `0.8116666667` | `0.1674315781` |
| 3 | `dispersion_shrinkage` | `dispersion_shrinkage_final` | `0.77125` | `0.1513670346` |

Do not report the `0.8223` value as the final score. That number is the best rescore-stage validation mean for `dispersion_shrinkage`, not the final held-out benchmark.

Metric/provenance files:

- Summary: `docs/external_top_models_repro/metrics/final_summary.csv`
- Per-fold table: `docs/external_top_models_repro/metrics/per_fold_metrics.csv`
- Full raw JSON bundle: `outputs/model_search_10x5_docker/reproduction_bundle/metrics/raw_final_json/`

## 3. Exact Model Configs

Tracked selected configs:

- `docs/external_top_models_repro/selected_configs/subgraph_attention.json`
- `docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json`
- `docs/external_top_models_repro/selected_configs/dispersion_shrinkage.json`

The final runner also needs the matching final search-space JSONs because those carry `input_dims = 960`, `is_set_model = false`, and `random_seed = 42`:

- `docs/external_top_models_repro/search_spaces/final/subgraph_attention.json`
- `docs/external_top_models_repro/search_spaces/final/uncertainty_heuristic.json`
- `docs/external_top_models_repro/search_spaces/final/dispersion_shrinkage.json`

### `subgraph_attention`

```json
{
  "batch_size": 64,
  "conv_channels_0": 64,
  "conv_channels_1": 64,
  "conv_channels_2": 32,
  "conv_channels_n_layers": 3,
  "dropout": 0.4,
  "embedding_linear_channels_0": 32,
  "embedding_linear_channels_n_layers": 1,
  "epochs": 50,
  "graph_loss_weight": 0.05,
  "in_linear_channels_0": 64,
  "in_linear_channels_n_layers": 1,
  "l1_penalty": 0.0,
  "learning_rate": 0.0001,
  "out_linear_channels_0": 64,
  "out_linear_channels_1": 32,
  "out_linear_channels_n_layers": 2,
  "pooling_fn": "set2set",
  "restarts": 1,
  "subgraph_attention": true,
  "topk_pooling": 0.0
}
```

### `uncertainty_heuristic`

```json
{
  "batch_size": 64,
  "conv_channels_0": 64,
  "conv_channels_1": 32,
  "conv_channels_2": 32,
  "conv_channels_n_layers": 3,
  "dropout": 0.2,
  "embedding_linear_channels_0": 64,
  "embedding_linear_channels_n_layers": 1,
  "epochs": 50,
  "graph_loss_weight": 0.2,
  "in_linear_channels_0": 32,
  "in_linear_channels_n_layers": 1,
  "l1_penalty": 0.0,
  "learning_rate": 0.001,
  "out_linear_channels_0": 32,
  "out_linear_channels_1": 64,
  "out_linear_channels_n_layers": 2,
  "pooling_fn": "set2set",
  "restarts": 1,
  "topk_pooling": 0.0,
  "uncertainty_weighting": "heuristic"
}
```

### `dispersion_shrinkage`

```json
{
  "aggregation_mode": "dispersion_shrinkage",
  "batch_size": 64,
  "conv_channels_0": 64,
  "conv_channels_1": 64,
  "conv_channels_2": 32,
  "conv_channels_n_layers": 3,
  "dispersion_scale": 1.0,
  "dropout": 0.4,
  "embedding_linear_channels_0": 32,
  "embedding_linear_channels_n_layers": 1,
  "epochs": 55,
  "graph_loss_weight": 0.2,
  "in_linear_channels_0": 64,
  "in_linear_channels_n_layers": 1,
  "l1_penalty": 0.0,
  "learning_rate": 0.0001,
  "out_linear_channels_0": 32,
  "out_linear_channels_1": 64,
  "out_linear_channels_n_layers": 2,
  "pooling_fn": "set2set",
  "restarts": 1,
  "topk_pooling": 0.0
}
```

## 4. Split Policy

Use the exact split JSONs. Do not regenerate them from the current splitter.

Tracked split files:

- `docs/external_top_models_repro/splits/repeat_{0..9}/data_split.json`
- `docs/external_top_models_repro/splits/repeat_{0..9}/data_split_no_val.json`

Important mismatch:

- These split files were copied by the model-search pipeline from `outputs/baselines_vs_sorbet`.
- They are fold-disjoint and internally consistent.
- They do not reproduce from the current `stratified_kfold_split(..., random_state=42+repeat)` implementation.

For Track A in the canonical repo, copy these JSON files into the experiment output root before final evaluation.

## 5. Exact Command Templates

Docker launch used by the external run:

```bash
docker run -d --gpus all --shm-size=16g --user "$(id -u):$(id -g)" \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e XDG_CACHE_HOME=/tmp/.cache \
  -e NUMBA_CACHE_DIR=/tmp/numba-cache \
  -v /home/shay/SORBET:/workspace \
  -w /workspace \
  sorbet:latest \
  python scripts/run_model_search_pipeline.py --stage all --output_root outputs/model_search_10x5_docker
```

Docker/runtime manifest:

- `docs/external_top_models_repro/manifests/docker_runtime_manifest.json`
- Image tag: `sorbet:latest`
- Image ID: `sha256:a97dbbb786404d265950ff20e23365156f43b0f2fa4944c1632ea3faadc4b6cc`
- Python: `3.10.20` at `/usr/local/bin/python`
- Key packages: `torch 1.13.1+cu117`, `torch_geometric 2.7.0`, `ray 2.6.2`, `optuna 4.8.0`, `numpy 1.26.4`, `sklearn 1.7.2`, `pandas 2.3.3`

Final evaluation template:

```bash
/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py \
  --graphs_dir /workspace/data/CosMx/graphs \
  --output_dir /workspace/outputs/model_search_10x5_docker \
  --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
  --normalization_key spanorm_to_range \
  --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/<family>.json \
  --output_dirname <family>_final \
  --repeat <0..9> \
  --splits 0,1,2,3,4 \
  --stage2_readout none \
  --ray_temp_dir /tmp/ms/<short_task_dir> \
  --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/<family>.json \
  --no_validation
```

Families:

- `subgraph_attention`
- `uncertainty_heuristic`
- `dispersion_shrinkage`

Exact repeat-0 commands are preserved in:

- `outputs/model_search_10x5_docker/reproduction_bundle/logs/subgraph_attention_final_repeat_0.log`
- `outputs/model_search_10x5_docker/reproduction_bundle/logs/uncertainty_heuristic_final_repeat_0.log`
- `outputs/model_search_10x5_docker/reproduction_bundle/logs/dispersion_shrinkage_final_repeat_0.log`

## 6. Prediction and Metric Schema

Raw final JSON path pattern:

- `repeat_<r>/perf/<family>_final/split_<fold>.json`

Payload schema:

- `data[0] = [graph_ids, graph_labels, graph_predictions, graph_auroc]`
- `data[1] = [subgraph_ids, subgraph_labels, subgraph_predictions, subgraph_auroc]`
- `data[2]["combination"]["median"] = [graph_predictions_median, graph_auroc_median]`
- `data[2]["combination"]["max"] = [graph_predictions_max, graph_auroc_max]`

Derived audit table:

- `docs/external_top_models_repro/metrics/per_fold_metrics.csv`

Columns include:

- `family`
- `repeat`
- `split`
- `n_graphs`
- `n_subgraphs`
- `graph_auc_mean`
- `graph_pr_auc_mean`
- `graph_auc_median`
- `graph_pr_auc_median`
- `graph_auc_max`
- `graph_pr_auc_max`
- `subgraph_auc`
- `subgraph_pr_auc`
- `json_path`

## 7. Required Source Files

These files are required to reproduce the external top-model behavior or to run the staged search that produced it:

| File | Classification | Reason |
|---|---|---|
| `scripts/run_model_search_pipeline.py` | required for performance provenance | Staged validation-only search, rescore, final fixed-config orchestration, manifesting, split copying |
| `scripts/run_baseline_export_perf.py` | required for performance | Final train/eval/export path, `--search_only`, `--no_validation`, fixed-mask final commands |
| `SORBET/learning/train.py` | required for performance | Graph-level loss, graph aggregation training behavior, final model training loop |
| `SORBET/learning/eval_utils.py` | required for performance | Graph-level evaluation strategy aligned between search and final export |
| `SORBET/learning/models/sorbet_gcn.py` | required for performance | `subgraph_attention`, `uncertainty_weighting`, `dispersion_shrinkage`, graph-loss-aware model behavior |
| `SORBET/learning/hyperparameter_optimization.py` | required for search reproduction | Validation graph-AUROC objective, config rescoring, Ray hardening, graph-aware collate |
| `SORBET/learning/hyperparameter_optimization_utils.py` | required for search reproduction | Config deserialization and zero-inclusive categorical search behavior |
| `SORBET/learning/dataset.py` | required for performance | Graph-index collate support and subgraph preprocessing path |
| `SORBET/learning/predict.py` | required for performance | Weighted and dispersion graph aggregation helpers |
| `SORBET/learning/__init__.py` | required integration | Exports graph-aware HPO helpers used by runner scripts |
| `SORBET/data_handling/__init__.py` | required runtime compatibility | Avoids forcing optional normalization imports in training-only runtime |
| `SORBET/data_handling/graph_model.py` | required/risky | Handles `None` node attributes during subgraph creation; needed for robustness, but verify against canonical |
| `SORBET/data_handling/subgraph_extraction.py` | optional for fixed-mask final, required if regenerating masks | Adds unrestricted stochastic extraction; fixed-mask Track A does not use it |
| `SORBET/data_handling/subgraph_extraction_utils.py` | optional for top-3 final, required for mask/overlap utilities and broader search | Adds overlap/multiscale utilities |
| `SORBET/learning/soft_labels.py` | optional for top-3 final | Imported by runner, used only if soft-label metadata is provided |
| `requirements.txt` | packaging support | Adds runtime dependency information from the external environment |
| `scripts/run_hpo_vs_fixed_experiment.py` | unknown/risky for Track A | Historical experiment support, not part of final top-3 fixed-mask evaluation |

Files classified as cosmetic/refactor:

- None of the staged-search code changes should be treated as purely cosmetic until canonical comparison is available.

Known dirty/untracked dependency:

- The external workspace was not clean at run time. Commit `9957a9242b65c14d55553fed6f3d3704cb6a45d9` alone is not sufficient.

## 8. Track A Canonical Checklist

Track A means reproducing the external top-3 fixed-mask final evaluation in the canonical repo.

1. Checkout canonical branch `revision-first-draft`.
2. Confirm commits `665e0ca` and `3636575` are present, if available.
3. Port the required source files listed above, preferring canonical style where behavior is already implemented.
4. Copy selected configs from `docs/external_top_models_repro/selected_configs/`.
5. Copy final search-space JSONs from `docs/external_top_models_repro/search_spaces/final/`.
6. Copy exact split JSONs from `docs/external_top_models_repro/splits/repeat_{0..9}/`.
7. Provide the fixed mask file with SHA256 `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`.
8. Use `normalization_key = spanorm_to_range`.
9. Run final fixed-config commands with `--no_validation`, not HPO.
10. Verify exactly 50 final JSON files per family.
11. Aggregate `data[0][3]` from each final JSON and compare to:
   - `subgraph_attention`: `0.8126666667`
   - `uncertainty_heuristic`: `0.8116666667`
   - `dispersion_shrinkage`: `0.77125`
12. Report validation/rescore metrics separately from final held-out metrics.

## 9. Bundle Locations

Small tracked provenance package:

- `docs/external_top_models_repro/`

Full local output bundle:

- `outputs/model_search_10x5_docker/reproduction_bundle/`

The full bundle contains raw final JSONs, graph/subgraph prediction CSVs, logs, script snapshots, git state, checksum manifests, and a copy of the fixed mask file. It is under `outputs/`, which is ignored by git, so move or archive it separately when porting.
