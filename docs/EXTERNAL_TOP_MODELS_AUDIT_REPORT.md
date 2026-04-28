# External Reproduction Provenance Report

Generated: 2026-04-27 UTC

## 0. Executive Summary

This report audits how the three top models in `outputs/model_search_10x5_docker/final_summary.csv` were produced, and packages the minimum artifacts needed to port them into a cleaner canonical repo.

The official held-out `10 repeats x 5 folds = 50` ranking is:

| Rank | Family | Final run ID | Selected candidate | Mean graph AUROC | Std | Mean graph PR-AUC |
|---|---|---|---|---:|---:|---:|
| 1 | `subgraph_attention` | `subgraph_attention_final` | `candidate_1.json` | 0.8127 | 0.1587 | 0.8137 |
| 2 | `uncertainty_heuristic` | `uncertainty_heuristic_final` | `candidate_4.json` | 0.8117 | 0.1674 | 0.8064 |
| 3 | `dispersion_shrinkage` | `dispersion_shrinkage_final` | `candidate_1.json` | 0.7712 | 0.1514 | 0.7109 |

The most important reproducibility findings are:

1. The run depends on a dirty repo state. Several run-critical files are untracked and therefore not represented by the recorded git commit alone.
2. The final search copied canonical split files from `outputs/baselines_vs_sorbet/repeat_*`. Those split JSONs are internally valid, but they do **not** reproduce from the current `stratified_kfold_split(..., random_state=42+repeat)` implementation.
3. Final evaluation is fold-safe at the train/validation/test level: search stages use only `data_split.json`, final ranking uses only `data_split_no_val.json`.
4. Preprocessing materializes `.pt` subgraphs for **all 47 graphs** before fold subsetting. This step appears deterministic and per-graph, but it is still not a fold-local preprocessing pipeline.
5. The frequently cited `0.82` number is the best **rescore-stage validation** mean (`dispersion_shrinkage` at `0.8223`), not the official final held-out score. The official top final score is `0.8127`.
6. The final top-3 commands used the fixed mask file `microenvironment_Mean.S100B_10_50_0.p` and did not use `--stochastic_anchors`.

The reproduction bundle created for this audit is:

- `outputs/model_search_10x5_docker/reproduction_bundle/`

Tracked small provenance package:

- `docs/external_top_models_repro/`

Canonical porting plan:

- `docs/EXTERNAL_TO_CANONICAL_PORTING_PLAN.md`

Submission packaging addendum, 2026-04-28:

- A clean external branch was created for porting: `external-top-models-submission-ready`
- The first complete code/provenance package commit is `f7c6b3d11c283b5fb07e0cf8530d735c842e20b3`
- The `Git State` section below preserves the original dirty external run state, because that is the state that produced the recorded outputs.
- For canonical porting, use the submission branch HEAD plus the compact tracked package under `docs/external_top_models_repro/`.

## 1. Git State

Repository metadata at audit time:

- Repo path: `/home/shay/SORBET`
- Remote URL: `https://github.com/KlugerLab/SORBET.git`
- Branch: `rev-exp`
- Commit: `9957a9242b65c14d55553fed6f3d3704cb6a45d9`

Dirty-state warning:

- The recorded commit is **not sufficient** to reproduce this run.
- The workspace contains tracked modifications plus crucial untracked files used directly by the model-search pipeline.

Tracked dirty files from `git status --short`:

- Modified:
  - `SORBET/data_handling/__init__.py`
  - `SORBET/data_handling/graph_model.py`
  - `SORBET/data_handling/subgraph_extraction.py`
  - `SORBET/data_handling/subgraph_extraction_utils.py`
  - `SORBET/learning/__init__.py`
  - `SORBET/learning/dataset.py`
  - `SORBET/learning/hyperparameter_optimization.py`
  - `SORBET/learning/hyperparameter_optimization_utils.py`
  - `SORBET/learning/models/sorbet_gcn.py`
  - `SORBET/learning/predict.py`
  - `requirements.txt`
  - `scripts/run_hpo_vs_fixed_experiment.py`
- Deleted:
  - `docs/TWO_STAGE_SPATIAL100_VAR100_UNION30.md`
  - `scripts/compute_master_masks_for_graphs.py`

Run-critical untracked files:

- `scripts/run_model_search_pipeline.py`
- `scripts/run_baseline_export_perf.py`
- `SORBET/learning/train.py`
- `SORBET/learning/eval_utils.py`
- `SORBET/learning/soft_labels.py`

Diff summary from `git diff --stat`:

```text
14 files changed, 460 insertions(+), 192 deletions(-)
```

Bundle copies of the git state:

- `reproduction_bundle/git_state/repo_path.txt`
- `reproduction_bundle/git_state/git_remote.txt`
- `reproduction_bundle/git_state/git_branch.txt`
- `reproduction_bundle/git_state/git_commit.txt`
- `reproduction_bundle/git_state/git_status_short.txt`
- `reproduction_bundle/git_state/git_diff_stat.txt`
- `reproduction_bundle/git_state/git_diff_name_only.txt`

## 2. Exact Winning Models

### Shared backbone and runtime defaults

All three finalists use the same base class:

- `SORBET.learning.models.sorbet_gcn.GCNSorbetBase`

Shared architectural/runtime defaults taken from the current code path:

- Input dimension: `960`
- Conv type: `gcn`
- DeepGCN block: `dense`
- Loss: `BCEWithLogitsLoss`
- Optimizer: `Adam`
- Pooling function: `set2set`
- `topk_pooling = 0.0`
- `l1_penalty = 0.0`
- `restarts = 1`
- `random_seed = 42`
- No soft labels in the top 3
- No stage-2 readout: `--stage2_readout none`

Search-stage and final-stage input-dimension/random-seed source:

- `outputs/model_search_10x5_docker/search_spaces/final/{family}.json`

The fixed configs alone are not enough. Final runs also depend on the family-specific final search-space JSON because `run_baseline_export_perf.py` reads `input_dims`, `is_set_model`, and `random_seed` from `--params_file`.

### Winner 1: `subgraph_attention`

Provenance:

- Final run ID: `subgraph_attention_final`
- Selected config: `outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json`
- Selected config SHA256: `fe20d3d34972f7e692cd64077d2cbf40fc757639aa77981989688ac6937b7ea5`
- Selected from rescore candidate: `outputs/model_search_10x5_docker/candidate_configs/subgraph_attention/candidate_1.json`

Architecture:

- `in_linear_channels = [64]`
- `conv_channels = [64, 64, 32]`
- `embedding_linear_channels = [32]`
- `out_linear_channels = [64, 32]`
- `dropout = 0.4`
- `pooling_fn = "set2set"`
- `subgraph_attention = true`

Training hyperparameters:

- `epochs = 50`
- `learning_rate = 1e-4`
- `batch_size = 64`
- `restarts = 1`
- `graph_loss_weight = 0.05`

Graph-level aggregation behavior:

- The model predicts subgraph logits as usual.
- It also learns a graph-level attention head over subgraph embeddings plus logits.
- During training, graph loss uses the learned `graph_logits`.
- During final export, graph-level predictions come directly from the attention head.

### Winner 2: `uncertainty_heuristic`

Provenance:

- Final run ID: `uncertainty_heuristic_final`
- Selected config: `outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json`
- Selected config SHA256: `94a814e407bbfaf5bedc511855de85322f25ef74b4aa0f86bc6bcc4aff95534b`
- Selected from rescore candidate: `outputs/model_search_10x5_docker/candidate_configs/uncertainty_heuristic/candidate_4.json`

Architecture:

- `in_linear_channels = [32]`
- `conv_channels = [64, 32, 32]`
- `embedding_linear_channels = [64]`
- `out_linear_channels = [32, 64]`
- `dropout = 0.2`
- `pooling_fn = "set2set"`

Training hyperparameters:

- `epochs = 50`
- `learning_rate = 1e-3`
- `batch_size = 64`
- `restarts = 1`
- `graph_loss_weight = 0.2`
- `uncertainty_weighting = "heuristic"`

Graph-level aggregation behavior:

- Graph loss and final graph export both use a confidence-weighted mean of subgraph logits.
- Confidence weight is `2 * abs(sigmoid(logit) - 0.5)`, clipped away from zero.

### Winner 3: `dispersion_shrinkage`

Provenance:

- Final run ID: `dispersion_shrinkage_final`
- Selected config: `outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json`
- Selected config SHA256: `15e884ecb71a5a3d3a7521ee9661e38b9800d6a283c953a8a1f389baa59b083c`
- Selected from rescore candidate: `outputs/model_search_10x5_docker/candidate_configs/dispersion_shrinkage/candidate_1.json`

Architecture:

- `in_linear_channels = [64]`
- `conv_channels = [64, 64, 32]`
- `embedding_linear_channels = [32]`
- `out_linear_channels = [32, 64]`
- `dropout = 0.4`
- `pooling_fn = "set2set"`

Training hyperparameters:

- `epochs = 55`
- `learning_rate = 1e-4`
- `batch_size = 64`
- `restarts = 1`
- `graph_loss_weight = 0.2`
- `aggregation_mode = "dispersion_shrinkage"`
- `dispersion_scale = 1.0`

Graph-level aggregation behavior:

- For each graph, subgraph logits are summarized as `mu = mean(logits)`.
- `std = std(logits)`, `lambda = clamp(std / dispersion_scale, 0, 1)`.
- The graph logit becomes `(1 - lambda) * mu`.

### Validation usage

The top 3 were produced by a strict staged pipeline:

1. Broad search:
   - families searched on `data_split.json`
   - repeats `0,1`
   - 5 folds
   - `n_evals = 8`
   - selection metric = validation **graph AUROC**
2. Narrow search:
   - top 4 families from broad
   - repeats `0..4`
   - 5 folds
   - `n_evals = 16`
   - same selection metric
3. Rescore:
   - top candidate configs per family
   - repeats `0..4`
   - 5 folds
   - fixed configs in `--search_only`
4. Final:
   - top 3 frozen families only
   - repeats `0..9`
   - 5 folds
   - `--no_validation`
   - train on `train + val`, evaluate on held-out `test`

Important nuance:

- `--search_only` does **not** do internal early stopping.
- In the current objective path, the search objective trains on `train_ids`, evaluates once on `val_ids`, and ignores the outer `test_ids`.

## 3. Exact Commands

### 3.1 Successful top-level pipeline launch

Successful launch command used for the completed run:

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

Observed runtime/workdir/environment:

- Container workdir: `/workspace`
- Python executable inside logs: `/usr/local/bin/python`
- Worker env from `run_model_search_pipeline.py`:
  - `CUDA_VISIBLE_DEVICES=<gpu_slot>`
  - `PYTHONPATH=/workspace`
  - `RAY_USAGE_STATS_ENABLED=0`

### 3.2 Exact final-stage commands

Exact repeat-0 commands are preserved in:

- `reproduction_bundle/logs/subgraph_attention_final_repeat_0.log`
- `reproduction_bundle/logs/uncertainty_heuristic_final_repeat_0.log`
- `reproduction_bundle/logs/dispersion_shrinkage_final_repeat_0.log`

Example exact command for winner 1:

```bash
/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py \
  --graphs_dir /workspace/data/CosMx/graphs \
  --output_dir /workspace/outputs/model_search_10x5_docker \
  --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
  --normalization_key spanorm_to_range \
  --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json \
  --output_dirname subgraph_attention_final \
  --repeat 0 \
  --splits 0,1,2,3,4 \
  --stage2_readout none \
  --ray_temp_dir /tmp/ms/f0g0_00a9f5dfb5 \
  --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json \
  --no_validation
```

Equivalent repeat-0 commands exist for:

- `uncertainty_heuristic_final`
- `dispersion_shrinkage_final`

### 3.3 Split provenance command reality

No split-generation command was executed by the successful model-search run.

Instead, `scripts/run_model_search_pipeline.py` copied:

- `outputs/baselines_vs_sorbet/repeat_{0..9}/data_split.json`
- `outputs/baselines_vs_sorbet/repeat_{0..9}/data_split_no_val.json`

into:

- `outputs/model_search_10x5_docker/repeat_{0..9}/...`

For exact external reproduction, port the copied split JSONs from the bundle:

- `reproduction_bundle/splits/repeat_{0..9}/data_split.json`
- `reproduction_bundle/splits/repeat_{0..9}/data_split_no_val.json`

Do **not** assume the current seeded splitter will recreate them.

### 3.4 Historical preprocessing commands for the input artifacts

These were not re-executed by the winning run, but they define the precomputed input artifacts it consumed.

Subgraph-mask generation semantics:

```bash
python scripts/0_1_preprocess_subgraph_extraction.py --skip_imc --skip_codex
```

The deterministic CosMx mask file used by the winners corresponds to:

- marker: `Mean.S100B`
- method: `microenvironment`
- `k = 10`
- `minimum_size = 50`
- `overlap = 0`

Overlap-edge generation:

```bash
PYTHONPATH=. python scripts/compute_subgraph_overlap_edges.py \
  --masks data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p
```

Note:

- The top 3 finalists use `pooling_fn = "set2set"`, so the overlap-edge file exists but is not required for their graph pooling path.

## 4. Data Provenance

### Inputs actually used by the winners

- Graphs directory: `data/CosMx/graphs`
- Subgraph masks: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- Overlap edges: `data/CosMx/subgraph_masks/overlap_edges_microenvironment_Mean.S100B_10_50_0.p`
- Normalization key used at training time: `spanorm_to_range`

### Counts

From `reproduction_bundle/provenance/dataset_summary.json`:

- Graph count: `47`
- Label counts: `27` negatives, `20` positives
- Batch counts: `25` graphs from `run_5612`, `22` from `run_5619`
- Total subgraphs in the mask file: `430`
- Subgraphs per graph: min `5`, max `14`, mean `9.15`
- Subgraph sizes: min `52` cells, max `1307`, mean `369.25`
- Graph node counts: min `952`, max `3926`, mean `2019.72`
- `spanorm_to_range` feature dimension: `960`

### Graph feature keys present in every `.h5py`

All 47 graphs expose the same node-data key set:

- `latent_inhouse`
- `log_normalize`
- `metadata`
- `mnn`
- `non_normalized`
- `novae`
- `spanorm`
- `spanorm_k2`
- `spanorm_to_range`
- `to-range`
- `total_count`
- `z-normalize`

### Split definitions

For each repeat:

- `data_split.json` is a 5-fold list of `[train, val, test]`
- `data_split_no_val.json` is a 5-fold list of `[train+val, test]`

Example repeat 0 fold sizes:

- Fold 0: `27 train`, `10 val`, `10 test`
- Fold 1: `28 train`, `9 val`, `10 test`
- Fold 2: `29 train`, `9 val`, `9 test`
- Fold 3: `29 train`, `9 val`, `9 test`
- Fold 4: `28 train`, `10 val`, `9 test`

### Checksums and mtimes

Machine-readable inventories:

- `reproduction_bundle/provenance/input_file_inventory.csv`
- `reproduction_bundle/provenance/script_hashes.csv`
- `reproduction_bundle/provenance/bundle_checksums.csv`

Key file hashes:

- Mask SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- Overlap-edge SHA256: `01d190539c3d1e620775e9cd921ffd572a23b8f33750668f2ab40be3633af27f`
- Final summary SHA256: `c122a8b4ccc4d175797b6d4701e1158b6310e0adc68bd3875fd5768a593c40f7`

The fixed mask file is copied into the reproduction bundle at:

- `reproduction_bundle/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`

### Filtered-sample note

No evidence of run-specific sample filtering was found in the final top-3 code path.

- The split unions cover all 47 graph IDs.
- The mask record also covers all 47 graph IDs.

I cannot certify equality to an external “clean repo” dataset from local artifacts alone; I can only certify the exact files actually used here.

## 5. Metrics Provenance

### Raw metric files

Raw final split JSONs are copied into:

- `reproduction_bundle/metrics/raw_final_json/repeat_{0..9}/perf/{family}_final/split_{0..4}.json`

Each final split JSON stores:

- graph IDs
- graph labels
- graph probabilities
- graph AUROC
- subgraph IDs
- subgraph labels
- subgraph probabilities
- subgraph AUROC
- alternative graph combinations (`median`, `max`)

### Per-fold metrics and predictions

Portable derived files created for this audit:

- `reproduction_bundle/metrics/per_fold_metrics.csv`
  - 150 rows = 3 models x 10 repeats x 5 folds
  - graph AUROC
  - graph PR-AUC
  - median/max graph AUROC + PR-AUC
  - subgraph AUROC
  - subgraph PR-AUC
  - raw JSON path
- `reproduction_bundle/metrics/graph_predictions.csv`
  - 1410 rows = 470 graph predictions per model
- `reproduction_bundle/metrics/subgraph_predictions.csv`
  - 12900 rows = 4300 subgraph predictions per model

Aggregate metrics from the derived audit tables:

| Family | Graph AUROC mean | Graph PR-AUC mean | Subgraph AUROC mean | Subgraph PR-AUC mean |
|---|---:|---:|---:|---:|
| `subgraph_attention` | 0.8127 | 0.8137 | 0.7413 | 0.7330 |
| `uncertainty_heuristic` | 0.8117 | 0.8064 | 0.7226 | 0.7003 |
| `dispersion_shrinkage` | 0.7712 | 0.7109 | 0.7416 | 0.7225 |

No batch-holdout metric files were found.

## 6. Leakage / Mismatch Audit

### 6.1 Validation/test isolation

Status: **Pass**

- Search stages use `data_split.json`
- Final stage uses `data_split_no_val.json`
- Final stage uses `--fixed_config --no_validation`
- Final stage does not perform HPO

In the current code:

- search objective uses only `train_ids` and `val_ids`
- final evaluation uses only `train_ids` and `test_ids`

### 6.2 Preprocessing before split

Status: **Caveat, but not an obvious leak**

`preprocess_subgraphs_for_torch(...)` iterates over **all graph IDs present in the mask file** and writes `.pt` subgraphs for the full dataset before dataset objects subset them by split.

That means:

- test graphs are pre-materialized on disk before training starts
- but this materialization is a deterministic per-graph conversion from existing graph features and existing subgraph masks
- no fold-level statistics are fit in this step

This is not a textbook fold-local preprocessing pipeline, but it does not look like a train/test information leak by itself.

### 6.3 Precomputed masks and overlap edges

Status: **Comparability caveat**

The winners do not recompute masks per fold. They all reuse the global file:

- `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`

However, the deterministic `microenvironment` extraction is performed independently within each graph:

- threshold `T` is the median marker value **within that graph**
- neighborhoods are derived from that graph’s topology only

So this is not evidence of cross-fold label leakage. It is still a provenance dependency that an external clean repo must match exactly.

### 6.4 Batch-holdout influence

Status: **No batch holdout in this run**

- The dataset contains two batches: `run_5612` and `run_5619`
- They are mixed across repeats/folds
- No separate batch-holdout evaluation artifacts were produced

So there is no “batch holdout” number to compare against, and no batch-isolated benchmark in this run.

### 6.5 Split reproducibility mismatch

Status: **Important mismatch**

The final pipeline copied split files from:

- `outputs/baselines_vs_sorbet/repeat_*`

Those copied files are:

- internally consistent
- fold-disjoint
- and `data_split_no_val[fold][0] == train U val`, `data_split_no_val[fold][1] == test`

But they do **not** match the current seeded splitter output. This was verified for all 10 repeats.

Implication:

- For exact external reproduction, port the split JSONs from the bundle.
- Do not regenerate them from `random_state=42..51` and expect the same benchmark.

See:

- `reproduction_bundle/provenance/split_audit.json`

### 6.6 Repo mismatch

Status: **Major reproducibility caveat**

The completed run depends on untracked and modified files. A clean checkout at commit `9957a9242b65c14d55553fed6f3d3704cb6a45d9` will not reproduce this run without porting the script/code snapshots from the bundle.

### 6.7 Determinism warning

Status: **Minor numeric reproducibility caveat**

Final logs show repeated warnings from PyTorch Geometric:

- `scatter_reduce_cuda does not have a deterministic implementation`

So even with deterministic settings enabled, bitwise GPU reproducibility is not guaranteed.

### 6.8 Why the “0.82” may not be comparable

There are two different numbers:

1. Rescore-stage validation mean:
   - `dispersion_shrinkage` candidate 1 = `0.8223`
2. Official final held-out mean:
   - `subgraph_attention` = `0.8127`

The `0.8223` value was used during selection on the same dataset family and should not be reported as the final benchmark number.

The official final held-out top-3 ranking is only the one in:

- `outputs/model_search_10x5_docker/final_summary.csv`

## 7. Output Bundle

Created bundle:

- `outputs/model_search_10x5_docker/reproduction_bundle/`

Main contents:

- `configs/selected_configs/`
- `search_spaces/`
- `candidate_configs/`
- `splits/repeat_{0..9}/`
- `metrics/`
- `metrics/raw_final_json/`
- `scripts/`
- `logs/`
- `git_state/`
- `provenance/`
- `commands/`

Recommended minimum port into a clean canonical repo:

1. Port the three fixed configs in `configs/selected_configs/`
2. Port the exact split JSONs in `splits/repeat_{0..9}/`
3. Port the run-critical code snapshots in `scripts/`
4. Match the input artifacts documented in `provenance/input_file_inventory.csv`
5. Validate against `metrics/per_fold_metrics.csv` and the raw final JSONs
