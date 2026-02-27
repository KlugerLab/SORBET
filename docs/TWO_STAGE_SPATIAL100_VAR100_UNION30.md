# Two-stage: spatial 100 + variance 100, then response 30 ∪ top 30 from stage 1

## Design (matches your description)

**Stage 1 (leakage-free, train-only per fold):**
- **Top 100 spatially differential:** `spatial_variance` — within-graph variance per marker, averaged across train graphs.
- **Top 100 expression differential:** `variance` — variance of graph-level mean expression across train graphs.
- **Stage-1 output list:** union of the two lists, order = spatial 100 then variance 100, deduplicated (so ≤200 genes).

**Stage 2 (leakage-free, train-only):**
- **Label differential:** top 30 response-differential markers (Mann–Whitney by label on train) **restricted to** the stage-1 pool.
- **Union with top 30 from stage 1:** “top 30 from stage 1” = first 30 markers in the stage-1 ordered list (spatial first, then variance, dedup).
- **Final marker set:** `response_top30 ∪ stage1_first30` → at most **60 markers** per fold.

All steps use **train-only** data (per-fold `train_ids_file`), so the pipeline is leakage-free.

## Implementation

- **Script:** `scripts/run_two_stage_spatial100_var100_union30.py`
- **Setting:** 10 splits (repeat 0..9, fold 0), fixed set2set config, same as optimization experiments.
- **Output:** `outputs/two_stage_spatial100_var100_union30/repeat_*/perf/spatial100_var100_union30_fixed/split_0.json`

## Dependencies

The script calls (from repo root, with `PYTHONPATH=.`):

1. `scripts/compute_differential_markers.py` — modes: `spatial_variance`, `variance`, `response`; supports `--train_ids_file`, `--restrict_to_markers_file`.
2. `scripts/subset_graphs_by_markers.py` — subset graphs to a marker list.
3. `scripts/run_baseline_export_perf.py` — train GNN and export perf (fixed set2set, no validation).

Reference repeat dirs (e.g. `outputs/optimization_experiments`) must contain `data_split.json`, `data_split_no_val.json`, and `fold_*_train_ids.txt`.

## Run status

- The script has been run before; **build** completed once (all 10 repeats) but **training** failed with “can’t open file … run_baseline_export_perf.py” (helper scripts not found in the environment used for the run).
- To run successfully: ensure `compute_differential_markers.py`, `subset_graphs_by_markers.py`, and `run_baseline_export_perf.py` exist under `scripts/`, then from repo root:

  ```bash
  PYTHONPATH=. python scripts/run_two_stage_spatial100_var100_union30.py --reference_dir outputs/optimization_experiments
  ```

  Or with nohup:

  ```bash
  nohup env PYTHONPATH=. python scripts/run_two_stage_spatial100_var100_union30.py --reference_dir outputs/optimization_experiments >> outputs/spatial100_var100_union30_nohup.log 2>&1 &
  ```

## Summary

| Your description | Script implementation |
|------------------|------------------------|
| Top 100 spatially differential | ✓ `spatial_variance` top 100 (train) |
| Top 100 expressed differential | ✓ `variance` top 100 (train) |
| Stage 2: differential between labels | ✓ `response` top 30 restricted to stage-1 pool (train) |
| Union with top 30 from stage-1 output list | ✓ `response_top30 ∪ first_30_from_stage1_ordered_list` |
| Leakage-free | ✓ All steps use `--train_ids_file` per fold |
