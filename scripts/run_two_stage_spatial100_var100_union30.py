#!/usr/bin/env python3
"""
Two-stage marker selection (leakage-free, train-only per fold):

  Stage 1: Union of
    - Top 100 spatially differential (spatial_variance: within-graph variance)
    - Top 100 expression differential (variance: graph-level mean variance across graphs)
  Stage 2: Union of
    - Top 30 response-differential (Mann-Whitney by label) restricted to stage-1 pool
    - First 30 markers from the stage-1 output list (order: spatial 100 then variance 100, dedup)

So final set = at most 60 markers (response_top30 ∪ stage1_first30), all leakage-free per fold.

Same setting as optimization experiments: 10 splits (repeat 0..9, fold 0), fixed set2set config.
Requires: compute_differential_markers.py, subset_graphs_by_markers.py, run_baseline_export_perf.py,
  and reference repeat dirs (e.g. outputs/diff_preprocessing_comparison or outputs/optimization_experiments)
  with data_split.json, data_split_no_val.json, fold_*_train_ids.txt.

Usage (from repo root):
  PYTHONPATH=. python scripts/run_two_stage_spatial100_var100_union30.py --reference_dir outputs/optimization_experiments
  nohup env PYTHONPATH=. python scripts/run_two_stage_spatial100_var100_union30.py --reference_dir outputs/optimization_experiments >> outputs/spatial100_var100_union30_nohup.log 2>&1 &
"""
import os
import sys
import json
import subprocess
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

N_REPEATS = 10
N_FOLDS = 5
STAGE1_SPATIAL_N = 100
STAGE1_VAR_N = 100
STAGE2_RESPONSE_N = 30
STAGE1_TOP30_N = 30

FULL_GRAPHS_DIR = os.path.join(ROOT, "data", "CosMx", "graphs")
SUBGRAPH_MASKS = os.path.join(ROOT, "data", "CosMx", "subgraph_masks", "microenvironment_Mean.S100B_10_50_0.p")
FIXED_CONFIG = os.path.join(ROOT, "scripts", "fixed_configs", "spanorm_to_range_set2set.json")
OUTPUT_DIR = "outputs/two_stage_spatial100_var100_union30"
SCHEME_ID = "spatial100_var100_union30"
TRAIN_TIMEOUT = 900
BUILD_TIMEOUT = 600


def get_gpu_count():
    try:
        import torch
        n = torch.cuda.device_count()
        return max(1, n) if n is not None else 1
    except Exception:
        return 1


def run_markers(args_list, description, log_fn, timeout=300):
    ret = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "compute_differential_markers.py")] + args_list,
        cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=timeout,
    )
    if ret.returncode != 0:
        raise RuntimeError(f"{description} failed: {ret.stderr or ret.stdout}")


def load_markers(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def ensure_prereqs(graphs_dir, subgraph_masks_path):
    import SORBET.data_handling as data_handling
    if not os.path.isfile(subgraph_masks_path):
        raise FileNotFoundError(f"Subgraph masks not found: {subgraph_masks_path}")
    graphs_list = [f for f in os.listdir(graphs_dir) if f.endswith(".h5py")]
    if not graphs_list:
        raise ValueError(f"No .h5py in {graphs_dir}")
    g = data_handling.load_omicsgraph(os.path.join(graphs_dir, graphs_list[0]))
    if "spanorm" not in g.get_node_data_types():
        ret = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"), "--graphs_dir", graphs_dir],
            cwd=ROOT, check=False, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=300,
        )
        if ret.returncode != 0:
            raise RuntimeError(f"add_spanorm failed: {ret.stderr or ret.stdout}")
    base = os.path.splitext(os.path.basename(subgraph_masks_path))[0]
    overlap_path = os.path.join(os.path.dirname(subgraph_masks_path), f"overlap_edges_{base}.p")
    if not os.path.isfile(overlap_path):
        ret = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "compute_subgraph_overlap_edges.py"), "--masks", subgraph_masks_path, "--out", overlap_path],
            cwd=ROOT, check=False, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=120,
        )
        if ret.returncode != 0:
            raise RuntimeError(f"compute_subgraph_overlap_edges failed: {ret.stderr or ret.stdout}")
    g = data_handling.load_omicsgraph(os.path.join(graphs_dir, graphs_list[0]))
    keys = g.get_node_data_types()
    if "to-range" in keys and "spanorm_to_range" not in keys:
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"),
             "--graphs_dir", graphs_dir, "--input_key", "to-range", "--output_key", "spanorm_to_range", "--k_hop", "1"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, timeout=300,
        )


def build_one_repeat(r, output_dirpath, reference_dirpath, full_graphs_abs, subgraph_masks_path, log_fn):
    """Build spatial100_var100_union30 marker set and graph dirs for one repeat (all 5 folds)."""
    repeat_dir = os.path.join(output_dirpath, f"repeat_{r}")
    ref_repeat = os.path.join(reference_dirpath, f"repeat_{r}")
    os.makedirs(repeat_dir, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": ROOT}

    for fn in ["data_split.json", "data_split_no_val.json"]:
        src = os.path.join(ref_repeat, fn)
        dst = os.path.join(repeat_dir, fn)
        if os.path.isfile(src):
            if not os.path.isfile(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                import shutil
                shutil.copy2(src, dst)
    with open(os.path.join(repeat_dir, "data_split.json")) as f:
        split_3way = json.load(f)
    for f in range(N_FOLDS):
        train_ids_file = os.path.join(repeat_dir, f"fold_{f}_train_ids.txt")
        if not os.path.isfile(train_ids_file):
            with open(train_ids_file, "w") as tf:
                for gid in split_3way[f][0]:
                    tf.write(gid + "\n")

    fold_dirs = []
    for f in range(N_FOLDS):
        train_ids_file = os.path.join(repeat_dir, f"fold_{f}_train_ids.txt")
        # Stage 1a: top 100 spatial_variance (train)
        spatial_file = os.path.join(repeat_dir, f"stage1_spatial100_fold_{f}.txt")
        if not os.path.isfile(spatial_file):
            run_markers([
                "--graphs_dir", full_graphs_abs, "--output_file", os.path.abspath(spatial_file),
                "--top_n", str(STAGE1_SPATIAL_N), "--mode", "spatial_variance", "--train_ids_file", os.path.abspath(train_ids_file),
            ], f"stage1 spatial100 r{r} f{f}", log_fn)
        # Stage 1b: top 100 variance (train)
        var_file = os.path.join(repeat_dir, f"stage1_var100_fold_{f}.txt")
        if not os.path.isfile(var_file):
            run_markers([
                "--graphs_dir", full_graphs_abs, "--output_file", os.path.abspath(var_file),
                "--top_n", str(STAGE1_VAR_N), "--mode", "variance", "--train_ids_file", os.path.abspath(train_ids_file),
            ], f"stage1 var100 r{r} f{f}", log_fn)
        # Stage 1 union: spatial 100 then var 100, dedup (order preserved)
        spatial_list = load_markers(spatial_file)
        var_list = load_markers(var_file)
        seen = set()
        stage1_ordered = []
        for m in spatial_list + var_list:
            if m not in seen:
                seen.add(m)
                stage1_ordered.append(m)
        stage1_file = os.path.join(repeat_dir, f"{SCHEME_ID}_fold_{f}_stage1_union.txt")
        with open(stage1_file, "w") as sf:
            sf.write("\n".join(stage1_ordered) + "\n")
        # First 30 from stage-1 list
        stage1_top30 = stage1_ordered[:STAGE1_TOP30_N]
        # Stage 2: top 30 response (train) restricted to stage-1
        response30_file = os.path.join(repeat_dir, f"{SCHEME_ID}_fold_{f}_response30.txt")
        if not os.path.isfile(response30_file):
            run_markers([
                "--graphs_dir", full_graphs_abs, "--output_file", os.path.abspath(response30_file),
                "--top_n", str(STAGE2_RESPONSE_N), "--mode", "response", "--train_ids_file", os.path.abspath(train_ids_file),
                "--restrict_to_markers_file", os.path.abspath(stage1_file),
            ], f"stage2 response30 r{r} f{f}", log_fn)
        response30_list = load_markers(response30_file)
        # Final = union(response_top30, first 30 from stage1)
        final_set = list(dict.fromkeys(response30_list + stage1_top30))
        final_file = os.path.join(repeat_dir, f"{SCHEME_ID}_fold_{f}_markers.txt")
        with open(final_file, "w") as mf:
            mf.write("\n".join(final_set) + "\n")
        # Subset graphs
        fold_graphs = os.path.join(repeat_dir, f"{SCHEME_ID}_fold_{f}_graphs_differential")
        if not os.path.isdir(fold_graphs) or not any(x.endswith(".h5py") for x in os.listdir(fold_graphs)):
            subset_script = os.path.join(ROOT, "scripts", "subset_graphs_by_markers.py")
            if not os.path.isfile(subset_script):
                raise FileNotFoundError(f"subset_graphs_by_markers.py not found at {subset_script}")
            ret = subprocess.run(
                [sys.executable, subset_script,
                 "--graphs_dir", full_graphs_abs, "--markers_file", os.path.abspath(final_file), "--output_dir", os.path.abspath(fold_graphs)],
                cwd=ROOT, check=False, env=env, capture_output=True, text=True, timeout=BUILD_TIMEOUT,
            )
            if ret.returncode != 0:
                raise RuntimeError(f"subset_graphs r{r} f{f}: {ret.stderr or ret.stdout}")
        ensure_prereqs(os.path.abspath(fold_graphs), subgraph_masks_path)
        fold_dirs.append(os.path.abspath(fold_graphs))
    with open(os.path.join(repeat_dir, f"{SCHEME_ID}_graphs_by_split.json"), "w") as bf:
        json.dump(fold_dirs, bf)


def run_one_train(r, f, gpu_id, output_dir_abs, log_fn):
    name = f"{SCHEME_ID}_r{r}_f{f}"
    repeat_dir = os.path.join(output_dir_abs, f"repeat_{r}")
    graphs_by_split = os.path.join(repeat_dir, f"{SCHEME_ID}_graphs_by_split.json")
    if not os.path.isfile(graphs_by_split):
        return (name, False, f"Missing {graphs_by_split}")
    env = {**os.environ, "PYTHONPATH": ROOT, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir", FULL_GRAPHS_DIR,
        "--graphs_dir_by_split_json", graphs_by_split,
        "--output_dir", output_dir_abs,
        "--subgraph_masks", SUBGRAPH_MASKS,
        "--normalization_key", "spanorm_to_range",
        "--output_dirname", f"{SCHEME_ID}_fixed",
        "--pooling_fn", "set2set",
        "--splits", str(f),
        "--repeat", str(r),
        "--no_validation", "--fixed_config", FIXED_CONFIG,
        "--stage2_readout", "none",
    ]
    try:
        ret = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TRAIN_TIMEOUT)
        if ret.returncode == 0:
            log_fn(f"  {name} (GPU {gpu_id}): OK")
            return (name, True, None)
        return (name, False, ret.stderr or ret.stdout)
    except subprocess.TimeoutExpired:
        return (name, False, "timeout")
    except Exception as e:
        return (name, False, str(e))


def auroc_from_split_json(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, list) and len(data) >= 1 and isinstance(data[0], (list, tuple)) and len(data[0]) >= 4:
        return float(data[0][3])
    return None


def main():
    ap = argparse.ArgumentParser(description="Two-stage: spatial100 ∪ var100, then response30 ∪ first30 from stage1 (leakage-free)")
    ap.add_argument("--reference_dir", default="outputs/optimization_experiments", help="Repeat dirs with data_split and fold_*_train_ids")
    ap.add_argument("--output_root", default="outputs")
    ap.add_argument("--keep_graph_dirs", action="store_true", help="Keep *_graphs and *_graphs_differential dirs after training (default: delete to save space)")
    ap.add_argument("--n_gpus", type=int, default=None)
    ap.add_argument("--n_cpus", type=int, default=None)
    args = ap.parse_args()

    output_dir_abs = os.path.join(ROOT, args.output_root, os.path.basename(OUTPUT_DIR))
    reference_dir_abs = os.path.join(ROOT, args.reference_dir) if not os.path.isabs(args.reference_dir) else args.reference_dir
    full_graphs_abs = os.path.abspath(FULL_GRAPHS_DIR)
    log_dir = os.path.join(output_dir_abs, "experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    main_log = os.path.join(log_dir, "spatial100_var100_union30_main.log")
    log_lock = threading.Lock()

    def log(msg):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        print(line, end="", flush=True)
        with log_lock:
            try:
                with open(main_log, "a") as f:
                    f.write(line)
                    f.flush()
            except Exception:
                pass

    if not os.path.isdir(full_graphs_abs):
        log(f"ERROR: Full graphs dir not found: {full_graphs_abs}")
        sys.exit(1)
    if not os.path.isfile(SUBGRAPH_MASKS):
        log(f"ERROR: Subgraph masks not found: {SUBGRAPH_MASKS}")
        sys.exit(1)
    if not os.path.isfile(FIXED_CONFIG):
        log(f"ERROR: Fixed config not found: {FIXED_CONFIG}")
        sys.exit(1)
    if not os.path.isdir(reference_dir_abs):
        log(f"ERROR: Reference dir not found: {reference_dir_abs}")
        sys.exit(1)

    # 10 splits: repeat 0..9, fold 0
    selected_splits = [(r, 0) for r in range(N_REPEATS)]
    log(f"Building and training for {len(selected_splits)} splits: {selected_splits}")

    # Build (parallel over repeats)
    n_cpus = max(1, args.n_cpus or (os.cpu_count() or 8))
    try:
        with ThreadPoolExecutor(max_workers=min(N_REPEATS, n_cpus)) as ex:
            def do(r):
                try:
                    log(f"  Build repeat_{r} ...")
                    build_one_repeat(r, output_dir_abs, reference_dir_abs, full_graphs_abs, SUBGRAPH_MASKS, log)
                    log(f"  repeat_{r} done.")
                    return (r, None)
                except Exception as e:
                    return (r, e)
            for fut in as_completed({ex.submit(do, r): r for r in range(N_REPEATS)}):
                rep_r, err = fut.result()
                if err is not None:
                    log(f"ERROR: Build failed repeat_{rep_r}: {err}")
                    sys.exit(1)
    except Exception as e:
        log(f"ERROR: Build failed: {e}")
        sys.exit(1)

    # Train (parallel over GPUs)
    n_gpus = max(1, args.n_gpus if args.n_gpus is not None else get_gpu_count())
    tasks = [(r, f) for r, f in selected_splits]
    log(f"Running {len(tasks)} training tasks on {n_gpus} GPU(s) ...")
    results = []
    with ThreadPoolExecutor(max_workers=min(n_gpus, len(tasks))) as ex:
        futures = {ex.submit(run_one_train, r, f, i % n_gpus, output_dir_abs, log): (r, f) for i, (r, f) in enumerate(tasks)}
        for fut in as_completed(futures):
            try:
                res = fut.result()
                results.append(res)
            except Exception as e:
                r, f = futures[fut]
                results.append((f"{SCHEME_ID}_r{r}_f{f}", False, str(e)))
                log(f"  {SCHEME_ID}_r{r}_f{f}: EXCEPTION {e}")

    failed = [r for r in results if not r[1]]
    if failed:
        log(f"Summary: {len(results) - len(failed)}/{len(results)} passed. Failed: {[f[0] for f in failed]}")
        for name, _, err in failed:
            log(f"  {name}: {err}")
        sys.exit(1)
    log(f"Summary: All {len(results)} tasks passed.")
    aurocs = []
    for r, f in selected_splits:
        path = os.path.join(output_dir_abs, f"repeat_{r}", "perf", f"{SCHEME_ID}_fixed", f"split_{f}.json")
        if os.path.isfile(path):
            a = auroc_from_split_json(path)
            if a is not None:
                aurocs.append(a)
    mean_a = sum(aurocs) / len(aurocs) if aurocs else float("nan")
    log(f"AUROC (graph-level test): mean = {mean_a:.4f}  (n={len(aurocs)})")

    # Delete heavy graph dirs to save space (splits, marker lists, perf kept)
    if not args.keep_graph_dirs:
        _delete_graph_dirs_under(output_dir_abs, log)


def _delete_graph_dirs_under(root: str, log_fn):
    """Remove all *_graphs and *_graphs_differential dirs under root. Keeps splits, marker lists, perf."""
    import shutil
    removed = 0
    for dirpath, dirnames, _ in os.walk(root, topdown=False):
        for d in dirnames:
            if d.endswith("_graphs") or d.endswith("_graphs_differential"):
                path = os.path.join(dirpath, d)
                if os.path.isdir(path):
                    try:
                        shutil.rmtree(path)
                        removed += 1
                        log_fn(f"  Removed {path}")
                    except OSError as e:
                        log_fn(f"  Warning: could not remove {path}: {e}")
    if removed:
        log_fn(f"Cleaned {removed} graph dirs under {root}.")


if __name__ == "__main__":
    main()
