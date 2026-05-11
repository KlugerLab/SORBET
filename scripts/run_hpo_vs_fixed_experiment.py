#!/usr/bin/env python3
"""
HPO vs fixed-config experiment: 6 models × 2 modes × 10 repeats.
Models: original 3 (subgraph_gnn_add, set2set, global_mean) + three best
(Set2Set baseline, heuristic uncertainty, soft labels) per THREE_BEST_MODELS_ARCHITECTURE_AND_RECOMMENDATION.md.
Modes: (1) HPO per fold with validation (train 3, val 1, test 1); (2) fixed best config, no validation (train 4, test 1).
"""
import os
import sys
import subprocess
import argparse
import time
import shlex
import json
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

NORMALIZATION = "spanorm_to_range"
# Model keys for output_dirname and fixed_config filenames.
# First 3: original HPO plan; last 3: three best (Set2Set baseline, heuristic, soft labels).
MODELS = [
    ("subgraph_gnn_add", "spanorm_to_range_subgraph_gnn_add"),
    ("set2set", "spanorm_to_range_set2set"),
    ("global_mean", "spanorm_to_range_global_mean"),
    ("set2set", "spanorm_to_range_set2set_baseline"),  # Model 1: no graph loss, mean at eval
    ("set2set", "pdcd1_variant_uncertainty_heuristic"),  # Model 2: graph loss 0.1, weighted_mean
    ("set2set", "pdcd1_variant_soft_labels"),  # Model 3: soft labels, weighted_mean
]
MODES = ["hpo", "fixed"]
N_REPEATS = 10
SPLIT_SEED_BASE = 42
N_FOLDS = 5

MAX_RETRIES = 3
RETRY_DELAY_SEC = 60
OUTPUT_DIR = "hpo_vs_fixed"
FIXED_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "fixed_configs")


def get_gpu_count():
    try:
        import torch
        n = torch.cuda.device_count()
        return max(1, n) if n is not None else 1
    except Exception:
        return 1


def ensure_prereqs(graphs_dir: str, subgraph_masks: str) -> None:
    """Add spanorm, spanorm_to_range; precompute overlap edges."""
    if not os.path.isfile(subgraph_masks):
        raise FileNotFoundError(f"Subgraph masks not found: {subgraph_masks}")
    import SORBET.data_handling as data_handling
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        if "spanorm" not in g.get_node_data_types():
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"), "--graphs_dir", graphs_dir],
                cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
            )
        break
    base = os.path.splitext(os.path.basename(subgraph_masks))[0]
    overlap_path = os.path.join(os.path.dirname(subgraph_masks), f"overlap_edges_{base}.p")
    if not os.path.isfile(overlap_path):
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "compute_subgraph_overlap_edges.py"), "--masks", subgraph_masks, "--out", overlap_path],
            cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
        )
    sample = next((f for f in os.listdir(graphs_dir) if f.endswith(".h5py")), None)
    if sample:
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, sample))
        keys = g.get_node_data_types()
        if "to-range" in keys and "spanorm_to_range" not in keys:
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"),
                 "--graphs_dir", graphs_dir, "--input_key", "to-range", "--output_key", "spanorm_to_range", "--k_hop", "1"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
            )


def create_repeat_dirs(output_dirpath: str, graphs_dirpath: str, n_repeats: int = N_REPEATS, split_seed_base: int = SPLIT_SEED_BASE, n_folds: int = N_FOLDS) -> None:
    """Create repeat_0 .. repeat_{n_repeats-1} with data_split.json (3-way) and data_split_no_val.json (2-way)."""
    import SORBET.data_handling as data_handling
    import SORBET.learning as learning
    graph_label_map = {}
    for fname in os.listdir(graphs_dirpath):
        if not fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(fname)[0]
        g = data_handling.load_omicsgraph(os.path.join(graphs_dirpath, fname))
        graph_label_map[graph_id] = int(np.asarray(g.graph_label).flat[0])
    if not graph_label_map:
        raise ValueError(f"No .h5py graphs found in {graphs_dirpath}; cannot create splits.")
    os.makedirs(output_dirpath, exist_ok=True)
    for i in range(n_repeats):
        repeat_dir = os.path.join(output_dirpath, f"repeat_{i}")
        if os.path.isdir(repeat_dir) and os.path.isfile(os.path.join(repeat_dir, "data_split.json")) and os.path.isfile(os.path.join(repeat_dir, "data_split_no_val.json")):
            continue
        os.makedirs(repeat_dir, exist_ok=True)
        seed = split_seed_base + i
        # 3-way: train, val, test
        split_3way = []
        for train, val, test in learning.stratified_kfold_split(
            graph_label_map, n_folds, include_validation=True, random_state=seed
        ):
            split_3way.append([train, val, test])
        learning.create_data_split_record(split_3way, repeat_dir)
        # 2-way: train, test (same seed, so same graph IDs per fold, just no val holdout)
        split_2way = []
        for train, test in learning.stratified_kfold_split(
            graph_label_map, n_folds, include_validation=False, random_state=seed
        ):
            split_2way.append([train, test])
        no_val_path = os.path.join(repeat_dir, "data_split_no_val.json")
        try:
            with open(no_val_path, "w") as f:
                json.dump(split_2way, f)
        except OSError as e:
            raise IOError(f"Failed to write {no_val_path}: {e}") from e


def run_one_task(task: dict, gpu_id: int, args) -> tuple:
    """Run one (model, mode, repeat) with retries. Same launch pattern as run_overnight_experiments.py.
    Returns (task_name, success, log_path, last_error)."""
    name = task["name"]
    # Keep path short for Ray AF_UNIX limit (107 bytes). Same style as overnight.
    short = f"hvf_{task['output_dirname'][:12]}_r{task['repeat']}_{gpu_id}".replace(" ", "_")
    ray_tmp = os.path.join(args.ray_temp_base, short)
    log_dir = os.path.join(ROOT, args.output_root, OUTPUT_DIR, "experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}_gpu{gpu_id}.log")

    cmd = [
        "python3", os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir", os.path.join(ROOT, args.graphs_dir),
        "--output_dir", os.path.join(ROOT, args.output_root, OUTPUT_DIR),
        "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
        "--normalization_key", NORMALIZATION,
        "--output_dirname", task["output_dirname"],
        "--pooling_fn", task["pooling_fn"],
        "--splits", args.splits,
        "--repeat", str(task["repeat"]),
        "--stage2_readout", args.stage2_readout,
        "--ray_temp_dir", ray_tmp,
    ]
    if task["mode"] == "fixed":
        cmd.extend(["--no_validation", "--fixed_config", task["fixed_config_path"]])
    else:
        cmd.extend(["--n_evals", str(args.n_evals)])
    if args.params_file:
        cmd.extend(["--params_file", args.params_file if os.path.isabs(args.params_file) else os.path.join(ROOT, args.params_file)])
    if getattr(args, "sample_mapping", None) and getattr(args, "clinical_metadata", None):
        sm = args.sample_mapping if os.path.isabs(args.sample_mapping) else os.path.join(ROOT, args.sample_mapping)
        cm = args.clinical_metadata if os.path.isabs(args.clinical_metadata) else os.path.join(ROOT, args.clinical_metadata)
        cmd.extend(["--sample_mapping", sm, "--clinical_metadata", cm])

    # Same as run_overnight_experiments.py: each experiment runs with CUDA_VISIBLE_DEVICES set
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with open(log_path, "w") as logf:
                logf.write(f"[{datetime.now().isoformat()}] {name} on GPU {gpu_id} attempt {attempt}/{MAX_RETRIES}\n")
                logf.write("Command: " + " ".join(cmd) + "\n\n")
                logf.flush()
            # Run with shell redirect so subprocess and any Ray workers open their own fd to log_path (same as overnight)
            redirect_cmd = " ".join(shlex.quote(c) for c in cmd) + " >> " + shlex.quote(log_path) + " 2>&1"
            timeout = args.job_timeout if args.job_timeout > 0 else None
            ret = subprocess.run(
                ["bash", "-c", redirect_cmd],
                cwd=ROOT, env=env, timeout=timeout
            )
            if ret.returncode == 0:
                return (name, True, log_path, None)
            last_error = f"exit code {ret.returncode}"
        except subprocess.TimeoutExpired:
            last_error = "timeout"
            try:
                subprocess.run(["pkill", "-f", ray_tmp], capture_output=True)
            except Exception:
                pass
        except Exception as e:
            last_error = str(e)
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SEC)
    return (name, False, log_path, last_error)


def main():
    ap = argparse.ArgumentParser(description="HPO vs fixed: 3 models × 2 modes × 10 repeats")
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs")
    ap.add_argument("--output_root", default="outputs")
    ap.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    ap.add_argument("--n_evals", type=int, default=50, help="HPO evals per split (hpo mode only)")
    ap.add_argument("--splits", default="all")
    ap.add_argument("--stage2_readout", default="none", choices=("knn", "none"))
    ap.add_argument("--ray_temp_base", default="/tmp/ro")
    ap.add_argument("--job_timeout", type=int, default=0)
    ap.add_argument("--params_file", default=None, help="HPO params JSON; default: cosmx_best_combo_params.json if present")
    ap.add_argument("--n_gpus", type=int, default=None, help="Override number of GPUs/workers (default: auto via torch.cuda.device_count(); use 1 if no GPU)")
    ap.add_argument("--mode", default="all", choices=("all", "hpo", "fixed"), help="Run only HPO tasks, only fixed tasks, or all (default: all)")
    ap.add_argument(
        "--model_keys",
        default="all",
        help=(
            "Comma-separated subset of model keys to run, e.g. "
            "'spanorm_to_range_set2set_baseline,pdcd1_variant_uncertainty_heuristic,pdcd1_variant_soft_labels'. "
            "Default 'all' runs every model in MODELS."
        ),
    )
    ap.add_argument("--sample_mapping", default=None, help="CSV FOV->CPID for soft labels (optional; used by pdcd1_variant_soft_labels)")
    ap.add_argument("--clinical_metadata", default=None, help="CSV with CPID, BEST_RESPONSE_BY_SCAN for soft labels")
    args = ap.parse_args()
    if args.params_file is None:
        best_combo_params = os.path.join(ROOT, "scripts", "cosmx_best_combo_params.json")
        args.params_file = best_combo_params if os.path.isfile(best_combo_params) else ""
    if not args.params_file:
        args.params_file = None

    graphs_dir = os.path.join(ROOT, args.graphs_dir)
    subgraph_masks_path = os.path.join(ROOT, args.subgraph_masks)
    if not os.path.isdir(graphs_dir):
        print(f"ERROR: Graphs dir not found: {graphs_dir}", flush=True)
        sys.exit(1)
    if not os.path.isfile(subgraph_masks_path):
        print(f"ERROR: Subgraph masks not found: {subgraph_masks_path}", flush=True)
        sys.exit(1)

    log_dir = os.path.join(ROOT, args.output_root, OUTPUT_DIR, "experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    main_log = os.path.join(log_dir, "hpo_vs_fixed_main.log")

    def log(msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        print(line, end="", flush=True)
        try:
            with open(main_log, "a") as f:
                f.write(line)
        except Exception:
            pass

    # Mandatory GPU check: ensure at least one worker will see a GPU (same env as run_one_task).
    log("Checking GPU availability (same env as first worker)...")
    check_env = os.environ.copy()
    check_env["CUDA_VISIBLE_DEVICES"] = "0"
    check_env["PYTHONPATH"] = ROOT
    check_cmd = [
        "python3", "-c",
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA not available'; "
        "assert torch.cuda.device_count() >= 1, 'device_count is 0'; "
        "print('GPU check OK:', torch.cuda.get_device_name(0))"
    ]
    try:
        result = subprocess.run(
            check_cmd, cwd=ROOT, env=check_env, capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            log(f"GPU check FAILED. Refusing to run on CPU. Stdout: {result.stdout or '(none)'}")
            log(f"Stderr: {result.stderr or '(none)'}")
            log("Run this script from an environment where GPUs are visible (e.g. same shell where you run run_overnight_experiments.py), or fix CUDA/driver.")
            sys.exit(1)
        log(result.stdout.strip() if result.stdout else "GPU check OK.")
    except subprocess.TimeoutExpired:
        log("GPU check timed out. Exiting.")
        sys.exit(1)
    except Exception as e:
        log(f"GPU check error: {e}. Exiting.")
        sys.exit(1)

    log("Prereqs...")
    try:
        ensure_prereqs(graphs_dir, subgraph_masks_path)
        log("Prereqs OK.")
    except FileNotFoundError as e:
        log(f"ERROR (missing file) during prereqs: {e}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        log(f"ERROR (subprocess failed) during prereqs: {e}")
        sys.exit(1)
    except Exception as e:
        log(f"ERROR during prereqs: {e}")
        sys.exit(1)

    output_dirpath = os.path.join(ROOT, args.output_root, OUTPUT_DIR)
    log(f"Creating {N_REPEATS} repeat dirs (data_split.json + data_split_no_val.json)...")
    try:
        create_repeat_dirs(output_dirpath, graphs_dir, n_repeats=N_REPEATS, split_seed_base=SPLIT_SEED_BASE)
        log("Repeat dirs OK.")
    except (ValueError, OSError) as e:
        log(f"ERROR creating repeat dirs: {e}")
        sys.exit(1)
    except Exception as e:
        log(f"ERROR creating repeat dirs: {e}")
        sys.exit(1)

    modes_to_run = [args.mode] if args.mode != "all" else MODES
    model_key_filter = None
    if args.model_keys and args.model_keys.strip().lower() != "all":
        model_key_filter = {k.strip() for k in args.model_keys.split(",") if k.strip()}
    tasks = []
    for pooling_fn, model_key in MODELS:
        if model_key_filter is not None and model_key not in model_key_filter:
            continue
        fixed_config_path = os.path.join(FIXED_CONFIGS_DIR, f"{model_key}.json")
        for mode in modes_to_run:
            if mode == "fixed" and not os.path.isfile(fixed_config_path):
                log(f"WARNING: fixed config not found {fixed_config_path}; skipping fixed mode for {model_key}")
                continue
            for r in range(N_REPEATS):
                output_dirname = f"{model_key}_{mode}"
                tasks.append({
                    "name": f"{output_dirname}_r{r}",
                    "pooling_fn": pooling_fn,
                    "output_dirname": output_dirname,
                    "repeat": r,
                    "mode": mode,
                    "fixed_config_path": fixed_config_path,
                })

    if not tasks:
        log("ERROR: No tasks to run (e.g. all fixed configs missing?). Exiting.")
        sys.exit(1)

    n_gpus = args.n_gpus if args.n_gpus is not None else get_gpu_count()
    n_gpus = max(1, int(n_gpus))
    log(f"Running {len(tasks)} tasks on {n_gpus} GPU(s) (max_retries={MAX_RETRIES}).")

    results = []
    with ThreadPoolExecutor(max_workers=n_gpus) as executor:
        futures = {}
        for i, task in enumerate(tasks):
            gpu_id = i % n_gpus
            fut = executor.submit(run_one_task, task, gpu_id, args)
            futures[fut] = (task["name"], gpu_id)
        for fut in as_completed(futures):
            name, gpu_id = futures[fut]
            try:
                res_name, success, log_path, err = fut.result()
                results.append((res_name, success, log_path, err))
                status = "OK" if success else f"FAILED ({err})"
                log(f"  {res_name} (GPU {gpu_id}): {status}")
            except Exception as e:
                results.append((name, False, None, str(e)))
                log(f"  {name}: EXCEPTION {e}")

    failed = [(n, e) for n, ok, _, e in results if not ok]
    if failed:
        log(f"Summary: {len(results) - len(failed)}/{len(results)} passed. Failed: {[f[0] for f in failed]}")
        for n, err in failed:
            log(f"  {n}: {err}")
        sys.exit(1)
    log(f"Summary: All {len(results)} tasks passed.")


if __name__ == "__main__":
    main()
