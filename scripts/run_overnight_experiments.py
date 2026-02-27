#!/usr/bin/env python3
"""
Overnight experiments driver: learned aggregators + SpaNorm variations.
Uses all available GPUs in parallel, with retries and error handling.

- Learned aggregators: subgraph_gnn, multi_head_attention, set2set, attention_mlp, attention_simple, global_mean (spanorm)
- SpaNorm variations: spanorm, spanorm_to_range, spanorm_k2 (global_mean)

Each experiment runs as a separate process with CUDA_VISIBLE_DEVICES set; Ray uses a unique temp dir per process.
"""
import os
import sys
import subprocess
import argparse
import time
import shlex
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Learned aggregators (pooling_fn, normalization_key=spanorm)
AGGREGATOR_EXPERIMENTS = [
    {"name": "subgraph_gnn", "pooling_fn": "subgraph_gnn", "output_dir": "learned_aggregators_full"},
    {"name": "multi_head_attention", "pooling_fn": "multi_head_attention", "output_dir": "learned_aggregators_full"},
    {"name": "set2set", "pooling_fn": "set2set", "output_dir": "learned_aggregators_full"},
    {"name": "attention_mlp", "pooling_fn": "attention_mlp", "output_dir": "learned_aggregators_full"},
    {"name": "attention_simple", "pooling_fn": "attention_simple", "output_dir": "learned_aggregators_full"},
    {"name": "global_mean", "pooling_fn": "global_mean", "output_dir": "learned_aggregators_full"},
]

# SpaNorm variations (normalization_key, pooling=global_mean)
SPANORM_EXPERIMENTS = [
    {"name": "spanorm", "normalization_key": "spanorm", "output_dir": "spanorm_variations"},
    {"name": "spanorm_to_range", "normalization_key": "spanorm_to_range", "output_dir": "spanorm_variations"},
    {"name": "spanorm_k2", "normalization_key": "spanorm_k2", "output_dir": "spanorm_variations"},
]

MAX_RETRIES = 3
RETRY_DELAY_SEC = 60


def get_gpu_count():
    try:
        import torch
        n = torch.cuda.device_count()
        return max(1, n) if n is not None else 1
    except Exception:
        return 1


def ensure_prereqs(graphs_dir: str, subgraph_masks: str) -> None:
    """Add spanorm to graphs if needed; precompute overlap edges; add spanorm variants."""
    import SORBET.data_handling as data_handling
    # Spanorm
    need_spanorm = False
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        if "spanorm" not in g.get_node_data_types():
            need_spanorm = True
            break
    if need_spanorm:
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"), "--graphs_dir", graphs_dir],
            cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
        )
    # Overlap edges for subgraph_gnn
    base = os.path.splitext(os.path.basename(subgraph_masks))[0]
    overlap_path = os.path.join(os.path.dirname(subgraph_masks), f"overlap_edges_{base}.p")
    if not os.path.isfile(overlap_path):
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "compute_subgraph_overlap_edges.py"), "--masks", subgraph_masks, "--out", overlap_path],
            cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
        )
    # Spanorm variants: spanorm_k2 (mnn, k_hop=2), spanorm_to_range (to-range) if to-range exists
    sample = next((f for f in os.listdir(graphs_dir) if f.endswith(".h5py")), None)
    if sample:
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, sample))
        keys = g.get_node_data_types()
        if "spanorm_k2" not in keys:
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"),
                 "--graphs_dir", graphs_dir, "--input_key", "mnn", "--output_key", "spanorm_k2", "--k_hop", "2"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
            )
        if "to-range" in keys and "spanorm_to_range" not in keys:
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"),
                 "--graphs_dir", graphs_dir, "--input_key", "to-range", "--output_key", "spanorm_to_range", "--k_hop", "1"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True
            )


def run_one_experiment(task: dict, gpu_id: int, args) -> tuple:
    """Run a single experiment with retries. Returns (task_name, success, log_path, last_error)."""
    name = task["name"]
    out_dir = task["output_dir"]
    # Keep path short for Ray AF_UNIX limit (107 bytes). Use short suffixes.
    short_name = (out_dir[:4] + "_" + name[:12] + "_" + str(gpu_id)).replace(" ", "_")
    ray_tmp = os.path.join(args.ray_temp_base, short_name)
    log_dir = os.path.join(ROOT, args.output_root, out_dir, "experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}_gpu{gpu_id}.log")

    if "pooling_fn" in task:
        cmd = [
            sys.executable, os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
            "--graphs_dir", os.path.join(ROOT, args.graphs_dir),
            "--output_dir", os.path.join(ROOT, args.output_root, out_dir),
            "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
            "--normalization_key", "spanorm",
            "--output_dirname", name,
            "--pooling_fn", task["pooling_fn"],
        ]
    else:
        cmd = [
            sys.executable, os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
            "--graphs_dir", os.path.join(ROOT, args.graphs_dir),
            "--output_dir", os.path.join(ROOT, args.output_root, out_dir),
            "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
            "--normalization_key", task["normalization_key"],
            "--output_dirname", name,
            "--pooling_fn", "global_mean",
        ]
    cmd.extend([
        "--n_evals", str(args.n_evals),
        "--splits", args.splits,
        "--repeat", str(args.repeat),
        "--stage2_readout", args.stage2_readout,
        "--ray_temp_dir", ray_tmp,
    ])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT

    # Write header ourselves; run child with shell redirect so child (and Ray workers) own the log fd
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with open(log_path, "w") as logf:
                logf.write(f"[{datetime.now().isoformat()}] {name} on GPU {gpu_id} attempt {attempt}/{MAX_RETRIES}\n")
                logf.write("Command: " + " ".join(cmd) + "\n\n")
                logf.flush()
            # Run with shell redirect so subprocess and any Ray workers open their own fd to log_path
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
    ap = argparse.ArgumentParser(description="Overnight experiments: all GPUs, retries, error handling")
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs")
    ap.add_argument("--output_root", default="outputs", help="Root for learned_aggregators_full and spanorm_variations")
    ap.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    ap.add_argument("--n_evals", type=int, default=25)
    ap.add_argument("--splits", default="all")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--stage2_readout", default="none", choices=("knn", "none"))
    ap.add_argument("--ray_temp_base", default="/tmp/ro", help="Base for Ray temp dirs (keep short: AF_UNIX path limit 107 bytes)")
    ap.add_argument("--job_timeout", type=int, default=0, help="Per-experiment timeout seconds (0 = no limit)")
    ap.add_argument("--skip_spanorm", action="store_true", help="Skip SpaNorm variation experiments")
    ap.add_argument("--skip_aggregators", action="store_true", help="Skip learned-aggregator experiments")
    args = ap.parse_args()

    graphs_dir = os.path.join(ROOT, args.graphs_dir)
    if not os.path.isdir(graphs_dir):
        print(f"ERROR: Graphs dir not found: {graphs_dir}", flush=True)
        sys.exit(1)

    log_root = os.path.join(ROOT, args.output_root, "experiment_logs")
    os.makedirs(log_root, exist_ok=True)
    main_log_path = os.path.join(log_root, "overnight_main.log")

    def log_main(msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}\n"
        print(line, end="", flush=True)
        try:
            with open(main_log_path, "a") as f:
                f.write(line)
        except Exception:
            pass

    log_main("Starting overnight experiments (prereqs check)...")
    try:
        ensure_prereqs(graphs_dir, os.path.join(ROOT, args.subgraph_masks))
        log_main("Prereqs OK.")
    except Exception as e:
        log_main(f"ERROR during prereqs: {e}")
        sys.exit(1)

    tasks = []
    if not args.skip_aggregators:
        for e in AGGREGATOR_EXPERIMENTS:
            tasks.append(e)
    if not args.skip_spanorm:
        # Skip spanorm_to_range if graphs lack to-range
        try:
            import SORBET.data_handling as data_handling
            has_to_range = any(
                "to-range" in data_handling.load_omicsgraph(os.path.join(graphs_dir, f)).get_node_data_types()
                for f in os.listdir(graphs_dir) if f.endswith(".h5py")
            )
        except Exception:
            has_to_range = False
        for e in SPANORM_EXPERIMENTS:
            if e["normalization_key"] == "spanorm_to_range" and not has_to_range:
                log_main(f"Skipping {e['name']}: no to-range key in graphs.")
                continue
            tasks.append(e)

    if not tasks:
        log_main("No experiments to run.")
        sys.exit(0)

    n_gpus = get_gpu_count()
    log_main(f"Running {len(tasks)} experiments on {n_gpus} GPU(s) (max_retries={MAX_RETRIES}).")

    results = []
    with ThreadPoolExecutor(max_workers=n_gpus) as executor:
        futures = {}
        for i, task in enumerate(tasks):
            gpu_id = i % n_gpus
            fut = executor.submit(run_one_experiment, task, gpu_id, args)
            futures[fut] = (task["name"], gpu_id)
        for fut in as_completed(futures):
            name, gpu_id = futures[fut]
            try:
                res_name, success, log_path, err = fut.result()
                results.append((res_name, success, log_path, err))
                status = "OK" if success else f"FAILED ({err})"
                log_main(f"  {res_name} (GPU {gpu_id}): {status}")
            except Exception as e:
                results.append((name, False, None, str(e)))
                log_main(f"  {name}: EXCEPTION {e}")

    failed = [(n, e) for n, ok, _, e in results if not ok]
    if failed:
        log_main(f"Summary: {len(results) - len(failed)}/{len(results)} passed. Failed: {[f[0] for f in failed]}")
        for n, err in failed:
            log_main(f"  {n}: {err}")
        sys.exit(1)
    log_main(f"Summary: All {len(results)} experiments passed.")


if __name__ == "__main__":
    main()
