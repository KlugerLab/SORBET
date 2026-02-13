#!/usr/bin/env python3
"""
Run attention-pooling and SpaNorm experiments in a controlled way (one variable at a time)
and distribute them across available GPUs.

Experiments (controlled variable separation):
  - baseline:           global_mean + mnn (reference)
  - attention_simple:   attention_simple + mnn
  - attention_mlp:      attention_mlp + mnn
  - set2set:             set2set + mnn
  - spanorm:             global_mean + spanorm (SpaNorm only)
  - spanorm_attention:  attention_simple + spanorm (SpaNorm + attention)

Prerequisites:
  - data/CosMx/graphs with mnn key (from raw preprocessing)
  - For spanorm experiments: run once: python scripts/add_spanorm_to_graphs.py --graphs_dir data/CosMx/graphs
  - Subgraph masks and folds (created automatically if repeat_0 does not exist)

Usage (from repo root):
  # Use all GPUs (one experiment per GPU)
  PYTHONPATH=. python scripts/run_attention_and_spanorm_experiments.py

  # Limit to first 2 GPUs and 2 evals per split for a quick test
  CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. python scripts/run_attention_and_spanorm_experiments.py --n_evals 4 --splits 0,1

  # Single experiment on GPU 0 (e.g. for debugging)
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_attention_and_spanorm_experiments.py --experiments baseline

  Parallel (each experiment uses a separate Ray temp dir to avoid clashes):
  PYTHONPATH=. python scripts/run_attention_and_spanorm_experiments.py --parallel
"""
import os
import sys
import subprocess
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# One variable changed at a time: pooling vs normalization
EXPERIMENTS = [
    {"name": "baseline", "pooling_fn": "global_mean", "normalization_key": "mnn"},
    {"name": "attention_simple", "pooling_fn": "attention_simple", "normalization_key": "mnn"},
    {"name": "attention_mlp", "pooling_fn": "attention_mlp", "normalization_key": "mnn"},
    {"name": "set2set", "pooling_fn": "set2set", "normalization_key": "mnn"},
    {"name": "spanorm", "pooling_fn": "global_mean", "normalization_key": "spanorm"},
    {"name": "spanorm_attention", "pooling_fn": "attention_simple", "normalization_key": "spanorm"},
]


def get_visible_gpus():
    devs = os.environ.get("CUDA_VISIBLE_DEVICES")
    if devs is not None and devs.strip() != "":
        return [int(x) for x in devs.split(",") if x.strip().isdigit()]
    try:
        import torch
        return list(range(torch.cuda.device_count()))
    except Exception:
        return [0]


def ensure_spanorm_in_graphs(graphs_dir: str) -> bool:
    """If any graph has no 'spanorm' key, run add_spanorm_to_graphs. Return True if spanorm needed."""
    import SORBET.data_handling as data_handling
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        if "spanorm" not in g.get_node_data_types():
            return True
    return False


def run_one_experiment(exp: dict, gpu_id: int, args, ray_temp_dir: str = None) -> tuple:
    """Run one experiment on the given GPU. Returns (exp_name, returncode, log_path).
    When ray_temp_dir is set (e.g. when running in parallel), Ray uses that dir to avoid clashes."""
    name = exp["name"]
    pooling_fn = exp["pooling_fn"]
    norm_key = exp["normalization_key"]
    log_dir = os.path.join(ROOT, args.output_dir, "experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}_gpu{gpu_id}.log")
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir", os.path.join(ROOT, args.graphs_dir),
        "--output_dir", os.path.join(ROOT, args.output_dir),
        "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
        "--normalization_key", norm_key,
        "--output_dirname", name,
        "--pooling_fn", pooling_fn,
        "--n_evals", str(args.n_evals),
        "--splits", args.splits,
        "--repeat", str(args.repeat),
    ]
    if ray_temp_dir:
        cmd.extend(["--ray_temp_dir", ray_temp_dir])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT
    with open(log_path, "w") as logf:
        logf.write(f"Experiment: {name} (pooling={pooling_fn}, norm={norm_key}) on GPU {gpu_id}\n")
        logf.write("Command: " + " ".join(cmd) + "\n\n")
        logf.flush()
        ret = subprocess.run(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
    return (name, ret.returncode, log_path)


def main():
    ap = argparse.ArgumentParser(description="Run attention/SpaNorm experiments across GPUs")
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs", help="Graphs directory")
    ap.add_argument("--output_dir", default="outputs/cosmx_training", help="Experiment output root")
    ap.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    ap.add_argument("--n_evals", type=int, default=25, help="Hyperparameter evals per split")
    ap.add_argument("--splits", default="all", help="Comma split indices or 'all'")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--experiments", default=None, help="Comma-separated experiment names to run (default: all)")
    ap.add_argument("--sequential", action="store_true", help="Run experiments one after another (avoids Ray conflicts; default if not set)")
    ap.add_argument("--parallel", action="store_true", help="Run experiments in parallel (one per GPU; can cause Ray conflicts)")
    args = ap.parse_args()

    graphs_dir = os.path.join(ROOT, args.graphs_dir)
    if not os.path.isdir(graphs_dir):
        print(f"Graphs dir not found: {graphs_dir}")
        sys.exit(1)

    # Ensure spanorm key exists if we run any spanorm experiment
    experiments = EXPERIMENTS
    if args.experiments:
        want = set(x.strip() for x in args.experiments.split(","))
        experiments = [e for e in EXPERIMENTS if e["name"] in want]
        if len(experiments) == 0:
            print("No matching experiments. Choose from:", [e["name"] for e in EXPERIMENTS])
            sys.exit(1)
    needs_spanorm = any(e["normalization_key"] == "spanorm" for e in experiments)
    if needs_spanorm and ensure_spanorm_in_graphs(graphs_dir):
        print("Adding spanorm key to graphs (one-time)...")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"), "--graphs_dir", graphs_dir],
            cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT}
        )

    gpus = get_visible_gpus()
    if len(gpus) == 0:
        gpus = [0]
    run_parallel = getattr(args, "parallel", False)
    # Use short path for Ray temp dirs (AF_UNIX socket path limit is 107 bytes)
    ray_tmp_base = os.path.join("/tmp", "ray_sorbet")
    if run_parallel:
        print(f"Running {len(experiments)} experiments in parallel on GPUs: {gpus} (each Ray uses a separate temp dir under {ray_tmp_base})")
    else:
        print(f"Running {len(experiments)} experiments sequentially on GPU {gpus[0]}.")

    results = []
    if run_parallel:
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            for wave_start in range(0, len(experiments), len(gpus)):
                wave = experiments[wave_start : wave_start + len(gpus)]
                futures = {
                    ex.submit(
                        run_one_experiment, exp, gpus[i], args,
                        ray_temp_dir=os.path.join(ray_tmp_base, f"{exp['name']}_{gpus[i]}")
                    ): exp["name"]
                    for i, exp in enumerate(wave)
                }
                for fut in as_completed(futures):
                    name, ret, log_path = fut.result()
                    results.append((name, ret, log_path))
                    print(f"  {name}: exit {ret} (log: {log_path})")
    else:
        for i, exp in enumerate(experiments):
            gpu_id = gpus[i % len(gpus)]
            name, ret, log_path = run_one_experiment(exp, gpu_id, args, ray_temp_dir=None)
            results.append((name, ret, log_path))
            print(f"  {name}: exit {ret} (log: {log_path})")

    failed = [(n, r, p) for n, r, p in results if r != 0]
    if failed:
        print("\nFailed (continuing anyway; two-stage will skip these):", [f[0] for f in failed])
        for n, r, p in failed:
            print(f"  {n}: log {p}")
    else:
        print("\nAll experiments finished successfully.")
    print("Perf JSONs: {}/repeat_{}/perf/<name>/".format(args.output_dir, args.repeat))


if __name__ == "__main__":
    main()
