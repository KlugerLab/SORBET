#!/usr/bin/env python3
"""
Master experiment: compare all implemented methods with proper hyperparameter tuning
on the SAME 5-fold split. Uses fixed config set for fair comparison across methods.

Validation set is used for:
  - Selecting best from fixed config set (epochs, lr, dropout, λ when applicable)
  - Early stopping during training

Methods compared (fixed config HPO, λ tuned when applicable):
  - baseline:           global_mean + mnn, λ=0, BCE
  - graph_loss:         global_mean + mnn, λ tuned ∈ {0.2,0.3,0.5,0.7}, BCE
  - baseline_sce:       global_mean + mnn, λ=0, SCE
  - graph_loss_sce:     global_mean + mnn, λ tuned ∈ {0.2,0.3,0.5,0.7}, SCE
  - attention_simple:   attention_simple + mnn, λ=0
  - attention_mlp:      attention_mlp + mnn, λ=0
  - set2set:            set2set + mnn, λ=0
  - spanorm:            global_mean + spanorm, λ=0
  - spanorm_attention:  attention_simple + spanorm, λ=0
  - baseline_novae:     global_mean + novae (64-d embeddings), λ=0

Prerequisites:
  - data/CosMx/graphs with mnn key
  - For spanorm: python scripts/add_spanorm_to_graphs.py --graphs_dir data/CosMx/graphs
  - For baseline_novae: python scripts/run_novae_and_write_key.py --graphs_dir data/CosMx/graphs

Usage (from repo root):
  PYTHONPATH=. python scripts/run_master_experiment.py --parallel
"""
import os
import sys
import json
import argparse
import subprocess
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import SORBET.data_handling as data_handling
import SORBET.learning as learning

METHODS = [
    {"name": "baseline", "pooling_fn": "global_mean", "normalization_key": "mnn",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "graph_loss", "pooling_fn": "global_mean", "normalization_key": "mnn",
     "graph_loss_weight": "0.2,0.3,0.5,0.7", "subgraph_loss_type": "bce"},
    {"name": "baseline_sce", "pooling_fn": "global_mean", "normalization_key": "mnn",
     "graph_loss_weight": "0", "subgraph_loss_type": "sce"},
    {"name": "graph_loss_sce", "pooling_fn": "global_mean", "normalization_key": "mnn",
     "graph_loss_weight": "0.2,0.3,0.5,0.7", "subgraph_loss_type": "sce"},
    {"name": "attention_simple", "pooling_fn": "attention_simple", "normalization_key": "mnn",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "attention_mlp", "pooling_fn": "attention_mlp", "normalization_key": "mnn",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "set2set", "pooling_fn": "set2set", "normalization_key": "mnn",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "spanorm", "pooling_fn": "global_mean", "normalization_key": "spanorm",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "spanorm_attention", "pooling_fn": "attention_simple", "normalization_key": "spanorm",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    {"name": "baseline_novae", "pooling_fn": "global_mean", "normalization_key": "novae",
     "graph_loss_weight": "0", "subgraph_loss_type": "bce"},
    # Next-combination experiments (1–3 from PERF_SUMMARY analysis)
    {"name": "spanorm_graph_loss", "pooling_fn": "global_mean", "normalization_key": "spanorm",
     "graph_loss_weight": "0.2,0.3,0.5,0.7", "subgraph_loss_type": "bce"},
    {"name": "attention_mlp_graph_loss", "pooling_fn": "attention_mlp", "normalization_key": "mnn",
     "graph_loss_weight": "0.2,0.3,0.5,0.7", "subgraph_loss_type": "bce"},
    {"name": "spanorm_sce", "pooling_fn": "global_mean", "normalization_key": "spanorm",
     "graph_loss_weight": "0", "subgraph_loss_type": "sce"},
]


def get_visible_gpus():
    devs = os.environ.get("CUDA_VISIBLE_DEVICES")
    if devs and devs.strip():
        return [int(x) for x in devs.split(",") if x.strip().isdigit()]
    try:
        import torch
        return list(range(torch.cuda.device_count()))
    except Exception:
        return [0]


def ensure_spanorm_in_graphs(graphs_dir: str) -> bool:
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        if "spanorm" not in g.get_node_data_types():
            return True
    return False


def ensure_novae_in_graphs(graphs_dir: str) -> bool:
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        if "novae" not in g.get_node_data_types():
            return False
    return True


def run_one_method(method: dict, gpu_id: int, args, ray_temp_dir: str = None, max_retries: int = 2) -> tuple:
    """Run one method; on non-zero exit retry up to max_retries times (so max_retries+1 attempts total)."""
    name = method["name"]
    log_dir = os.path.join(ROOT, args.output_dir, "master_experiment_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}_gpu{gpu_id}.log")
    perf_subdir = os.path.join("master_experiment", name)
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir", os.path.join(ROOT, args.graphs_dir),
        "--output_dir", os.path.join(ROOT, args.output_dir),
        "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
        "--normalization_key", method["normalization_key"],
        "--output_dirname", perf_subdir,
        "--pooling_fn", method["pooling_fn"],
        "--graph_loss_weight", method["graph_loss_weight"],
        "--subgraph_loss_type", method["subgraph_loss_type"],
        "--n_evals", str(args.n_evals),
        "--splits", args.splits,
        "--repeat", str(args.repeat),
        "--split_seed", str(args.split_seed),
        "--stage2_readout", "none",
    ]
    if args.params_file:
        cmd.extend(["--params_file", os.path.join(ROOT, args.params_file)])
    if ray_temp_dir:
        cmd.extend(["--ray_temp_dir", ray_temp_dir])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT
    with open(log_path, "w") as logf:
        logf.write(f"Method: {name}\nCommand: {' '.join(cmd)}\n\n")
        logf.flush()
        for attempt in range(max_retries + 1):
            if attempt > 0:
                logf.write(f"\n--- Retry {attempt}/{max_retries} (previous exit {ret.returncode}) ---\n")
                logf.flush()
            ret = subprocess.run(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
            if ret.returncode == 0:
                break
        if ret.returncode != 0:
            logf.write(f"\n--- Failed after {max_retries + 1} attempts (exit {ret.returncode}) ---\n")
    return (name, ret.returncode, log_path)


def _run_stage2_knn_and_save(perf_dir: str) -> None:
    spec = importlib.util.spec_from_file_location(
        "two_stage", os.path.join(ROOT, "scripts", "two_stage_graph_readout.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run_stage2_knn_and_save(perf_dir)


def main():
    parser = argparse.ArgumentParser(description="Master experiment: all methods with fixed-config HPO on same 5-fold split")
    parser.add_argument("--graphs_dir", default="data/CosMx/graphs")
    parser.add_argument("--output_dir", default="outputs/cosmx_training")
    parser.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    parser.add_argument("--params_file", default=None)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--splits", default="all")
    parser.add_argument("--n_evals", type=int, default=25)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()

    methods = METHODS
    if args.methods:
        want = set(x.strip() for x in args.methods.split(","))
        methods = [m for m in METHODS if m["name"] in want]
        if not methods:
            print("No matching methods. Choose from:", [m["name"] for m in METHODS])
            sys.exit(1)

    graphs_dirpath = os.path.join(ROOT, args.graphs_dir)
    if not os.path.isdir(graphs_dirpath):
        print(f"Graphs dir not found: {graphs_dirpath}")
        sys.exit(1)

    if any(m["normalization_key"] == "spanorm" for m in methods) and ensure_spanorm_in_graphs(graphs_dirpath):
        print("Adding spanorm key to graphs...")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py"), "--graphs_dir", graphs_dirpath],
            cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT})

    if any(m["normalization_key"] == "novae" for m in methods) and not ensure_novae_in_graphs(graphs_dirpath):
        print("Error: baseline_novae requires 'novae' key. Run: python scripts/run_novae_and_write_key.py --graphs_dir", graphs_dirpath)
        sys.exit(1)

    gpus = get_visible_gpus() or [0]
    run_parallel = args.parallel and not args.sequential
    ray_tmp_base = os.path.join("/tmp", "ray_sorbet")

    print(f"Master experiment: {len(methods)} methods, same 5-fold split (seed={args.split_seed}), fixed config HPO")
    print(f"Methods: {[m['name'] for m in methods]}")
    if run_parallel:
        print(f"Running in parallel on GPUs: {gpus}")

    results = []
    if run_parallel:
        n_workers = min(len(gpus), len(methods))
        gpu_slice = gpus[:n_workers]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {
                ex.submit(run_one_method, m, gpu_slice[i % len(gpu_slice)], args,
                    ray_temp_dir=os.path.join(ray_tmp_base, f"master_{m['name']}_{gpu_slice[i % len(gpu_slice)]}"), max_retries=2): m["name"]
                for i, m in enumerate(methods)
            }
            for fut in as_completed(futures):
                name, ret, log_path = fut.result()
                results.append((name, ret, log_path))
                print(f"  {name}: {'OK' if ret == 0 else f'FAILED ({ret})'} (log: {log_path})")
    else:
        for i, m in enumerate(methods):
            name, ret, log_path = run_one_method(m, gpus[i % len(gpus)], args, ray_temp_dir=None, max_retries=2)
            results.append((name, ret, log_path))
            print(f"  {name}: {'OK' if ret == 0 else f'FAILED ({ret})'}")

    # Save experiment manifest (methods, hyperparameters, status, paths)
    manifest_dir = os.path.join(ROOT, args.output_dir, "master_experiment_logs")
    os.makedirs(manifest_dir, exist_ok=True)
    result_by_name = {name: (ret, log_path) for name, ret, log_path in results}
    manifest = {
        "output_dir": os.path.abspath(os.path.join(ROOT, args.output_dir)),
        "repeat": args.repeat,
        "split_seed": args.split_seed,
        "n_evals": args.n_evals,
        "methods": [
            {
                "name": m["name"],
                "pooling_fn": m["pooling_fn"],
                "normalization_key": m["normalization_key"],
                "graph_loss_weight": m["graph_loss_weight"],
                "subgraph_loss_type": m["subgraph_loss_type"],
                "perf_subdir": os.path.join("master_experiment", m["name"]),
                "perf_dir": os.path.abspath(os.path.join(ROOT, args.output_dir, f"repeat_{args.repeat}", "perf", "master_experiment", m["name"])),
                "status": "ok" if result_by_name.get(m["name"], (1,))[0] == 0 else "failed",
                "log_path": result_by_name.get(m["name"], (None, ""))[1],
            }
            for m in methods
        ],
    }
    manifest_path = os.path.join(manifest_dir, "experiment_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Experiment manifest: {manifest_path}")

    repeat_dir = os.path.join(args.output_dir, f"repeat_{args.repeat}")
    split, split_record = learning.load_data_split_record(os.path.join(ROOT, repeat_dir))
    split_indices = list(range(len(split))) if args.splits.strip().lower() == "all" else [int(x) for x in args.splits.split(",")]
    base_perf = os.path.join(split_record.perf_dir, "master_experiment")

    if len(split_indices) >= 2:
        print("\n--- Stage-2 KNeighbors ---")
        for m in methods:
            method_dir = os.path.join(base_perf, m["name"])
            if os.path.isdir(method_dir) and any(f.startswith("split_") and f.endswith(".json") for f in os.listdir(method_dir)):
                try:
                    _run_stage2_knn_and_save(method_dir)
                    print(f"  Stage-2 KNN: {m['name']}")
                except Exception as e:
                    print(f"  Stage-2 KNN {m['name']}: {e}")

    print("\n" + "=" * 100)
    print("MASTER EXPERIMENT SUMMARY (Graph AUROC mean ± std)")
    print("=" * 100)
    print(f"{'Method':<22} {'Graph mean':<14} {'Stage-2 KNN':<14}")
    print("-" * 100)
    for m in methods:
        method_dir = os.path.join(base_perf, m["name"])
        aurocs_mean = []
        for idx in split_indices:
            p = os.path.join(method_dir, f"split_{idx}.json")
            if os.path.isfile(p):
                with open(p) as f:
                    data = json.load(f)
                aurocs_mean.append(data[0][3])
        mean_str = f"{np.nanmean(aurocs_mean):.4f}±{np.nanstd(aurocs_mean):.4f}" if aurocs_mean else "N/A"
        knn_file = os.path.join(method_dir, "stage2_summary.json")
        knn_auroc = np.nan
        if os.path.isfile(knn_file):
            with open(knn_file) as f:
                knn_auroc = json.load(f).get("mean_auroc", np.nan)
        knn_str = f"{knn_auroc:.4f}" if np.isfinite(knn_auroc) else "N/A"
        print(f"{m['name']:<22} {mean_str:<14} {knn_str:<14}")
    print("-" * 100)
    print(f"Perf dirs: {base_perf}")


if __name__ == "__main__":
    main()
