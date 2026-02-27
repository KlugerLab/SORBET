#!/usr/bin/env python3
"""Run GCN+set2set on SCVI embeddings (ref_dataset + cell_typing.ipynb style)."""
import os
import sys
import subprocess
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling
import SORBET.learning as learning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs")
    ap.add_argument("--graphs_scvi_dir", default="data/CosMx/graphs_scvi")
    ap.add_argument("--embeddings_dir", default="data/CosMx/scvi_embeddings")
    ap.add_argument("--subgraph_masks", default=None, help="Subgraph masks .p file. If None and using graphs_scvi, masks are computed from graphs_scvi for alignment.")
    ap.add_argument("--output_dir", default="outputs/scvi_embedding_experiment")
    ap.add_argument("--skip_compute", action="store_true")
    ap.add_argument("--skip_add_graphs", action="store_true")
    ap.add_argument("--n_latent", type=int, default=10)
    ap.add_argument("--max_epochs_scvi", type=int, default=100)
    ap.add_argument("--raw_data_dir", default=None, help="CosMx raw exprMat dir (or set SORBET_COSMX_RAW_DIR)")
    ap.add_argument("--processed_data_dir", default=None, help="CosMx processed metadata dir (or set SORBET_COSMX_PROCESSED_DIR)")
    ap.add_argument("--n_repeats", type=int, default=1, help="Number of repeats for baseline (run_baseline_export_perf repeat 0..n_repeats-1)")
    ap.add_argument("--n_gpus", type=int, default=1, help="GPUs for SCVI embedding step and for parallel baseline runs (one task per GPU)")
    ap.add_argument("--run_hpo", action="store_true", help="Also run HPO baseline (scvi_set2set_hpo) in addition to fixed config (scvi_set2set_fixed)")
    ap.add_argument("--n_evals", type=int, default=8, help="HPO evaluations per split when --run_hpo")
    ap.add_argument("--then_master", action="store_true", help="After SCVI experiment succeeds, run master experiment (--master_n_gpus)")
    ap.add_argument("--master_n_gpus", type=int, default=8, help="GPUs for master experiment when --then_master")
    ap.add_argument("--splits", type=str, default="all", help="Baseline splits: 'all' or comma-separated (e.g. '0' for quick test)")
    args = ap.parse_args()
    raw_data_dir = args.raw_data_dir or os.environ.get("SORBET_COSMX_RAW_DIR")
    processed_data_dir = args.processed_data_dir or os.environ.get("SORBET_COSMX_PROCESSED_DIR")

    graphs_dir = os.path.join(ROOT, args.graphs_dir)
    graphs_scvi_dir = os.path.join(ROOT, args.graphs_scvi_dir)
    embeddings_dir = os.path.join(ROOT, args.embeddings_dir)
    output_dir = os.path.join(ROOT, args.output_dir)
    # Masks must align with the graph set we train on (graphs_scvi). Use provided path or compute from graphs_scvi.
    if args.subgraph_masks:
        subgraph_masks = os.path.join(ROOT, args.subgraph_masks)
    else:
        masks_dir = os.path.join(ROOT, "data", "CosMx", "subgraph_masks")
        os.makedirs(masks_dir, exist_ok=True)
        subgraph_masks = os.path.join(masks_dir, "microenvironment_Mean.S100B_10_50_0_scvi.p")
    fixed_config = os.path.join(ROOT, "scripts/fixed_configs/spanorm_to_range_set2set.json")

    if not os.path.isfile(fixed_config):
        print("Fixed config not found:", fixed_config)
        sys.exit(1)
    if not os.path.isdir(graphs_dir):
        print("Graphs dir not found:", graphs_dir)
        sys.exit(1)

    if not args.skip_compute:
        os.makedirs(embeddings_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "compute_scvi_embeddings.py"),
               "--graphs_dir", graphs_dir, "--output_dir", embeddings_dir,
               "--n_latent", str(args.n_latent), "--max_epochs", str(args.max_epochs_scvi), "--n_gpus", str(args.n_gpus)]
        if raw_data_dir:
            cmd.extend(["--raw_data_dir", raw_data_dir])
        if processed_data_dir:
            cmd.extend(["--processed_data_dir", processed_data_dir])
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
        if r.returncode != 0:
            sys.exit(r.returncode)

    if not args.skip_add_graphs:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "add_scvi_to_graphs.py"),
             "--graphs_dir", graphs_dir, "--embeddings_dir", embeddings_dir, "--output_dir", graphs_scvi_dir],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
        if r.returncode != 0:
            sys.exit(r.returncode)
    elif not os.path.isdir(graphs_scvi_dir):
        print("graphs_scvi missing. Run without --skip_add_graphs")
        sys.exit(1)

    # Compute subgraph masks from graphs_scvi so mask length and vertex order match (required after dropping cells without SCVI).
    if not args.subgraph_masks and not os.path.isfile(subgraph_masks):
        print("Computing subgraph masks from graphs_scvi for alignment...")
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "compute_subgraph_masks_for_graphs.py"),
             "--graphs_dir", graphs_scvi_dir, "--out", subgraph_masks],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
        if r.returncode != 0:
            sys.exit(r.returncode)
    if not os.path.isfile(subgraph_masks):
        print("Subgraph masks not found:", subgraph_masks)
        sys.exit(1)

    # Ensure repeat dirs and data_split.json are built from graphs_scvi (not from a previous full-graph run).
    os.makedirs(output_dir, exist_ok=True)
    graph_label_map = {}
    for fname in os.listdir(graphs_scvi_dir):
        if not fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(fname)[0]
        g = data_handling.load_omicsgraph(os.path.join(graphs_scvi_dir, fname))
        graph_label_map[graph_id] = int(np.asarray(g.graph_label).flat[0])
    for r in range(args.n_repeats):
        repeat_dir = os.path.join(output_dir, f"repeat_{r}")
        os.makedirs(repeat_dir, exist_ok=True)
        split_3way = []
        for train, val, test in learning.stratified_kfold_split(
            graph_label_map, 5, include_validation=True, random_state=42 + r
        ):
            split_3way.append([train, val, test])
        learning.create_data_split_record(split_3way, repeat_dir)
    baseline_script = os.path.join(ROOT, "scripts", "run_baseline_export_perf.py")
    # Build all baseline tasks (fixed + optional HPO per repeat); run in parallel on n_gpus.
    tasks = []
    for repeat in range(args.n_repeats):
        tasks.append({
            "name": f"scvi_set2set_fixed_r{repeat}",
            "repeat": repeat,
            "output_dirname": "scvi_set2set_fixed",
            "cmd": [sys.executable, baseline_script,
                    "--graphs_dir", graphs_scvi_dir, "--output_dir", output_dir, "--subgraph_masks", subgraph_masks,
                    "--normalization_key", "scvi", "--output_dirname", "scvi_set2set_fixed", "--pooling_fn", "set2set",
                    "--splits", args.splits, "--no_validation", "--fixed_config", fixed_config, "--stage2_readout", "none",
                    "--repeat", str(repeat)],
        })
        if args.run_hpo:
            tasks.append({
                "name": f"scvi_set2set_hpo_r{repeat}",
                "repeat": repeat,
                "output_dirname": "scvi_set2set_hpo",
                "cmd": [sys.executable, baseline_script,
                        "--graphs_dir", graphs_scvi_dir, "--output_dir", output_dir, "--subgraph_masks", subgraph_masks,
                        "--normalization_key", "scvi", "--output_dirname", "scvi_set2set_hpo", "--pooling_fn", "set2set",
                        "--splits", args.splits, "--n_evals", str(args.n_evals), "--stage2_readout", "none",
                        "--repeat", str(repeat)],
            })
    n_gpus = max(1, args.n_gpus)

    def run_one_baseline(task, gpu_id):
        env = {**os.environ, "PYTHONPATH": ROOT, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
        r = subprocess.run(task["cmd"], cwd=ROOT, env=env)
        return task["name"], r.returncode == 0, gpu_id

    print(f"Running {len(tasks)} baseline tasks on {n_gpus} GPU(s) in parallel.", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=n_gpus) as executor:
        futures = {executor.submit(run_one_baseline, task, i % n_gpus): task["name"] for i, task in enumerate(tasks)}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                task_name, ok, gpu_id = fut.result()
                status = "OK" if ok else "FAIL"
                print(f"  {task_name} GPU{gpu_id}: {status}", flush=True)
                if not ok:
                    failed.append(task_name)
            except Exception as e:
                print(f"  {name}: EXCEPTION {e}", flush=True)
                failed.append(name)
    if failed:
        print(f"Failed tasks: {failed}", flush=True)
        sys.exit(1)
    print("Done. Results under", output_dir, f"(repeats={args.n_repeats}, fixed + {'HPO' if args.run_hpo else 'fixed only'})")

    if args.then_master:
        master_script = os.path.join(ROOT, "scripts", "run_master_experiment_89.py")
        if not os.path.isfile(master_script):
            print("Master script not found:", master_script)
            sys.exit(1)
        print("Running master experiment (n_gpus={})...".format(args.master_n_gpus))
        r = subprocess.run(
            [sys.executable, master_script, "--n_gpus", str(args.master_n_gpus)],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
        if r.returncode != 0:
            sys.exit(r.returncode)
        print("Master experiment done.")


if __name__ == "__main__":
    main()
