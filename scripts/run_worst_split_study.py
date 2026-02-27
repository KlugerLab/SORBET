#!/usr/bin/env python3
"""
Run our models and preprocessing suggestions on the worst split (repeat_6, split_3).

Runs on that split only (--repeat 6 --splits 3):
  1. Preprocessing suggestions: spanorm on QC-filtered graphs and on differential-markers graphs.
  2. Our models (fixed config): spanorm_to_range + subgraph_gnn_add, set2set, global_mean on default graphs (baseline on this split).
  3. Fail-case suggestions: label smoothing and GAT (subgraph_gnn_add with label_smoothing=0.1 or conv_type=gat on default graphs).
  4. Our models (fixed config) on graphs_qc and on graphs_differential.

Requires: existing outputs/hpo_vs_fixed/repeat_6 (data_split.json + data_split_no_val.json) so the split is identical.
Builds graphs_qc and graphs_differential if missing (0_preprocess uses its default --raw_data_dir and --processed_data_dir).

Usage (from repo root):
  PYTHONPATH=. python scripts/run_worst_split_study.py
  PYTHONPATH=. python scripts/run_worst_split_study.py --n_gpus 8
  nohup env PYTHONPATH=. python scripts/run_worst_split_study.py >> nohup_worst_split.out 2>&1 &
"""
import os
import sys
import subprocess
import argparse
import shlex
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

WORST_REPEAT = 6
WORST_SPLIT_IDX = 3
GRAPHS_QC_DIR = "data/CosMx/graphs_qc"
GRAPHS_DIFFERENTIAL_DIR = "data/CosMx/graphs_differential"
DIFFERENTIAL_MARKERS_FILE = "data/CosMx/differential_markers_response.txt"
DEFAULT_MASK = "data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p"
FIXED_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "fixed_configs")
MODELS = [
    ("subgraph_gnn_add", "spanorm_to_range_subgraph_gnn_add"),
    ("set2set", "spanorm_to_range_set2set"),
    ("global_mean", "spanorm_to_range_global_mean"),
]


def get_gpu_count():
    try:
        import torch
        n = torch.cuda.device_count()
        return max(1, n) if n is not None else 1
    except Exception:
        return 1


def _build_variant_graphs(args):
    """Build graphs_qc and graphs_differential, add spanorm and spanorm_to_range."""
    preprocess = os.path.join(ROOT, "scripts", "0_preprocess_cosmx_raw_to_graphs.py")
    add_spanorm = os.path.join(ROOT, "scripts", "add_spanorm_to_graphs.py")
    compute_diff = os.path.join(ROOT, "scripts", "compute_differential_markers.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT

    # 1) graphs_qc
    graphs_qc = os.path.join(ROOT, GRAPHS_QC_DIR)
    if not os.path.isdir(graphs_qc) or not any(f.endswith(".h5py") for f in os.listdir(graphs_qc)):
        print("Building graphs_qc (QC total-count filter)...")
        subprocess.run([
            sys.executable, preprocess,
            "--qc_total_count_percentile", str(args.qc_percentile),
            "--output_data_dir", graphs_qc,
        ], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, add_spanorm, "--graphs_dir", graphs_qc], cwd=ROOT, env=env, check=True)
        _ensure_spanorm_to_range(graphs_qc)
        print("graphs_qc ready.")
    else:
        print("graphs_qc exists; ensuring spanorm_to_range...")
        _ensure_spanorm_to_range(graphs_qc)

    # 2) differential markers + graphs_differential
    markers_file = os.path.join(ROOT, DIFFERENTIAL_MARKERS_FILE)
    if not os.path.isfile(markers_file):
        print("Computing differential markers...")
        subprocess.run([
            sys.executable, compute_diff,
            "--graphs_dir", args.graphs_dir,
            "--output_file", DIFFERENTIAL_MARKERS_FILE,
            "--top_n", str(args.differential_top_n),
        ], cwd=ROOT, env=env, check=True)
    graphs_diff = os.path.join(ROOT, GRAPHS_DIFFERENTIAL_DIR)
    if not os.path.isdir(graphs_diff) or not any(f.endswith(".h5py") for f in os.listdir(graphs_diff)):
        print("Building graphs_differential...")
        subprocess.run([
            sys.executable, preprocess,
            "--markers_file", markers_file,
            "--output_data_dir", graphs_diff,
        ], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, add_spanorm, "--graphs_dir", graphs_diff], cwd=ROOT, env=env, check=True)
        _ensure_spanorm_to_range(graphs_diff)
        print("graphs_differential ready.")
    else:
        print("graphs_differential exists; ensuring spanorm_to_range...")
        _ensure_spanorm_to_range(graphs_diff)


def _ensure_spanorm_to_range(graphs_dir: str) -> None:
    import SORBET.data_handling as data_handling
    graphs_dir = os.path.abspath(graphs_dir)
    for fname in sorted(os.listdir(graphs_dir)):
        if not fname.endswith(".h5py"):
            continue
        fpath = os.path.join(graphs_dir, fname)
        g = data_handling.load_omicsgraph(fpath)
        if "spanorm_to_range" in g.get_node_data_types():
            continue
        if "to-range" not in g.get_node_data_types():
            continue
        data_handling.normalize_graph_spatial_neighbor_median(
            g, input_data_key="to-range", output_data_key="spanorm_to_range", k_hop=1
        )
        data_handling.dump_omicsgraph(g, fpath)
    print(f"  spanorm_to_range ready in {graphs_dir}")


def run_one_baseline(task: dict, gpu_id: int, args) -> tuple:
    """Run one run_baseline_export_perf task (fixed or HPO). Returns (name, ok, err)."""
    name = task["name"]
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir", task["graphs_dir"],
        "--output_dir", os.path.join(ROOT, args.output_dir),
        "--subgraph_masks", os.path.join(ROOT, args.subgraph_masks),
        "--normalization_key", task["normalization_key"],
        "--output_dirname", task["output_dirname"],
        "--pooling_fn", task["pooling_fn"],
        "--splits", str(args.split_idx),
        "--repeat", str(args.repeat),
        "--stage2_readout", "none",
        "--n_evals", str(args.n_evals),
        "--ray_temp_dir", os.path.join(args.ray_temp_base, f"ws_{name[:12]}_{gpu_id}"),
    ]
    if task.get("fixed_config"):
        cmd.extend(["--no_validation", "--fixed_config", task["fixed_config"]])
    if args.params_file:
        cmd.append("--params_file")
        cmd.append(args.params_file if os.path.isabs(args.params_file) else os.path.join(ROOT, args.params_file))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT
    log_dir = os.path.join(ROOT, args.output_dir, "worst_split_study_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}.log")
    try:
        with open(log_path, "w") as logf:
            logf.write(f"[{datetime.now().isoformat()}] {name}\nCommand: {' '.join(shlex.quote(c) for c in cmd)}\n\n")
            logf.flush()
            ret = subprocess.run(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=args.job_timeout or None)
        return (name, ret.returncode == 0, None if ret.returncode == 0 else f"exit {ret.returncode}")
    except subprocess.TimeoutExpired:
        return (name, False, "timeout")
    except Exception as e:
        return (name, False, str(e))


def main():
    ap = argparse.ArgumentParser(description="Run models and preprocessing on worst split (repeat_6, split_3)")
    ap.add_argument("--output_dir", default="outputs/hpo_vs_fixed", help="Experiment root (must contain repeat_6 with data_split*.json)")
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs")
    ap.add_argument("--subgraph_masks", default=DEFAULT_MASK)
    ap.add_argument("--repeat", type=int, default=WORST_REPEAT)
    ap.add_argument("--split_idx", type=int, default=WORST_SPLIT_IDX)
    ap.add_argument("--qc_percentile", type=float, default=5)
    ap.add_argument("--differential_top_n", type=int, default=50)
    ap.add_argument("--params_file", default=None)
    ap.add_argument("--n_gpus", type=int, default=None)
    ap.add_argument("--ray_temp_base", default="/tmp/ro")
    ap.add_argument("--job_timeout", type=int, default=0)
    ap.add_argument("--n_evals", type=int, default=25, help="HPO evals for preprocessing runs (spanorm on qc/diff)")
    ap.add_argument("--skip_build", action="store_true", help="Skip building graphs_qc and graphs_differential")
    ap.add_argument("--skip_preprocessing_runs", action="store_true", help="Skip spanorm on qc/diff (only run our models)")
    args = ap.parse_args()

    if args.params_file is None:
        p = os.path.join(ROOT, "scripts", "cosmx_best_combo_params.json")
        args.params_file = p if os.path.isfile(p) else os.path.join(ROOT, "scripts", "cosmx_baseline_params.json")

    log_dir = os.path.join(ROOT, args.output_dir, "worst_split_study_logs")
    os.makedirs(log_dir, exist_ok=True)
    main_log = os.path.join(log_dir, "worst_split_study_main.log")

    def log(msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        print(line, end="", flush=True)
        try:
            with open(main_log, "a") as f:
                f.write(line)
        except Exception:
            pass

    repeat_dir = os.path.join(ROOT, args.output_dir, f"repeat_{args.repeat}")
    if not os.path.isdir(repeat_dir):
        log(f"ERROR: {repeat_dir} not found. Use output_dir that contains repeat_{args.repeat} (e.g. outputs/hpo_vs_fixed).")
        sys.exit(1)
    for f in ["data_split.json", "data_split_no_val.json"]:
        if not os.path.isfile(os.path.join(repeat_dir, f)):
            log(f"ERROR: {repeat_dir}/{f} not found.")
            sys.exit(1)

    # GPU check
    log("Checking GPU availability...")
    check_env = os.environ.copy()
    check_env["CUDA_VISIBLE_DEVICES"] = "0"
    check_env["PYTHONPATH"] = ROOT
    r = subprocess.run(
        [sys.executable, "-c", "import torch; assert torch.cuda.is_available(); print('OK:', torch.cuda.get_device_name(0))"],
        cwd=ROOT, env=check_env, capture_output=True, text=True, timeout=30
    )
    if r.returncode != 0:
        log("GPU check FAILED. Run where GPUs are visible.")
        sys.exit(1)
    log(r.stdout.strip() if r.stdout else "GPU check OK.")

    log(f"Worst-split study: repeat_{args.repeat}, split_{args.split_idx}")

    if not args.skip_build:
        log("Building variant graphs (qc + differential)...")
        _build_variant_graphs(args)
    else:
        log("Skipping build (--skip_build).")

    tasks = []

    # 1) Our models (fixed) on default graphs — baseline on this split
    for pool_fn, model_key in MODELS:
        fixed_config = os.path.join(FIXED_CONFIGS_DIR, f"{model_key}.json")
        if not os.path.isfile(fixed_config):
            log(f"WARNING: fixed config not found {fixed_config}, skipping.")
            continue
        tasks.append({
            "name": f"baseline_{model_key}_fixed",
            "graphs_dir": os.path.join(ROOT, args.graphs_dir),
            "normalization_key": "spanorm_to_range",
            "output_dirname": f"worst_split_baseline_{model_key}_fixed",
            "pooling_fn": pool_fn,
            "fixed_config": fixed_config,
        })

    # 1b) Fail-case suggestions: label smoothing and GAT (subgraph_gnn_add on default graphs)
    for variant, config_name in [("label_smoothing", "spanorm_to_range_subgraph_gnn_add_label_smoothing"), ("gat", "spanorm_to_range_subgraph_gnn_add_gat")]:
        fixed_config = os.path.join(FIXED_CONFIGS_DIR, f"{config_name}.json")
        if not os.path.isfile(fixed_config):
            log(f"WARNING: fixed config not found {fixed_config}, skipping {variant}.")
            continue
        tasks.append({
            "name": f"baseline_subgraph_gnn_add_{variant}",
            "graphs_dir": os.path.join(ROOT, args.graphs_dir),
            "normalization_key": "spanorm_to_range",
            "output_dirname": f"worst_split_baseline_subgraph_gnn_add_{variant}",
            "pooling_fn": "subgraph_gnn_add",
            "fixed_config": fixed_config,
        })

    # 2) Our models (fixed) on graphs_qc
    for pool_fn, model_key in MODELS:
        fixed_config = os.path.join(FIXED_CONFIGS_DIR, f"{model_key}.json")
        if not os.path.isfile(fixed_config):
            continue
        tasks.append({
            "name": f"qc_{model_key}_fixed",
            "graphs_dir": os.path.join(ROOT, GRAPHS_QC_DIR),
            "normalization_key": "spanorm_to_range",
            "output_dirname": f"worst_split_qc_{model_key}_fixed",
            "pooling_fn": pool_fn,
            "fixed_config": fixed_config,
        })

    # 3) Our models (fixed) on graphs_differential
    for pool_fn, model_key in MODELS:
        fixed_config = os.path.join(FIXED_CONFIGS_DIR, f"{model_key}.json")
        if not os.path.isfile(fixed_config):
            continue
        tasks.append({
            "name": f"diff_{model_key}_fixed",
            "graphs_dir": os.path.join(ROOT, GRAPHS_DIFFERENTIAL_DIR),
            "normalization_key": "spanorm_to_range",
            "output_dirname": f"worst_split_diff_{model_key}_fixed",
            "pooling_fn": pool_fn,
            "fixed_config": fixed_config,
        })

    # 4) Preprocessing suggestions: spanorm global_mean on qc and diff (HPO, 3-way split)
    if not args.skip_preprocessing_runs:
        tasks.append({
            "name": "preprocessing_spanorm_qc",
            "graphs_dir": os.path.join(ROOT, GRAPHS_QC_DIR),
            "normalization_key": "spanorm",
            "output_dirname": "worst_split_preprocessing_spanorm_qc",
            "pooling_fn": "global_mean",
            "fixed_config": None,
        })
        tasks.append({
            "name": "preprocessing_spanorm_differential",
            "graphs_dir": os.path.join(ROOT, GRAPHS_DIFFERENTIAL_DIR),
            "normalization_key": "spanorm",
            "output_dirname": "worst_split_preprocessing_spanorm_differential",
            "pooling_fn": "global_mean",
            "fixed_config": None,
        })

    n_gpus = args.n_gpus if args.n_gpus is not None else get_gpu_count()
    n_gpus = max(1, n_gpus)
    log(f"Running {len(tasks)} baseline/qc/diff tasks on {n_gpus} GPU(s)...")

    results = []
    with ThreadPoolExecutor(max_workers=n_gpus) as ex:
        futures = {ex.submit(run_one_baseline, t, i % n_gpus, args): t["name"] for i, t in enumerate(tasks)}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                n, ok, err = fut.result()
                results.append((n, ok, err))
                log(f"  {n}: {'OK' if ok else 'FAILED'}" + (f" ({err})" if err else ""))
            except Exception as e:
                results.append((name, False, str(e)))
                log(f"  {name}: EXCEPTION {e}")

    failed = [r for r in results if not r[1]]
    if failed:
        log(f"Summary: {len(results) - len(failed)}/{len(results)} passed. Failed: {[f[0] for f in failed]}")
        sys.exit(1)
    log(f"Summary: All {len(results)} tasks passed.")


if __name__ == "__main__":
    main()
