#!/usr/bin/env python3
"""
Strict staged 10x5 SORBET model-search pipeline for the standard CosMx benchmark.

Stages:
  - broad: validation-only family screen on repeats 0,1 with 8 HPO samples per fold
  - narrow: validation-only family refinement on repeats 0..4 with 16 HPO samples per fold
  - final: frozen-config 10x5 held-out test ranking on repeats 0..9
  - aggregate: recompute summaries/reports from existing artifacts
  - all: broad -> narrow -> final -> aggregate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import h5py
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NORMALIZATION_KEY = "spanorm_to_range"
N_REPEATS = 10
N_FOLDS = 5
SPLIT_SEED_BASE = 42
DEFAULT_OUTPUT_ROOT = "outputs/model_search_10x5"
DEFAULT_SPLIT_SOURCE_CANDIDATES = [
    "outputs/baselines_vs_sorbet",
    "outputs/hpo_vs_fixed",
]
SERIALIZABLE_LAYER_KEYS = (
    "in_linear_channels",
    "conv_channels",
    "embedding_linear_channels",
    "out_linear_channels",
)
MAX_RETRIES = 2
RETRY_DELAY_SEC = 30

BASE_SEARCH_SPACE: Dict[str, Any] = {
    "epochs": [50, 100],
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3],
    "batch_size": [64],
    "restarts": [1],
    "in_linear_channels": [1, 1, [32, 64]],
    "conv_channels": [3, 4, [32, 64]],
    "embedding_linear_channels": [1, 1, [32, 64]],
    "out_linear_channels": [1, 2, [32, 64]],
    "dropout": [0.1, 0.2, 0.3, 0.4],
    "l1_penalty": [0.0],
    "topk_pooling": [0.0],
    "is_set_model": False,
    "random_seed": 42,
}

FAMILY_COMPLEXITY = {
    "set2set_baseline": 0,
    "uncertainty_heuristic": 1,
    "dispersion_shrinkage": 2,
    "uncertainty_head": 2,
    "subgraph_attention": 2,
    "soft_labels": 2,
    "subgraph_gnn_add": 3,
    "multi_head_attention": 3,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def read_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(path: str, payload: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_config(config: Dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def require_clean_config(config: Dict[str, Any], context: str) -> None:
    if "subgraph_loss_type" in config:
        raise ValueError(
            f"{context} contains subgraph_loss_type, which is intentionally excluded from this pipeline: {config}"
        )


def config_complexity(config: Dict[str, Any]) -> Tuple[int, int]:
    total_units = 0
    total_layers = 0
    for key in SERIALIZABLE_LAYER_KEYS:
        n_layers = int(config.get(f"{key}_n_layers", 0))
        total_layers += n_layers
        for idx in range(n_layers):
            total_units += int(config.get(f"{key}_{idx}", 0))
    return total_units, total_layers


def config_learning_rate(config: Dict[str, Any]) -> float:
    try:
        return float(config.get("learning_rate", math.inf))
    except Exception:
        return math.inf


def nan_safe_mean(values: Sequence[float]) -> float:
    arr = [float(v) for v in values]
    return float(sum(arr) / len(arr)) if arr else float("nan")


def nan_safe_std(values: Sequence[float]) -> float:
    arr = [float(v) for v in values]
    if not arr:
        return float("nan")
    mean = nan_safe_mean(arr)
    return float((sum((v - mean) ** 2 for v in arr) / len(arr)) ** 0.5)


def family_rank_key(row: Dict[str, Any]) -> Tuple[float, float, int, str]:
    mean = float(row["validation_graph_auc_mean"])
    std = float(row["validation_graph_auc_std"])
    if not math.isfinite(mean):
        return (math.inf, math.inf, int(row.get("family_complexity", 999)), str(row["family"]))
    return (-mean, std, int(row.get("family_complexity", 999)), str(row["family"]))


def selected_family_rank_key(row: Dict[str, Any]) -> Tuple[float, float, int, int, float, str]:
    mean = float(row["validation_graph_auc_mean"])
    std = float(row["validation_graph_auc_std"])
    if not math.isfinite(mean):
        return (math.inf, math.inf, math.inf, math.inf, math.inf, str(row["family"]))
    return (
        -mean,
        std,
        int(row.get("config_total_hidden_units", 10**9)),
        int(row.get("config_total_layers", 10**9)),
        float(row.get("learning_rate", math.inf)),
        str(row["family"]),
    )


def final_rank_key(row: Dict[str, Any]) -> Tuple[float, float, int, int, str]:
    mean = float(row["test_graph_auc_mean"])
    std = float(row["test_graph_auc_std"])
    if not math.isfinite(mean):
        return (math.inf, math.inf, math.inf, math.inf, str(row["family"]))
    return (
        -mean,
        std,
        int(row.get("config_total_hidden_units", 10**9)),
        int(row.get("config_total_layers", 10**9)),
        str(row["family"]),
    )


def load_soft_labels_module():
    import importlib.util

    module_path = os.path.join(ROOT, "SORBET", "learning", "soft_labels.py")
    spec = importlib.util.spec_from_file_location("sorbet_soft_labels", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load soft-label module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_soft_label_status(
    graphs_dir: str,
    sample_mapping: Optional[str],
    clinical_metadata: Optional[str],
) -> Dict[str, Any]:
    if not sample_mapping or not clinical_metadata:
        return {"enabled": False, "reason": "sample_mapping and/or clinical_metadata not provided", "n_graphs": 0}
    if not os.path.isfile(sample_mapping) or not os.path.isfile(clinical_metadata):
        return {"enabled": False, "reason": "sample_mapping and/or clinical_metadata path not found", "n_graphs": 0}
    try:
        soft_labels = load_soft_labels_module()
        graph_soft_labels = soft_labels.load_graph_soft_labels(graphs_dir, sample_mapping, clinical_metadata)
    except Exception as exc:
        return {"enabled": False, "reason": f"soft-label resolution failed: {exc}", "n_graphs": 0}
    if not graph_soft_labels:
        return {"enabled": False, "reason": "soft-label resolution returned zero graph labels", "n_graphs": 0}
    return {"enabled": True, "reason": None, "n_graphs": len(graph_soft_labels)}


def detect_gpu_count() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return 1
    if proc.returncode != 0 or not proc.stdout.strip():
        return 1
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return max(1, len(lines))


def ensure_runtime_env_for_execution() -> Tuple[int, str]:
    check_code = (
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA not available in this interpreter'; "
        "assert torch.cuda.device_count() >= 1, 'No visible CUDA devices'; "
        "print(torch.cuda.device_count()); "
        "print(torch.cuda.get_device_name(0))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        raise RuntimeError(
            "This pipeline must be launched from a torch+CUDA environment. "
            f"Interpreter: {sys.executable}. Stdout: {stdout or '(none)'} Stderr: {stderr or '(none)'}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Torch/CUDA check succeeded but returned no device information.")
    count = int(lines[0])
    device_name = lines[1] if len(lines) > 1 else "unknown"
    return count, device_name


def find_graph_sample(graphs_dir: str) -> Optional[str]:
    for fname in sorted(os.listdir(graphs_dir)):
        if fname.endswith(".h5py"):
            return os.path.join(graphs_dir, fname)
    return None


def compute_benchmark_hashes(graphs_dir: str, subgraph_masks: str) -> Dict[str, Any]:
    sample_graph = find_graph_sample(graphs_dir)
    overlap_path = os.path.join(
        os.path.dirname(subgraph_masks),
        f"overlap_edges_{os.path.splitext(os.path.basename(subgraph_masks))[0]}.p",
    )
    return {
        "graphs_dir": graphs_dir,
        "graph_sample": sample_graph,
        "graph_sample_sha256": sha256_file(sample_graph) if sample_graph and os.path.isfile(sample_graph) else None,
        "subgraph_masks": subgraph_masks,
        "subgraph_masks_sha256": sha256_file(subgraph_masks),
        "overlap_edges": overlap_path,
        "overlap_edges_sha256": sha256_file(overlap_path) if os.path.isfile(overlap_path) else None,
    }


def validate_benchmark_freeze(output_root: str, benchmark_hashes: Dict[str, Any]) -> None:
    manifest_path = os.path.join(output_root, "manifest.json")
    if not os.path.isfile(manifest_path):
        return
    manifest = read_json(manifest_path)
    previous = manifest.get("benchmark", {}).get("hashes")
    if not previous:
        return
    mismatches = {}
    for key, value in benchmark_hashes.items():
        if previous.get(key) != value:
            mismatches[key] = {"previous": previous.get(key), "current": value}
    if mismatches:
        raise RuntimeError(f"Benchmark freeze mismatch detected: {mismatches}")


def ensure_prereqs(graphs_dir: str, subgraph_masks: str, log) -> None:
    if not os.path.isdir(graphs_dir):
        raise FileNotFoundError(f"Graphs dir not found: {graphs_dir}")
    if not os.path.isfile(subgraph_masks):
        raise FileNotFoundError(f"Subgraph masks not found: {subgraph_masks}")

    overlap_path = os.path.join(
        os.path.dirname(subgraph_masks),
        f"overlap_edges_{os.path.splitext(os.path.basename(subgraph_masks))[0]}.p",
    )
    if os.path.isfile(overlap_path):
        return

    log(f"Overlap edges not found at {overlap_path}; attempting to precompute them.")
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "compute_subgraph_overlap_edges.py"),
        "--masks",
        subgraph_masks,
        "--out",
        overlap_path,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to compute overlap edges. "
            f"Stdout: {(proc.stdout or '').strip()} Stderr: {(proc.stderr or '').strip()}"
        )


def repeat_dir(output_root: str, repeat_idx: int) -> str:
    return os.path.join(output_root, f"repeat_{repeat_idx}")


def ensure_repeat_dir_structure(output_root: str, repeat_idx: int) -> None:
    base = ensure_dir(repeat_dir(output_root, repeat_idx))
    for dname in ("ray_tuning", "baselines", "models", "perf", "plots"):
        ensure_dir(os.path.join(base, dname))


def _copy_split_file(src: str, dst: str) -> None:
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    ensure_dir(os.path.dirname(dst))
    shutil.copy2(src, dst)


def resolve_split_source_root(output_root: str, explicit_source: Optional[str] = None) -> Optional[str]:
    candidates = []
    if explicit_source:
        candidates.append(resolve_path(explicit_source))
    candidates.extend(resolve_path(path) for path in DEFAULT_SPLIT_SOURCE_CANDIDATES)
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isdir(os.path.join(candidate, "repeat_0")):
            return candidate
    return None


def create_repeat_dirs(output_root: str, split_source_root: Optional[str], log) -> None:
    output_root = ensure_dir(output_root)
    source_root = resolve_split_source_root(output_root, split_source_root)
    if source_root is None:
        raise RuntimeError(
            "Could not find a canonical split source root. Expected one of: "
            + ", ".join(resolve_path(path) for path in DEFAULT_SPLIT_SOURCE_CANDIDATES)
        )
    log(f"Using canonical split source: {source_root}")
    for repeat_idx in range(N_REPEATS):
        ensure_repeat_dir_structure(output_root, repeat_idx)
        src_repeat = os.path.join(source_root, f"repeat_{repeat_idx}")
        dst_repeat = repeat_dir(output_root, repeat_idx)
        _copy_split_file(os.path.join(src_repeat, "data_split.json"), os.path.join(dst_repeat, "data_split.json"))
        _copy_split_file(
            os.path.join(src_repeat, "data_split_no_val.json"),
            os.path.join(dst_repeat, "data_split_no_val.json"),
        )


def infer_input_dims_via_runner(graphs_dir: str) -> int:
    for fname in sorted(os.listdir(graphs_dir)):
        if not fname.endswith(".h5py"):
            continue
        path = os.path.join(graphs_dir, fname)
        with h5py.File(path, "r") as f:
            candidate = f"/node_data/{NORMALIZATION_KEY}/data"
            if candidate in f:
                return int(f[candidate].shape[1])
            node_data = f.get("/node_data")
            if node_data is None:
                continue
            for key in sorted(node_data.keys()):
                data_key = f"/node_data/{key}/data"
                if data_key in f and len(f[data_key].shape) == 2:
                    return int(f[data_key].shape[1])
    raise FileNotFoundError(f"Could not infer input dimensions from any .h5py graph in {graphs_dir}")


def build_family_definitions(soft_labels_enabled: bool) -> Dict[str, Dict[str, Any]]:
    families = {
        "set2set_baseline": {
            "description": "Set2Set readout without graph-level loss.",
            "params": {"pooling_fn": ["set2set"], "graph_loss_weight": [0.0]},
        },
        "uncertainty_heuristic": {
            "description": "Set2Set with graph loss and heuristic uncertainty weighting.",
            "params": {
                "pooling_fn": ["set2set"],
                "graph_loss_weight": [0.05, 0.1, 0.2],
                "uncertainty_weighting": ["heuristic"],
            },
        },
        "uncertainty_head": {
            "description": "Set2Set with graph loss and an uncertainty head; final eval uses heuristic weighting.",
            "params": {
                "pooling_fn": ["set2set"],
                "graph_loss_weight": [0.05, 0.1, 0.2],
                "uncertainty_head": [True],
            },
        },
        "dispersion_shrinkage": {
            "description": "Set2Set with graph loss and dispersion-shrinkage graph aggregation.",
            "params": {
                "pooling_fn": ["set2set"],
                "graph_loss_weight": [0.05, 0.1, 0.2],
                "aggregation_mode": ["dispersion_shrinkage"],
                "dispersion_scale": [1.0],
            },
        },
        "subgraph_attention": {
            "description": "Set2Set backbone with learned graph-level subgraph attention.",
            "params": {
                "pooling_fn": ["set2set"],
                "graph_loss_weight": [0.05, 0.1, 0.2],
                "subgraph_attention": [True],
            },
        },
        "subgraph_gnn_add": {
            "description": "Graph-level SubgraphGNN additive readout.",
            "params": {"pooling_fn": ["subgraph_gnn_add"], "graph_loss_weight": [0.0, 0.1]},
        },
        "multi_head_attention": {
            "description": "Graph-level multi-head attention readout.",
            "params": {"pooling_fn": ["multi_head_attention"], "graph_loss_weight": [0.0, 0.1]},
        },
    }
    if soft_labels_enabled:
        families["soft_labels"] = {
            "description": "Set2Set with graph soft labels and heuristic graph aggregation.",
            "params": {
                "pooling_fn": ["set2set"],
                "graph_loss_weight": [0.05, 0.1, 0.2],
                "uncertainty_weighting": ["heuristic"],
                "use_soft_labels": [True],
            },
        }
    return families


def build_family_search_space(input_dims: int, family_name: str, family_def: Dict[str, Any]) -> Dict[str, Any]:
    search_space = deepcopy(BASE_SEARCH_SPACE)
    search_space["input_dims"] = input_dims
    search_space.update(deepcopy(family_def["params"]))
    if "subgraph_loss_type" in search_space:
        raise ValueError(f"{family_name} search space unexpectedly contains subgraph_loss_type")
    return search_space


def params_dir(output_root: str, stage_name: str) -> str:
    return ensure_dir(os.path.join(output_root, "search_spaces", stage_name))


def write_family_params_file(output_root: str, stage_name: str, family_name: str, payload: Dict[str, Any]) -> str:
    path = os.path.join(params_dir(output_root, stage_name), f"{family_name}.json")
    write_json(path, payload)
    return path


def default_stage_repeats() -> Dict[str, List[int]]:
    return {
        "broad": [0, 1],
        "narrow": [0, 1, 2, 3, 4],
        "final": list(range(10)),
    }


def parse_index_list(spec: Optional[str], default_values: Sequence[int]) -> List[int]:
    if spec is None or str(spec).strip().lower() in {"", "default"}:
        return list(default_values)
    if str(spec).strip().lower() == "all":
        return list(default_values)
    return [int(x.strip()) for x in str(spec).split(",") if x.strip()]


def parse_family_keys(spec: Optional[str], eligible_families: Sequence[str]) -> List[str]:
    if spec is None or spec.strip().lower() in {"", "all"}:
        return list(eligible_families)
    requested = [item.strip() for item in spec.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(eligible_families))
    if unknown:
        raise ValueError(f"Unknown family keys requested: {unknown}")
    return requested


def stage_output_dirname(stage_name: str, family_name: str, candidate_idx: Optional[int] = None) -> str:
    if stage_name == "broad":
        return f"broad_{family_name}"
    if stage_name == "narrow":
        return f"narrow_{family_name}"
    if stage_name == "rescore":
        assert candidate_idx is not None
        return f"rescore_{family_name}_c{candidate_idx}"
    if stage_name == "final":
        return f"{family_name}_final"
    raise ValueError(f"Unhandled stage name: {stage_name}")


def perf_dir_for_task(output_root: str, repeat_idx: int, output_dirname: str) -> str:
    return os.path.join(repeat_dir(output_root, repeat_idx), "perf", output_dirname)


def short_ray_task_dir(ray_temp_base: str, task: Dict[str, Any], gpu_id: int) -> str:
    task_key = "|".join(
        [
            str(task["stage"]),
            str(task["mode"]),
            str(task["family"]),
            str(task["repeat"]),
            ",".join(str(split_idx) for split_idx in task["splits"]),
            str(gpu_id),
        ]
    )
    digest = hashlib.sha1(task_key.encode("utf-8")).hexdigest()[:10]
    short_name = f"{task['stage'][0]}{task['repeat']}g{gpu_id}_{digest}"
    return os.path.join(ray_temp_base, short_name)


def expected_task_outputs(task: Dict[str, Any], output_root: str) -> List[str]:
    perf_dir = perf_dir_for_task(output_root, task["repeat"], task["output_dirname"])
    expected = []
    for split_idx in task["splits"]:
        expected.append(os.path.join(perf_dir, f"split_{split_idx}_best_config.json"))
        if task["mode"] in {"search", "rescore"}:
            expected.append(os.path.join(perf_dir, f"split_{split_idx}_validation_summary.json"))
        elif task["mode"] == "final":
            expected.append(os.path.join(perf_dir, f"split_{split_idx}.json"))
        else:
            raise ValueError(f"Unhandled task mode: {task['mode']}")
    return expected


def task_is_complete(task: Dict[str, Any], output_root: str) -> bool:
    return all(os.path.isfile(path) for path in expected_task_outputs(task, output_root))


def build_runner_command(task: Dict[str, Any], args, gpu_id: int) -> Tuple[List[str], str]:
    ray_tmp = short_ray_task_dir(args.ray_temp_base, task, gpu_id)
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "run_baseline_export_perf.py"),
        "--graphs_dir",
        args.graphs_dir,
        "--output_dir",
        args.output_root,
        "--subgraph_masks",
        args.subgraph_masks,
        "--normalization_key",
        NORMALIZATION_KEY,
        "--params_file",
        task["params_file"],
        "--output_dirname",
        task["output_dirname"],
        "--repeat",
        str(task["repeat"]),
        "--splits",
        ",".join(str(i) for i in task["splits"]),
        "--stage2_readout",
        "none",
        "--ray_temp_dir",
        ray_tmp,
    ]
    if args.sample_mapping and args.clinical_metadata:
        cmd.extend(["--sample_mapping", args.sample_mapping, "--clinical_metadata", args.clinical_metadata])
    if task["mode"] in {"search", "rescore"}:
        cmd.extend(["--search_only", "--n_evals", str(task["n_evals"])])
    if task.get("fixed_config"):
        cmd.extend(["--fixed_config", task["fixed_config"]])
    if task["mode"] == "final":
        cmd.append("--no_validation")
    return cmd, ray_tmp


def run_single_task(task: Dict[str, Any], gpu_id: int, args, log) -> Dict[str, Any]:
    if task_is_complete(task, args.output_root):
        return {
            "task": task,
            "gpu_id": gpu_id,
            "status": "skipped",
            "log_path": task["log_path"],
            "error": None,
        }

    ensure_dir(os.path.dirname(task["log_path"]))
    cmd, ray_tmp = build_runner_command(task, args, gpu_id)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = ROOT
    env.setdefault("RAY_USAGE_STATS_ENABLED", "0")

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        with open(task["log_path"], "a") as logf:
            logf.write(f"[{utc_now_iso()}] attempt {attempt}/{MAX_RETRIES}\n")
            logf.write("Command: " + " ".join(shlex.quote(part) for part in cmd) + "\n\n")
        redirect_cmd = " ".join(shlex.quote(part) for part in cmd) + " >> " + shlex.quote(task["log_path"]) + " 2>&1"
        try:
            timeout = args.job_timeout if args.job_timeout > 0 else None
            proc = subprocess.run(
                ["bash", "-lc", redirect_cmd],
                cwd=ROOT,
                env=env,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and task_is_complete(task, args.output_root):
                return {
                    "task": task,
                    "gpu_id": gpu_id,
                    "status": "ok",
                    "log_path": task["log_path"],
                    "error": None,
                }
            last_error = f"exit code {proc.returncode}"
        except subprocess.TimeoutExpired:
            last_error = "timeout"
        except Exception as exc:
            last_error = str(exc)
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SEC)

    return {
        "task": task,
        "gpu_id": gpu_id,
        "status": "failed",
        "log_path": task["log_path"],
        "error": last_error,
    }


def run_task_batch(tasks: List[Dict[str, Any]], args, stage_name: str, log) -> List[Dict[str, Any]]:
    pending = [task for task in tasks if not task_is_complete(task, args.output_root)]
    if not pending:
        log(f"{stage_name}: all {len(tasks)} tasks already complete.")
        return []

    results = []
    next_task_idx = 0
    max_workers = max(1, int(args.n_gpus))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        in_flight = {}
        for gpu_id in range(max_workers):
            if next_task_idx >= len(pending):
                break
            task = pending[next_task_idx]
            next_task_idx += 1
            fut = executor.submit(run_single_task, task, gpu_id, args, log)
            in_flight[fut] = gpu_id

        while in_flight:
            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                gpu_id = in_flight.pop(fut)
                result = fut.result()
                task = result["task"]
                if result["status"] == "failed":
                    log(
                        f"{stage_name}: FAILED family={task['family']} repeat={task['repeat']} gpu={gpu_id} "
                        f"log={result['log_path']} error={result['error']}"
                    )
                else:
                    log(
                        f"{stage_name}: {result['status']} family={task['family']} repeat={task['repeat']} gpu={gpu_id} "
                        f"log={result['log_path']}"
                    )
                results.append(result)
                if next_task_idx < len(pending):
                    next_task = pending[next_task_idx]
                    next_task_idx += 1
                    next_future = executor.submit(run_single_task, next_task, gpu_id, args, log)
                    in_flight[next_future] = gpu_id

    failures = [res for res in results if res["status"] == "failed"]
    if failures:
        raise RuntimeError(f"{stage_name}: {len(failures)} task(s) failed. First failure: {failures[0]}")
    return results


def build_stage_tasks(
    args,
    stage_name: str,
    families: Sequence[str],
    repeats: Sequence[int],
    params_files: Dict[str, str],
    n_evals: Optional[int],
    fixed_config_paths: Optional[Dict[str, str]] = None,
    candidate_indices: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    tasks = []
    logs_dir = ensure_dir(os.path.join(args.output_root, "experiment_logs", stage_name))
    for family in families:
        for repeat_idx in repeats:
            output_dirname = stage_output_dirname(
                "rescore" if stage_name == "rescore" else stage_name,
                family,
                candidate_indices.get(family) if candidate_indices else None,
            )
            task = {
                "stage": stage_name,
                "mode": "final" if stage_name == "final" else ("rescore" if stage_name == "rescore" else "search"),
                "family": family,
                "repeat": int(repeat_idx),
                "splits": list(range(N_FOLDS)),
                "params_file": params_files[family],
                "output_dirname": output_dirname,
                "log_path": os.path.join(logs_dir, f"{output_dirname}_repeat_{repeat_idx}.log"),
            }
            if n_evals is not None:
                task["n_evals"] = int(n_evals)
            if fixed_config_paths and family in fixed_config_paths:
                task["fixed_config"] = fixed_config_paths[family]
            tasks.append(task)
    return tasks


def load_validation_rows(
    output_root: str,
    output_dirname: str,
    repeats: Sequence[int],
    splits: Sequence[int],
) -> List[Dict[str, Any]]:
    rows = []
    for repeat_idx in repeats:
        perf_dir = perf_dir_for_task(output_root, repeat_idx, output_dirname)
        for split_idx in splits:
            path = os.path.join(perf_dir, f"split_{split_idx}_validation_summary.json")
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            row = read_json(path)
            row["path"] = path
            rows.append(row)
    return rows


def aggregate_validation_stage(
    output_root: str,
    stage_name: str,
    families: Sequence[str],
    repeats: Sequence[int],
    splits: Sequence[int],
) -> List[Dict[str, Any]]:
    summary_rows = []
    for family in families:
        output_dirname = stage_output_dirname(stage_name, family)
        rows = load_validation_rows(output_root, output_dirname, repeats, splits)
        graph_vals = [float(row["best_validation_graph_auroc"]) for row in rows]
        subgraph_vals = [float(row["best_validation_subgraph_auroc"]) for row in rows]
        summary_rows.append(
            {
                "stage": stage_name,
                "family": family,
                "output_dirname": output_dirname,
                "n_splits": len(rows),
                "validation_graph_auc_mean": nan_safe_mean(graph_vals),
                "validation_graph_auc_std": nan_safe_std(graph_vals),
                "validation_subgraph_auc_mean": nan_safe_mean(subgraph_vals),
                "validation_subgraph_auc_std": nan_safe_std(subgraph_vals),
                "family_complexity": FAMILY_COMPLEXITY[family],
            }
        )
    summary_rows = sorted(summary_rows, key=family_rank_key)
    csv_path = os.path.join(output_root, f"{stage_name}_validation_summary.csv")
    write_csv(
        csv_path,
        [
            "stage",
            "family",
            "output_dirname",
            "n_splits",
            "validation_graph_auc_mean",
            "validation_graph_auc_std",
            "validation_subgraph_auc_mean",
            "validation_subgraph_auc_std",
            "family_complexity",
        ],
        summary_rows,
    )
    return summary_rows


def collect_best_configs(
    output_root: str,
    family: str,
    stage_names: Sequence[str],
    repeats_by_stage: Dict[str, Sequence[int]],
    splits: Sequence[int],
) -> List[Dict[str, Any]]:
    configs = []
    for stage_name in stage_names:
        output_dirname = stage_output_dirname(stage_name, family)
        for repeat_idx in repeats_by_stage[stage_name]:
            perf_dir = perf_dir_for_task(output_root, repeat_idx, output_dirname)
            for split_idx in splits:
                path = os.path.join(perf_dir, f"split_{split_idx}_best_config.json")
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                config = read_json(path)
                require_clean_config(config, f"{stage_name}/{family}/repeat_{repeat_idx}/split_{split_idx}")
                configs.append(config)
    return configs


def write_candidate_configs(
    output_root: str,
    family: str,
    configs: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    counts: Dict[str, Dict[str, Any]] = {}
    for config in configs:
        canonical = canonicalize_config(config)
        entry = counts.setdefault(canonical, {"count": 0, "config": config})
        entry["count"] += 1

    ranked = sorted(
        counts.values(),
        key=lambda item: (
            -int(item["count"]),
            config_complexity(item["config"])[0],
            config_complexity(item["config"])[1],
            config_learning_rate(item["config"]),
        ),
    )[:5]

    out_dir = ensure_dir(os.path.join(output_root, "candidate_configs", family))
    manifest_rows = []
    for idx, item in enumerate(ranked):
        cfg = item["config"]
        out_path = os.path.join(out_dir, f"candidate_{idx}.json")
        write_json(out_path, cfg)
        total_units, total_layers = config_complexity(cfg)
        manifest_rows.append(
            {
                "candidate_idx": idx,
                "path": out_path,
                "sha256": sha256_file(out_path),
                "frequency": int(item["count"]),
                "config_total_hidden_units": total_units,
                "config_total_layers": total_layers,
                "learning_rate": config_learning_rate(cfg),
            }
        )

    write_csv(
        os.path.join(out_dir, "candidate_summary.csv"),
        [
            "candidate_idx",
            "path",
            "sha256",
            "frequency",
            "config_total_hidden_units",
            "config_total_layers",
            "learning_rate",
        ],
        manifest_rows,
    )
    return manifest_rows


def aggregate_candidate_rescore(
    output_root: str,
    family: str,
    candidate_idx: int,
    candidate_path: str,
    repeats: Sequence[int],
    splits: Sequence[int],
) -> Dict[str, Any]:
    output_dirname = stage_output_dirname("rescore", family, candidate_idx)
    rows = load_validation_rows(output_root, output_dirname, repeats, splits)
    cfg = read_json(candidate_path)
    total_units, total_layers = config_complexity(cfg)
    graph_vals = [float(row["best_validation_graph_auroc"]) for row in rows]
    subgraph_vals = [float(row["best_validation_subgraph_auroc"]) for row in rows]
    return {
        "family": family,
        "candidate_idx": candidate_idx,
        "candidate_path": candidate_path,
        "candidate_sha256": sha256_file(candidate_path),
        "output_dirname": output_dirname,
        "n_splits": len(rows),
        "validation_graph_auc_mean": nan_safe_mean(graph_vals),
        "validation_graph_auc_std": nan_safe_std(graph_vals),
        "validation_subgraph_auc_mean": nan_safe_mean(subgraph_vals),
        "validation_subgraph_auc_std": nan_safe_std(subgraph_vals),
        "config_total_hidden_units": total_units,
        "config_total_layers": total_layers,
        "learning_rate": config_learning_rate(cfg),
    }


def aggregate_final_family(
    output_root: str,
    family: str,
    config_path: str,
    repeats: Sequence[int],
    splits: Sequence[int],
) -> Dict[str, Any]:
    output_dirname = stage_output_dirname("final", family)
    values = []
    for repeat_idx in repeats:
        perf_dir = perf_dir_for_task(output_root, repeat_idx, output_dirname)
        for split_idx in splits:
            path = os.path.join(perf_dir, f"split_{split_idx}.json")
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            data = read_json(path)
            values.append(float(data[0][3]))
    cfg = read_json(config_path)
    total_units, total_layers = config_complexity(cfg)
    return {
        "family": family,
        "config_path": config_path,
        "config_sha256": sha256_file(config_path),
        "output_dirname": output_dirname,
        "n_splits": len(values),
        "test_graph_auc_mean": nan_safe_mean(values),
        "test_graph_auc_std": nan_safe_std(values),
        "config_total_hidden_units": total_units,
        "config_total_layers": total_layers,
        "learning_rate": config_learning_rate(cfg),
    }


def verify_final_summary_integrity(summary_rows: Sequence[Dict[str, Any]], expected_count: int) -> None:
    for row in summary_rows:
        if int(row["n_splits"]) != expected_count:
            raise RuntimeError(f"Final integrity check failed for {row['family']}: expected {expected_count} splits, got {row['n_splits']}")


def render_final_report(
    output_root: str,
    benchmark_hashes: Dict[str, Any],
    broad_rows: Sequence[Dict[str, Any]],
    narrow_rows: Sequence[Dict[str, Any]],
    rescore_rows: Sequence[Dict[str, Any]],
    final_rows: Sequence[Dict[str, Any]],
    selected_configs: Dict[str, str],
) -> str:
    def _as_float(row: Dict[str, Any], key: str) -> float:
        try:
            return float(row[key])
        except Exception:
            return float("nan")

    lines = [
        "# Strict 10x5 SORBET Model Search Report",
        "",
        f"Generated: {utc_now_iso()}",
        "",
        "## Benchmark",
        "",
        f"- Graphs: `{benchmark_hashes['graphs_dir']}`",
        f"- Subgraph masks: `{benchmark_hashes['subgraph_masks']}`",
        f"- Overlap edges: `{benchmark_hashes['overlap_edges']}`",
        f"- Normalization key: `{NORMALIZATION_KEY}`",
        f"- Split seeds: `{SPLIT_SEED_BASE}..{SPLIT_SEED_BASE + N_REPEATS - 1}`",
        "",
        "## Stage A",
        "",
    ]
    for idx, row in enumerate(broad_rows[:4], start=1):
        lines.append(
            f"{idx}. `{row['family']}`: mean={_as_float(row, 'validation_graph_auc_mean'):.4f}, "
            f"std={_as_float(row, 'validation_graph_auc_std'):.4f}, n={row['n_splits']}"
        )
    lines.extend(["", "## Stage B", ""])
    for row in narrow_rows:
        if row["family"] in selected_configs:
            lines.append(
                f"- `{row['family']}` narrow search mean={_as_float(row, 'validation_graph_auc_mean'):.4f}, "
                f"std={_as_float(row, 'validation_graph_auc_std'):.4f}"
            )
    lines.extend(["", "## Rescored Selected Configs", ""])
    for row in sorted(rescore_rows, key=selected_family_rank_key):
        lines.append(
            f"- `{row['family']}` candidate {row['candidate_idx']}: mean={_as_float(row, 'validation_graph_auc_mean'):.4f}, "
            f"std={_as_float(row, 'validation_graph_auc_std'):.4f}, config=`{row['candidate_path']}`"
        )
    lines.extend(["", "## Final Top 3", ""])
    for rank, row in enumerate(final_rows[:3], start=1):
        lines.append(
            f"{rank}. `{row['family']}`: test mean={_as_float(row, 'test_graph_auc_mean'):.4f}, "
            f"std={_as_float(row, 'test_graph_auc_std'):.4f}, config=`{row['config_path']}`"
        )
    lines.append("")
    return "\n".join(lines)


def load_or_init_manifest(output_root: str) -> Dict[str, Any]:
    manifest_path = os.path.join(output_root, "manifest.json")
    if os.path.isfile(manifest_path):
        return read_json(manifest_path)
    return {
        "created_at_utc": utc_now_iso(),
        "benchmark": {},
        "split_seeds": list(range(SPLIT_SEED_BASE, SPLIT_SEED_BASE + N_REPEATS)),
        "family_definitions": {},
        "skipped_families": [],
        "stages": {},
        "selected_configs": {},
        "final_ranking": [],
    }


def save_manifest(output_root: str, manifest: Dict[str, Any]) -> None:
    manifest["updated_at_utc"] = utc_now_iso()
    write_json(os.path.join(output_root, "manifest.json"), manifest)


def prepare_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict staged 10x5 SORBET model-search pipeline")
    parser.add_argument("--stage", default="all", choices=("broad", "narrow", "final", "aggregate", "all"))
    parser.add_argument("--n_gpus", type=int, default=None, help="GPU worker slots; default auto-detect via nvidia-smi")
    parser.add_argument("--graphs_dir", default="data/CosMx/graphs")
    parser.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    parser.add_argument("--sample_mapping", default=None)
    parser.add_argument("--clinical_metadata", default=None)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ray_temp_base", default="/tmp/ms")
    parser.add_argument("--job_timeout", type=int, default=0)
    parser.add_argument("--split_source_root", default=None, help="Optional existing experiment root to copy canonical split files from")
    parser.add_argument("--family_keys", default="all", help="Optional comma-separated family subset for debugging")
    parser.add_argument("--broad_repeats", default="default", help="Optional comma-separated subset of broad-stage repeats")
    parser.add_argument("--narrow_repeats", default="default", help="Optional comma-separated subset of narrow-stage repeats")
    parser.add_argument("--final_repeats", default="default", help="Optional comma-separated subset of final-stage repeats")
    args = parser.parse_args()
    args.graphs_dir = resolve_path(args.graphs_dir)
    args.subgraph_masks = resolve_path(args.subgraph_masks)
    args.sample_mapping = resolve_path(args.sample_mapping)
    args.clinical_metadata = resolve_path(args.clinical_metadata)
    args.output_root = resolve_path(args.output_root)
    args.ray_temp_base = resolve_path(args.ray_temp_base)
    if args.n_gpus is None:
        args.n_gpus = detect_gpu_count()
    args.n_gpus = max(1, int(args.n_gpus))
    return args


def main() -> None:
    args = prepare_args()
    ensure_dir(args.output_root)
    logs_dir = ensure_dir(os.path.join(args.output_root, "experiment_logs"))
    main_log_path = os.path.join(logs_dir, "pipeline.log")

    def log(message: str) -> None:
        line = f"[{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(main_log_path, "a") as f:
            f.write(line + "\n")

    stage_repeats = default_stage_repeats()
    broad_repeats = parse_index_list(args.broad_repeats, stage_repeats["broad"])
    narrow_repeats = parse_index_list(args.narrow_repeats, stage_repeats["narrow"])
    final_repeats = parse_index_list(args.final_repeats, stage_repeats["final"])
    all_splits = list(range(N_FOLDS))

    soft_label_status = resolve_soft_label_status(args.graphs_dir, args.sample_mapping, args.clinical_metadata)
    families = build_family_definitions(soft_label_status["enabled"])
    if not soft_label_status["enabled"]:
        log(f"Soft-label family skipped: {soft_label_status['reason']}")
    family_keys = parse_family_keys(args.family_keys, list(families.keys()))
    families = {name: families[name] for name in family_keys}

    benchmark_hashes = compute_benchmark_hashes(args.graphs_dir, args.subgraph_masks)
    validate_benchmark_freeze(args.output_root, benchmark_hashes)

    manifest = load_or_init_manifest(args.output_root)
    manifest["benchmark"] = {
        "hashes": benchmark_hashes,
        "normalization_key": NORMALIZATION_KEY,
        "soft_label_status": soft_label_status,
    }
    manifest["family_definitions"] = {
        family: {
            "description": families[family]["description"],
            "family_complexity": FAMILY_COMPLEXITY[family],
            "params": families[family]["params"],
        }
        for family in families
    }
    manifest["skipped_families"] = []
    if not soft_label_status["enabled"]:
        manifest["skipped_families"].append({"family": "soft_labels", "reason": soft_label_status["reason"]})
    save_manifest(args.output_root, manifest)

    broad_rows: List[Dict[str, Any]] = []
    narrow_rows: List[Dict[str, Any]] = []
    rescore_rows: List[Dict[str, Any]] = []
    final_rows: List[Dict[str, Any]] = []

    if args.stage in {"broad", "narrow", "final", "all"}:
        gpu_count, device_name = ensure_runtime_env_for_execution()
        log(f"Runtime torch/CUDA check OK. torch sees {gpu_count} GPU(s). Device 0: {device_name}")
        args.n_gpus = min(args.n_gpus, gpu_count)
        log(f"Using {args.n_gpus} GPU worker slot(s).")
        ensure_prereqs(args.graphs_dir, args.subgraph_masks, log)
        create_repeat_dirs(args.output_root, args.split_source_root, log)

    if args.stage in {"broad", "all"}:
        input_dims = infer_input_dims_via_runner(args.graphs_dir)
        broad_params_files = {}
        for family, family_def in families.items():
            broad_params_files[family] = write_family_params_file(
                args.output_root,
                "broad",
                family,
                build_family_search_space(input_dims, family, family_def),
            )
        broad_tasks = build_stage_tasks(
            args,
            "broad",
            list(families.keys()),
            broad_repeats,
            broad_params_files,
            n_evals=8,
        )
        run_task_batch(broad_tasks, args, "broad", log)
        broad_rows = aggregate_validation_stage(args.output_root, "broad", list(families.keys()), broad_repeats, all_splits)
        top4 = [row["family"] for row in broad_rows[:4]]
        manifest["stages"]["broad"] = {
            "repeats": broad_repeats,
            "n_evals": 8,
            "summary_csv": os.path.join(args.output_root, "broad_validation_summary.csv"),
            "ranked_families": broad_rows,
            "top4_families": top4,
        }
        save_manifest(args.output_root, manifest)

    if args.stage in {"narrow", "all"}:
        input_dims = infer_input_dims_via_runner(args.graphs_dir)
        if not broad_rows:
            broad_rows = aggregate_validation_stage(args.output_root, "broad", list(families.keys()), broad_repeats, all_splits)
        top4 = [row["family"] for row in broad_rows[:4]]
        narrow_params_files = {}
        for family in top4:
            narrow_params_files[family] = write_family_params_file(
                args.output_root,
                "narrow",
                family,
                build_family_search_space(input_dims, family, families[family]),
            )
        narrow_tasks = build_stage_tasks(
            args,
            "narrow",
            top4,
            narrow_repeats,
            narrow_params_files,
            n_evals=16,
        )
        run_task_batch(narrow_tasks, args, "narrow", log)
        narrow_rows = aggregate_validation_stage(args.output_root, "narrow", top4, narrow_repeats, all_splits)

        candidate_summary_rows = []
        selected_config_paths = {}
        rescore_params_files = {}
        for family in top4:
            rescore_params_files[family] = narrow_params_files[family]
            candidate_infos = write_candidate_configs(
                args.output_root,
                family,
                collect_best_configs(
                    args.output_root,
                    family,
                    stage_names=("broad", "narrow"),
                    repeats_by_stage={"broad": broad_repeats, "narrow": narrow_repeats},
                    splits=all_splits,
                ),
            )
            candidate_summary_rows.extend(
                [{"family": family, **row} for row in candidate_infos]
            )

            candidate_config_paths = {
                row["candidate_idx"]: row["path"] for row in candidate_infos
            }
            rescore_candidate_indices = {family: idx for idx in candidate_config_paths}
            for candidate_idx, candidate_path in candidate_config_paths.items():
                run_task_batch(
                    build_stage_tasks(
                        args,
                        "rescore",
                        [family],
                        narrow_repeats,
                        rescore_params_files,
                        n_evals=1,
                        fixed_config_paths={family: candidate_path},
                        candidate_indices={family: candidate_idx},
                    ),
                    args,
                    f"rescore_{family}_c{candidate_idx}",
                    log,
                )
                rescore_rows.append(
                    aggregate_candidate_rescore(
                        args.output_root,
                        family,
                        candidate_idx,
                        candidate_path,
                        narrow_repeats,
                        all_splits,
                    )
                )

            family_rescores = sorted(
                [row for row in rescore_rows if row["family"] == family],
                key=selected_family_rank_key,
            )
            selected = family_rescores[0]
            selected_config_paths[family] = selected["candidate_path"]

        write_csv(
            os.path.join(args.output_root, "candidate_config_index.csv"),
            [
                "family",
                "candidate_idx",
                "path",
                "sha256",
                "frequency",
                "config_total_hidden_units",
                "config_total_layers",
                "learning_rate",
            ],
            candidate_summary_rows,
        )

        for family, config_path in selected_config_paths.items():
            out_path = os.path.join(args.output_root, "selected_configs", f"{family}.json")
            write_json(out_path, read_json(config_path))
            selected_config_paths[family] = out_path

        selected_summary_rows = []
        for family, config_path in selected_config_paths.items():
            cfg = read_json(config_path)
            total_units, total_layers = config_complexity(cfg)
            family_best = sorted([row for row in rescore_rows if row["family"] == family], key=selected_family_rank_key)[0]
            selected_summary_rows.append(
                {
                    "family": family,
                    "config_path": config_path,
                    "config_sha256": sha256_file(config_path),
                    "validation_graph_auc_mean": family_best["validation_graph_auc_mean"],
                    "validation_graph_auc_std": family_best["validation_graph_auc_std"],
                    "validation_subgraph_auc_mean": family_best["validation_subgraph_auc_mean"],
                    "validation_subgraph_auc_std": family_best["validation_subgraph_auc_std"],
                    "config_total_hidden_units": total_units,
                    "config_total_layers": total_layers,
                    "learning_rate": config_learning_rate(cfg),
                }
            )
        selected_summary_rows = sorted(selected_summary_rows, key=selected_family_rank_key)
        write_csv(
            os.path.join(args.output_root, "selected_configs_summary.csv"),
            [
                "family",
                "config_path",
                "config_sha256",
                "validation_graph_auc_mean",
                "validation_graph_auc_std",
                "validation_subgraph_auc_mean",
                "validation_subgraph_auc_std",
                "config_total_hidden_units",
                "config_total_layers",
                "learning_rate",
            ],
            selected_summary_rows,
        )

        manifest["selected_configs"] = {
            row["family"]: {
                "config_path": row["config_path"],
                "config_sha256": row["config_sha256"],
                "validation_graph_auc_mean": row["validation_graph_auc_mean"],
                "validation_graph_auc_std": row["validation_graph_auc_std"],
                "config_total_hidden_units": row["config_total_hidden_units"],
                "config_total_layers": row["config_total_layers"],
                "learning_rate": row["learning_rate"],
            }
            for row in selected_summary_rows
        }
        manifest["stages"]["narrow"] = {
            "repeats": narrow_repeats,
            "n_evals": 16,
            "summary_csv": os.path.join(args.output_root, "narrow_validation_summary.csv"),
            "ranked_families": narrow_rows,
            "candidate_summary_csv": os.path.join(args.output_root, "candidate_config_index.csv"),
            "rescore_summary_csv": os.path.join(args.output_root, "rescore_validation_summary.csv"),
            "selected_configs_summary_csv": os.path.join(args.output_root, "selected_configs_summary.csv"),
            "top3_families": [row["family"] for row in selected_summary_rows[:3]],
        }
        save_manifest(args.output_root, manifest)
        write_csv(
            os.path.join(args.output_root, "rescore_validation_summary.csv"),
            [
                "family",
                "candidate_idx",
                "candidate_path",
                "candidate_sha256",
                "output_dirname",
                "n_splits",
                "validation_graph_auc_mean",
                "validation_graph_auc_std",
                "validation_subgraph_auc_mean",
                "validation_subgraph_auc_std",
                "config_total_hidden_units",
                "config_total_layers",
                "learning_rate",
            ],
            sorted(rescore_rows, key=selected_family_rank_key),
        )

    if args.stage in {"final", "all"}:
        selected_summary_path = os.path.join(args.output_root, "selected_configs_summary.csv")
        if not os.path.isfile(selected_summary_path):
            raise RuntimeError("Selected configs summary not found. Run the narrow stage first.")
        with open(selected_summary_path, newline="") as f:
            reader = csv.DictReader(f)
            selected_rows = list(reader)
        selected_rows = sorted(selected_rows, key=selected_family_rank_key)
        finalists = [row["family"] for row in selected_rows[:3]]
        final_config_paths = {row["family"]: row["config_path"] for row in selected_rows if row["family"] in finalists}

        input_dims = infer_input_dims_via_runner(args.graphs_dir)
        final_params_files = {}
        for family in finalists:
            final_params_files[family] = write_family_params_file(
                args.output_root,
                "final",
                family,
                build_family_search_space(input_dims, family, families[family]),
            )
        final_tasks = build_stage_tasks(
            args,
            "final",
            finalists,
            final_repeats,
            final_params_files,
            n_evals=None,
            fixed_config_paths=final_config_paths,
        )
        run_task_batch(final_tasks, args, "final", log)
        final_rows = sorted(
            [aggregate_final_family(args.output_root, family, final_config_paths[family], final_repeats, all_splits) for family in finalists],
            key=final_rank_key,
        )
        verify_final_summary_integrity(final_rows, len(final_repeats) * len(all_splits))
        write_csv(
            os.path.join(args.output_root, "final_summary.csv"),
            [
                "family",
                "config_path",
                "config_sha256",
                "output_dirname",
                "n_splits",
                "test_graph_auc_mean",
                "test_graph_auc_std",
                "config_total_hidden_units",
                "config_total_layers",
                "learning_rate",
            ],
            final_rows,
        )
        manifest["final_ranking"] = final_rows
        manifest["stages"]["final"] = {
            "repeats": final_repeats,
            "summary_csv": os.path.join(args.output_root, "final_summary.csv"),
            "finalists": finalists,
        }
        save_manifest(args.output_root, manifest)

    if args.stage in {"aggregate", "all"}:
        if not broad_rows and os.path.isfile(os.path.join(args.output_root, "broad_validation_summary.csv")):
            with open(os.path.join(args.output_root, "broad_validation_summary.csv"), newline="") as f:
                broad_rows = list(csv.DictReader(f))
        if not narrow_rows and os.path.isfile(os.path.join(args.output_root, "narrow_validation_summary.csv")):
            with open(os.path.join(args.output_root, "narrow_validation_summary.csv"), newline="") as f:
                narrow_rows = list(csv.DictReader(f))
        if not rescore_rows and os.path.isfile(os.path.join(args.output_root, "rescore_validation_summary.csv")):
            with open(os.path.join(args.output_root, "rescore_validation_summary.csv"), newline="") as f:
                rescore_rows = list(csv.DictReader(f))
        if not final_rows and os.path.isfile(os.path.join(args.output_root, "final_summary.csv")):
            with open(os.path.join(args.output_root, "final_summary.csv"), newline="") as f:
                final_rows = list(csv.DictReader(f))
        selected_configs = {
            family: info["config_path"]
            for family, info in manifest.get("selected_configs", {}).items()
        }
        report = render_final_report(
            args.output_root,
            benchmark_hashes,
            broad_rows,
            narrow_rows,
            rescore_rows,
            final_rows,
            selected_configs,
        )
        report_path = os.path.join(args.output_root, "final_report.md")
        with open(report_path, "w") as f:
            f.write(report)
        manifest["stages"].setdefault("aggregate", {})
        manifest["stages"]["aggregate"]["final_report"] = report_path
        save_manifest(args.output_root, manifest)
        log(f"Wrote aggregate report: {report_path}")

    log(f"Pipeline stage '{args.stage}' completed. Manifest: {os.path.join(args.output_root, 'manifest.json')}")


if __name__ == "__main__":
    main()
