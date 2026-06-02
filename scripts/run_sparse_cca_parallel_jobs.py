#!/usr/bin/env python3
"""Launch sparse-CCA combined fits as independent dataset/hop jobs.

This runner avoids the serial all-dataset queue used by
``run_sparse_cca_marker_prioritization.py combined``. Each dataset/hop pair is
written to unique per-hop summary and checkpoint files, then the canonical
dataset summary can be merged after successful completion.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_sparse_cca_marker_prioritization import (
    DATASET_CONFIG,
    DEFAULT_CV_SUMMARY,
    DEFAULT_OUTPUT_ROOT,
    cv_lambdas,
    prepare_combined_output_root,
    write_csv,
)


DEFAULT_LOG = ROOT / "docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_parallel_commands_20260525.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def command_to_string(command: list[str], env_prefix: dict[str, str] | None = None) -> str:
    prefix = []
    for key, value in sorted((env_prefix or {}).items()):
        prefix.append(f"{key}={shlex.quote(str(value))}")
    return " ".join(prefix + [shlex.quote(part) for part in command])


def parse_hops(value: str) -> list[int]:
    hops = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not hops:
        raise ValueError("--hops resolved to an empty list")
    if any(hop < 0 for hop in hops):
        raise ValueError("--hops must be non-negative")
    return hops


def summary_has_hop(path: Path, hop: int) -> bool:
    if not path.is_file():
        return False
    try:
        rows = read_csv(path)
    except (OSError, ValueError):
        return False
    return any(row.get("hop") == str(hop) for row in rows)


def model_has_summary(model_dir: Path, hop: int) -> bool:
    model_path = model_dir / f"sparse_cca_model_hop_{hop}.p"
    marker_path = model_dir / f"markers_hop_{hop}.csv"
    per_hop_summary = model_dir / f"sparse_cca_combined_fit_summary_hop_{hop}.csv"
    canonical_summary = model_dir / "sparse_cca_combined_fit_summary.csv"
    return (
        model_path.is_file()
        and marker_path.is_file()
        and (summary_has_hop(per_hop_summary, hop) or summary_has_hop(canonical_summary, hop))
    )


def component_checkpoint_glob(hop: int) -> str:
    return f"sparse_cca_model_hop_{hop}_component_*.p"


def existing_outputs_for_hop(model_dir: Path, hop: int) -> list[Path]:
    paths = [
        model_dir / f"sparse_cca_model_hop_{hop}.p",
        model_dir / f"sparse_cca_model_fit_hop_{hop}.png",
        model_dir / f"sparse_cca_model_fit_hop_{hop}.svg",
        model_dir / f"markers_hop_{hop}.csv",
        model_dir / f"markers_combined_hop_{hop}.csv",
        model_dir / f"sparse_cca_combined_fit_summary_hop_{hop}.csv",
    ]
    paths.extend(sorted(model_dir.glob(component_checkpoint_glob(hop))))
    return [path for path in paths if path.exists()]


def build_inner_command(args: argparse.Namespace, dataset: str, hop: int, lambda_x: float) -> list[str]:
    cfg = DATASET_CONFIG[dataset]
    output_dir = args.output_root / dataset
    command = [
        "python",
        "scripts/5_2_fit_sparse_cca_combined.py",
        str(output_dir),
        str(cfg["graphs"]),
        str(cfg["data_key"]),
        str(lambda_x),
        "--max_iters",
        str(args.max_iters),
        "--learning_rate",
        str(args.learning_rate),
        "--batch_size",
        str(args.batch_size),
        "--init_max_rows",
        str(args.init_max_rows),
        "--init_seed",
        str(args.init_seed),
        "--init_method",
        args.init_method,
        "--components",
        str(args.components),
        "--hops",
        str(hop),
        "--model_fpath",
        "sparse_cca_model_hop_{0}.p",
        "--model_fit_fpath",
        "sparse_cca_model_fit_hop_{0}",
        "--component_checkpoint_fpath",
        "sparse_cca_model_hop_{0}_component_{component}.p",
        "--marker_csvfile",
        f"markers_combined_hop_{hop}.csv",
        "--summary_csvfile",
        f"sparse_cca_combined_fit_summary_hop_{hop}.csv",
        "--resume_component_checkpoints",
        "--fail_on_incomplete",
    ]
    if args.max_cells:
        command.extend(["--max_cells", str(args.max_cells)])
    if args.resume:
        command.append("--resume_existing")
    return command


def docker_command(args: argparse.Namespace, inner: list[str], gpu: str, name: str, log_path: Path | None = None) -> list[str]:
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--gpus",
        f"device={gpu}",
        "--shm-size",
        args.shm_size,
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "PYTHONPATH=/workspace",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        "-e",
        "NUMBA_CACHE_DIR=/tmp/numba-cache",
        "-e",
        "CUDA_VISIBLE_DEVICES=0",
        "-v",
        f"{ROOT}:/workspace",
        "-v",
        f"{ROOT}:{ROOT}",
        "-v",
        "/banach1:/banach1",
        "-w",
        "/workspace",
    ]
    if args.detach:
        if log_path is None:
            raise ValueError("Detached Docker jobs require a log path")
        command.append("-d")
        shell_command = f"{command_to_string(inner)} > {shlex.quote(str(log_path))} 2>&1"
        command.extend([args.docker_image, "sh", "-lc", shell_command])
    else:
        command.extend([args.docker_image, *inner])
    return command


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    lambdas = cv_lambdas(args.cv_summary)
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        raise ValueError("--gpus resolved to an empty list")
    hops = parse_hops(args.hops)
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name_prefix = args.name_prefix or f"sorbet_sparse_cca_parallel_{timestamp}"
    rows: list[dict[str, Any]] = []
    for dataset_idx, dataset in enumerate(args.datasets):
        cfg = DATASET_CONFIG[dataset]
        output_dir = args.output_root / dataset
        model_dir = output_dir / "models"
        for hop_idx, hop in enumerate(hops):
            gpu = gpus[(dataset_idx * len(hops) + hop_idx) % len(gpus)]
            model_path = model_dir / f"sparse_cca_model_hop_{hop}.p"
            existing = existing_outputs_for_hop(model_dir, hop)
            complete = model_has_summary(model_dir, hop)
            if complete and args.resume:
                status = "complete_existing"
            elif existing and not args.resume:
                status = "blocked_existing_output"
            else:
                status = "ready"
            inner = build_inner_command(args, dataset, hop, lambdas[dataset])
            env_prefix = None
            if args.docker_image:
                log_path = args.log_dir / f"{dataset}_hop{hop}.log"
                command = docker_command(
                    args,
                    inner,
                    gpu=gpu,
                    name=safe_name(f"{name_prefix}_{dataset}_hop{hop}_gpu{gpu}"),
                    log_path=log_path,
                )
            else:
                command = inner
                env_prefix = {"CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": str(ROOT)}
            rows.append(
                {
                    "dataset": dataset,
                    "hop": hop,
                    "host_gpu": gpu,
                    "status": status,
                    "output_dir": str(output_dir),
                    "model_path": str(model_path),
                    "graphs": str(cfg["graphs"]),
                    "data_key": cfg["data_key"],
                    "lambda_x": lambdas[dataset],
                    "log_path": str(args.log_dir / f"{dataset}_hop{hop}.log"),
                    "docker_container_id": "",
                    "command": command_to_string(command, env_prefix=env_prefix),
                    "_command_list": command,
                    "_env_prefix": env_prefix,
                }
            )
    return rows


def write_command_log(path: Path, rows: list[dict[str, Any]]) -> None:
    public_rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in rows
    ]
    write_csv(
        path,
        public_rows,
        [
            "dataset",
            "hop",
            "host_gpu",
            "status",
            "output_dir",
            "model_path",
            "graphs",
            "data_key",
            "lambda_x",
            "log_path",
            "docker_container_id",
            "command",
        ],
    )


def wait_for_one(active: list[dict[str, Any]]) -> dict[str, Any]:
    while True:
        for idx, job in enumerate(active):
            proc = job["_process"]
            code = proc.poll()
            if code is not None:
                finished = active.pop(idx)
                finished["_log_handle"].close()
                finished["status"] = "complete" if code == 0 else f"failed_exit_{code}"
                return finished
        time.sleep(5)


def execute_jobs(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    args.log_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        prepare_combined_output_root(dataset, args.output_root / dataset, resume=args.resume)
    ready = [row for row in rows if row["status"] == "ready"]
    if args.detach:
        for row in ready:
            log_path = Path(str(row["log_path"]))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[launch-detached] {row['dataset']} hop {row['hop']} on GPU {row['host_gpu']}")
            print(row["command"])
            result = subprocess.run(row["_command_list"], cwd=ROOT, text=True, capture_output=True)
            if result.returncode:
                row["status"] = f"failed_launch_{result.returncode}"
                row["docker_container_id"] = ""
                if result.stderr:
                    print(result.stderr.strip())
            else:
                row["status"] = "launched_detached"
                row["docker_container_id"] = result.stdout.strip()
                print(result.stdout.strip())
        return rows
    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    for row in ready:
        while len(active) >= args.max_parallel:
            finished.append(wait_for_one(active))
        log_path = Path(str(row["log_path"]))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        if row["_env_prefix"]:
            env.update({key: str(value) for key, value in row["_env_prefix"].items()})
        print(f"[launch] {row['dataset']} hop {row['hop']} on GPU {row['host_gpu']}")
        print(row["command"])
        proc = subprocess.Popen(
            row["_command_list"],
            cwd=ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
        row["_process"] = proc
        row["_log_handle"] = log_handle
        row["status"] = "running"
        active.append(row)
    while active:
        finished.append(wait_for_one(active))
    finished_by_key = {(row["dataset"], row["hop"]): row for row in finished}
    for idx, row in enumerate(rows):
        replacement = finished_by_key.get((row["dataset"], row["hop"]))
        if replacement:
            rows[idx] = replacement
    return rows


def merge_dataset_summary(output_root: Path, dataset: str, hops: list[int], *, allow_existing: bool) -> None:
    model_dir = output_root / dataset / "models"
    rows_by_hop: dict[int, dict[str, str]] = {}
    canonical = model_dir / "sparse_cca_combined_fit_summary.csv"
    if canonical.is_file():
        for row in read_csv(canonical):
            if row.get("hop") not in {"", None}:
                rows_by_hop[int(row["hop"])] = row
    for hop in hops:
        per_hop = model_dir / f"sparse_cca_combined_fit_summary_hop_{hop}.csv"
        if per_hop.is_file():
            for row in read_csv(per_hop):
                if row.get("hop") not in {"", None}:
                    rows_by_hop[int(row["hop"])] = row
    missing = [hop for hop in hops if hop not in rows_by_hop]
    if missing:
        raise FileNotFoundError(f"{dataset} is missing sparse CCA summary rows for hops: {missing}")
    if canonical.is_file() and not allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing summary without --resume: {canonical}")
    fields = [
        "hop",
        "input_rows",
        "marker_count",
        "embedding_dims",
        "component_count",
        "nonzero_marker_weights",
        "nonzero_embedding_weights",
        "lambda_x",
        "lambda_y",
        "max_iters",
        "batch_size",
        "learning_rate",
        "init_rows",
        "init_max_rows",
        "init_seed",
        "init_method",
    ]
    write_csv(canonical, [rows_by_hop[hop] for hop in sorted(rows_by_hop)], fields)
    print(f"[merge] wrote {canonical}")


def run(args: argparse.Namespace) -> int:
    args.output_root = args.output_root.resolve()
    if args.log_dir is None:
        args.log_dir = args.output_root / "_parallel_logs"
    args.log_dir = args.log_dir.resolve()
    rows = build_jobs(args)
    for row in rows:
        print(f"{row['status']}: {row['dataset']} hop {row['hop']} gpu={row['host_gpu']}")
        print(row["command"])
    if args.command_log:
        write_command_log(args.command_log, rows)
        print(f"Wrote {args.command_log}")
    blocked = [row for row in rows if str(row["status"]).startswith("blocked")]
    if blocked and args.execute:
        raise SystemExit("Refusing to execute because some jobs would overwrite existing outputs. Pass --resume or use a new output root.")
    if not args.execute:
        print("Dry-run only. Pass --execute to launch parallel sparse CCA jobs.")
        return 0
    rows = execute_jobs(args, rows)
    if args.command_log:
        write_command_log(args.command_log, rows)
    failures = [row for row in rows if str(row["status"]).startswith("failed")]
    if failures:
        for row in failures:
            print(f"FAILED: {row['dataset']} hop {row['hop']} log={row['log_path']}")
        return 1
    if args.merge_summaries and args.detach:
        print("Skipping summary merge for detached jobs; rerun with --merge-summaries after containers finish.")
    elif args.merge_summaries:
        hops = parse_hops(args.hops)
        for dataset in args.datasets:
            merge_dataset_summary(args.output_root, dataset, hops, allow_existing=args.resume)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIG), default=["imc", "codex"])
    parser.add_argument("--hops", default="0,1,2,3")
    parser.add_argument("--components", type=int, default=5)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=262144)
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--init-max-rows", type=int, default=10000)
    parser.add_argument("--init-seed", type=int, default=0)
    parser.add_argument("--init-method", choices=["cca", "cov_svd"], default="cov_svd")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--shm-size", default="16g")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--command-log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--name-prefix", default="")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-summaries", action="store_true")
    parser.add_argument("--detach", action="store_true")
    return parser.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
