#!/usr/bin/env python3
"""Run IMC/CODEX regression ablations with the historical simple SORBET script.

Default mode is a dry run. Use --execute after inspecting the printed commands.

This runner intentionally uses `/banach1/joe/share/SORBET/1_1_fit_model.py`
inside the SORBET Docker image to reproduce the historical simple/default
training path. Outputs are written under `/banach1/shay`, not the git repo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regression_audit/artifacts"
DEFAULT_REFERENCE_PROJECT = Path("/banach1/joe/projects/SORBET")
DEFAULT_REFERENCE_CODE = Path("/banach1/joe/share/SORBET")

DATASETS = {
    "imc": {
        "display": "IMC",
        "normalization": "z-normalize",
        "marker": "Cell_148Nd_PANCK",
        "n_subgraphs": 20,
        "n_hops": 10,
        "script": "1_1_fit_model_imc.py",
    },
    "codex": {
        "display": "CODEX",
        "normalization": "to-range",
        "marker": "Cytokeratin",
        "n_subgraphs": 20,
        "n_hops": 10,
        "script": "1_1_fit_model.py",
    },
}

VARIANTS = ("historical_reference", "regenerated_old_semantics")


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def quote(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def variant_graphs(dataset: str, variant: str, args: argparse.Namespace) -> Path:
    display = DATASETS[dataset]["display"]
    if variant == "historical_reference":
        return Path(args.reference_project) / "data" / display / "graphs"
    if variant == "regenerated_old_semantics":
        return Path(args.artifact_root) / display / "graphs"
    raise ValueError(f"Unknown variant: {variant}")


def copy_split(dataset: str, repeat: int, output_repeat_dir: Path, args: argparse.Namespace) -> None:
    split_src = Path(args.artifact_root) / "historical_splits" / dataset / f"repeat_{repeat}" / "data_split.json"
    if not split_src.is_file():
        raise FileNotFoundError(
            f"Missing historical split copy: {split_src}. Run prepare-imc-codex-regression-artifacts first."
        )
    output_repeat_dir.mkdir(parents=True, exist_ok=True)
    split_dst = output_repeat_dir / "data_split.json"
    if split_dst.exists() and split_dst.read_bytes() == split_src.read_bytes():
        return
    if split_dst.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing split: {split_dst}; use --resume")
    shutil.copy2(split_src, split_dst)


def docker_command(
    dataset: str,
    variant: str,
    repeat: int,
    gpu: str,
    split_record: Path,
    args: argparse.Namespace,
    split_idx: int | None = None,
) -> list[str]:
    cfg = DATASETS[dataset]
    display = cfg["display"]
    thread_env: list[str] = []
    if args.threads_per_worker:
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            thread_env.extend(["-e", f"{key}={args.threads_per_worker}"])
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=16g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "-e",
        "PYTHONPATH=/old_sorbet",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        "-e",
        "NUMBA_CACHE_DIR=/tmp/numba-cache",
        *thread_env,
        "-v",
        f"{ROOT}:/workspace",
        "-v",
        "/banach1:/banach1",
        "-v",
        f"{Path(args.reference_code).resolve()}:/old_sorbet:ro",
        "-w",
        "/old_sorbet",
        args.docker_image,
        "python",
        cfg["script"],
        str(split_record),
        str(Path(args.reference_project) / "outputs" / display / "learning" / "parameter_space.json"),
        str(Path(args.reference_project) / "outputs/default_hyperparams.json"),
        str(variant_graphs(dataset, variant, args)),
        cfg["normalization"],
        "default",
        "--n_subgraphs_per_graph",
        str(cfg["n_subgraphs"]),
        "--n_hops_per_subgraph",
        str(cfg["n_hops"]),
        "--marker",
        cfg["marker"],
    ]
    if split_idx is not None:
        cmd.extend(["--split_idx", str(split_idx)])
    return cmd


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + quote(cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    return int(proc.returncode)


Job = tuple[str, str, int, int | None, str, list[str]]


def execute_jobs(args: argparse.Namespace, jobs: list[Job]) -> int:
    max_parallel = max(1, int(args.max_parallel))
    pending = list(jobs)
    running: list[tuple[subprocess.Popen, Path, str]] = []
    failures: list[str] = []
    while pending or running:
        while pending and len(running) < max_parallel:
            dataset, variant, repeat, split_idx, _gpu, cmd = pending.pop(0)
            log_name = f"repeat_{repeat}.log" if split_idx is None else f"repeat_{repeat}_split_{split_idx}.log"
            log_path = Path(args.output_root) / "logs" / dataset / variant / log_name
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
            handle.write("Command: " + quote(cmd) + "\n\n")
            handle.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            proc._sorbet_log_handle = handle  # type: ignore[attr-defined]
            label = f"{dataset}/{variant}/repeat_{repeat}"
            if split_idx is not None:
                label += f"/split_{split_idx}"
            running.append((proc, log_path, label))
            print(f"Started {label}; log={log_path}")
        still_running: list[tuple[subprocess.Popen, Path, str]] = []
        for proc, log_path, label in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((proc, log_path, label))
                continue
            handle = getattr(proc, "_sorbet_log_handle", None)
            if handle is not None:
                handle.close()
            if rc == 0:
                print(f"Finished {label}; log={log_path}")
            else:
                failures.append(f"{label} failed with exit {rc}; log={log_path}")
        running = still_running
        if running:
            try:
                subprocess.run(["sleep", "10"], check=False)
            except KeyboardInterrupt:
                for proc, _, _ in running:
                    proc.terminate()
                raise
    if failures:
        print("\n".join(failures))
        return 1
    return 0


def write_manifest(jobs: list[Job], args: argparse.Namespace) -> None:
    manifest = {
        "output_root": str(args.output_root),
        "mode": "smoke" if args.smoke else "full",
        "variants": list(args.variants),
        "datasets": list(args.datasets),
        "split_jobs": bool(args.split_jobs),
        "splits": list(args.splits),
        "repeats": list(args.repeats),
        "threads_per_worker": args.threads_per_worker,
        "jobs": [
            {
                "dataset": dataset,
                "variant": variant,
                "repeat": repeat,
                "split": split_idx,
                "gpu": gpu,
                "command": quote(cmd),
            }
            for dataset, variant, repeat, split_idx, gpu, cmd in jobs
        ],
    }
    path = Path(args.output_root) / "command_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--reference-project", type=Path, default=DEFAULT_REFERENCE_PROJECT)
    parser.add_argument("--reference-code", type=Path, default=DEFAULT_REFERENCE_CODE)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_STAGE_ROOT / "regression_audit/runs" / f"old_simple_{timestamp()}",
    )
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--split-jobs",
        action="store_true",
        help="Launch one historical script process per split instead of one process per repeat.",
    )
    parser.add_argument(
        "--splits",
        default=None,
        help="Comma-separated split indices to run. Defaults to split 0 for smoke and all 5 splits otherwise.",
    )
    parser.add_argument(
        "--repeats",
        default=None,
        help="Comma-separated repeat indices to run. Defaults to repeat 0 for smoke and all 10 repeats otherwise.",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=None,
        help="Set common BLAS/OpenMP thread-count environment variables inside each Docker worker.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    if output_root.exists() and not args.resume:
        raise SystemExit(f"Refusing to write into existing output root: {output_root}")
    if args.repeats is None:
        repeats = [0] if args.smoke else list(range(10))
    else:
        repeats = [int(item) for item in args.repeats.split(",") if item.strip()]
    args.repeats = repeats
    if args.splits is None:
        split_indices = [0] if args.smoke else list(range(5))
    else:
        split_indices = [int(item) for item in args.splits.split(",") if item.strip()]
    args.splits = split_indices
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one GPU id")

    jobs: list[Job] = []
    for dataset in args.datasets:
        for variant in args.variants:
            graphs = variant_graphs(dataset, variant, args)
            if not graphs.is_dir():
                raise FileNotFoundError(f"Missing graph root for {dataset}/{variant}: {graphs}")
            for repeat in repeats:
                split_record = output_root / dataset / variant / f"repeat_{repeat}"
                if args.execute or not split_record.exists():
                    copy_split(dataset, repeat, split_record, args)
                per_repeat_splits = split_indices if args.split_jobs or args.smoke else [None]
                for split_idx in per_repeat_splits:
                    gpu = gpus[len(jobs) % len(gpus)]
                    jobs.append(
                        (
                            dataset,
                            variant,
                            repeat,
                            split_idx,
                            gpu,
                            docker_command(dataset, variant, repeat, gpu, split_record, args, split_idx),
                        )
                    )

    print(f"# Output root: {output_root}")
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}; {'smoke' if args.smoke else 'full'}")
    for _, _, _, _, _, cmd in jobs:
        print(quote(cmd))
    write_manifest(jobs, args)
    if not args.execute:
        print(f"# Wrote command manifest: {output_root / 'command_manifest.json'}")
        return 0
    return execute_jobs(args, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
