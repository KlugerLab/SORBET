#!/usr/bin/env python3
"""Run fair IMC/CODEX SORBET architecture variants on matched current splits.

The exact historical IMC/CODEX script is CPU-heavy because it repeats nested CV
inside every split. This runner instead uses the current fixed-config
submission path, copies the known current split JSONs, and varies only the
SORBET architecture/subgraph policy under matched splits.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_SPLIT_SOURCE_ROOT = (
    DEFAULT_STAGE_ROOT
    / "other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "other_dataset_runs" / "submission_sorbet_variant_rescue"

DATASETS = {
    "imc": {
        "graphs_rel": "IMC/graphs",
        "masks_rel": "IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "normalization_key": "z-normalize",
        "marker": "Cell_148Nd_PANCK",
        "abs_sampling_weights": True,
        "params_file": "docs/external_top_models_repro/search_spaces/other_datasets/imc_historical_simple.json",
        "fixed_config": "docs/external_top_models_repro/selected_configs/imc_historical_simple.json",
    },
    "codex": {
        "graphs_rel": "CODEX/graphs",
        "masks_rel": "CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p",
        "normalization_key": "to-range",
        "marker": "Cytokeratin",
        "abs_sampling_weights": False,
        "params_file": "docs/external_top_models_repro/search_spaces/other_datasets/codex_historical_simple.json",
        "fixed_config": "docs/external_top_models_repro/selected_configs/codex_historical_simple.json",
    },
}

VARIANTS = {
    "historical_simple_fixed_mask": {"stochastic": False, "unrestricted": False, "dynamic": False},
    "historical_simple_stochastic": {"stochastic": True, "unrestricted": False, "dynamic": False},
    "historical_simple_dynamic_resampling": {"stochastic": False, "unrestricted": False, "dynamic": True},
}


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def quote(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def stage_path(path: Path, stage_root: Path) -> str:
    return "/submission_ready_20260428/" + str(path.resolve().relative_to(stage_root.resolve()))


def copy_splits(args: argparse.Namespace, dataset: str, repeat: int) -> None:
    src = Path(args.split_source_root) / dataset / f"repeat_{repeat}"
    dst = Path(args.output_root) / dataset / f"repeat_{repeat}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("data_split.json", "data_split_no_val.json"):
        src_path = src / name
        dst_path = dst / name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing split source: {src_path}")
        if dst_path.exists() and dst_path.read_bytes() == src_path.read_bytes():
            continue
        if dst_path.exists() and not args.resume:
            raise FileExistsError(f"Refusing to overwrite split: {dst_path}; use --resume")
        shutil.copy2(src_path, dst_path)


def docker_command(args: argparse.Namespace, dataset: str, variant: str, repeat: int, splits: str, gpu: str) -> list[str]:
    cfg = DATASETS[dataset]
    variant_cfg = VARIANTS[variant]
    stage_root = Path(args.stage_root).resolve()
    artifact_root = Path(args.artifact_root).resolve()
    output_root = Path(args.output_root).resolve()
    graphs_dir = artifact_root / cfg["graphs_rel"]
    script = "scripts/run_dynamic_resampling_export_perf.py" if variant_cfg.get("dynamic") else "scripts/run_baseline_export_perf.py"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"CUDA_VISIBLE_DEVICES={gpu}",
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
        "-v",
        f"{ROOT}:/workspace",
        "-v",
        f"{stage_root}:/submission_ready_20260428",
        "-w",
        "/workspace",
        args.docker_image,
        "python",
        script,
        "--graphs_dir",
        stage_path(graphs_dir, stage_root),
        "--output_dir",
        stage_path(output_root / dataset, stage_root),
        "--normalization_key",
        cfg["normalization_key"],
        "--params_file",
        f"/workspace/{cfg['params_file']}",
        "--fixed_config",
        f"/workspace/{cfg['fixed_config']}",
        "--output_dirname",
        variant,
        "--repeat",
        str(repeat),
        "--splits",
        splits,
        "--no_validation",
    ]
    if variant_cfg.get("dynamic"):
        cmd.extend(
            [
                "--marker",
                cfg["marker"],
                "--n_subgraphs",
                str(args.n_subgraphs),
                "--n_hops",
                str(args.n_hops),
            ]
        )
        if cfg.get("abs_sampling_weights"):
            cmd.append("--abs_sampling_weights")
    else:
        cmd.extend(["--stage2_readout", "none", "--num_workers", "0"])
    if variant_cfg.get("dynamic"):
        pass
    elif variant_cfg["stochastic"]:
        cmd.extend(
            [
                "--stochastic_anchors",
                "--marker",
                cfg["marker"],
                "--n_subgraphs",
                str(args.n_subgraphs),
            ]
        )
        if variant_cfg["unrestricted"]:
            cmd.append("--stochastic_unrestricted")
    else:
        cmd.extend(["--subgraph_masks", stage_path(artifact_root / cfg["masks_rel"], stage_root)])
    return cmd


def execute_jobs(args: argparse.Namespace, jobs: list[tuple[str, str, int, str, list[str]]]) -> int:
    max_parallel = max(1, int(args.max_parallel))
    pending = list(jobs)
    running: list[tuple[subprocess.Popen, Path, str]] = []
    failures: list[str] = []
    while pending or running:
        while pending and len(running) < max_parallel:
            dataset, variant, repeat, _gpu, cmd = pending.pop(0)
            log_path = Path(args.output_root) / "experiment_logs" / f"{dataset}_{variant}_repeat_{repeat}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
            handle.write("Command: " + quote(cmd) + "\n\n")
            handle.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            proc._sorbet_log_handle = handle  # type: ignore[attr-defined]
            label = f"{dataset}/{variant}/repeat_{repeat}"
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
            subprocess.run(["sleep", "10"], check=False)
    if failures:
        print("\n".join(failures))
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--split-source-root", default=str(DEFAULT_SPLIT_SOURCE_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT / f"run_{timestamp()}"))
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS))
    parser.add_argument("--variants", nargs="+", default=sorted(VARIANTS), choices=sorted(VARIANTS))
    parser.add_argument("--repeats", default=None, help="Comma-separated repeats; default: 0 for smoke, 0-9 otherwise")
    parser.add_argument("--splits", default=None, help="Comma-separated splits; default: 0 for smoke, 0-4 otherwise")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--n-subgraphs", type=int, default=20)
    parser.add_argument("--n-hops", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def parse_indices(value: str | None, default: list[int]) -> list[int]:
    if value is None or value.strip() == "":
        return default
    return [int(item) for item in value.split(",") if item.strip()]


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    if output_root.exists() and not args.resume:
        raise SystemExit(f"Refusing to write into existing output root: {output_root}")
    repeats = parse_indices(args.repeats, [0] if args.smoke else list(range(10)))
    split_indices = parse_indices(args.splits, [0] if args.smoke else list(range(5)))
    splits = ",".join(str(idx) for idx in split_indices)
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one GPU id")

    print(f"# Output root: {output_root}")
    print(f"# Split source root: {Path(args.split_source_root).resolve()}")
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}")
    jobs: list[tuple[str, str, int, str, list[str]]] = []
    for dataset in args.datasets:
        for repeat in repeats:
            if args.execute:
                copy_splits(args, dataset, repeat)
        for variant in args.variants:
            for repeat in repeats:
                gpu = gpus[len(jobs) % len(gpus)]
                jobs.append((dataset, variant, repeat, gpu, docker_command(args, dataset, variant, repeat, splits, gpu)))

    for _, _, _, _, cmd in jobs:
        print(quote(cmd))
    if not args.execute:
        return 0
    output_root.mkdir(parents=True, exist_ok=True)
    return execute_jobs(args, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
