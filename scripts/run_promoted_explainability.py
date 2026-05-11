#!/usr/bin/env python3
"""Print or run promoted-model explainability commands for CosMx, IMC, and CODEX."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "explainability_runs" / "promoted_uncertainty_heuristic_dataset_norm_001"
REFERENCE_DATA_ROOT = Path("/banach1/joe/projects/SORBET/data")
REFERENCE_COSMX_PROCESSED = Path("/banach1/joe/SORBET_raw/data/CosMx/processed_data")

DATASETS = {
    "cosmx": {
        "graphs": "/workspace/data/CosMx/graphs",
        "mask": "/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p",
        "normalization": "spanorm_to_range",
        "location": "/submission_ready_20260428/explainability_locations/cosmx_combined_polygons.p",
        "location_kind": "polygons",
    },
    "imc": {
        "graphs": "/submission_ready_20260428/regenerated/IMC/graphs",
        "mask": "/submission_ready_20260428/regenerated/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "normalization": "z-normalize",
        "location": "/submission_ready_20260428/explainability_locations/imc_cell_locations.p",
        "location_kind": "scatter",
    },
    "codex": {
        "graphs": "/submission_ready_20260428/regenerated/CODEX/graphs",
        "mask": "/submission_ready_20260428/regenerated/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p",
        "normalization": "to-range",
        "location": "/submission_ready_20260428/explainability_locations/codex_cell_locations.p",
        "location_kind": "scatter",
    },
}


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def quote(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def docker_prefix(args: argparse.Namespace) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=16g",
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
        "-v",
        f"{ROOT}:/workspace",
        "-v",
        "/banach1:/banach1",
        "-v",
        f"{Path(args.stage_root).resolve()}:/submission_ready_20260428",
        "-v",
        f"{REFERENCE_DATA_ROOT}:/reference_data:ro",
        "-v",
        f"{REFERENCE_COSMX_PROCESSED}:/reference_cosmx_processed:ro",
        "-w",
        "/workspace",
        args.docker_image,
    ]


def location_command(args: argparse.Namespace, dataset: str) -> list[str]:
    base = docker_prefix(args)
    cfg = DATASETS[dataset]
    if dataset == "cosmx":
        return base + [
            "python",
            "scripts/0_preprocess_cosmx_polygons.py",
            "--graphs_directory",
            cfg["graphs"],
            "--polygons_files",
            "/reference_cosmx_processed/Run{0}_TMA{1}-polygons.csv",
            "--output_file",
            cfg["location"],
        ]
    return base + [
        "python",
        "scripts/generate_dataset_locations.py",
        dataset,
        "--raw-dir",
        f"/reference_data/{dataset.upper()}/raw_data",
        "--output-file",
        cfg["location"],
    ]


def explainability_command(args: argparse.Namespace, dataset: str) -> list[str]:
    cfg = DATASETS[dataset]
    output_dir = f"/submission_ready_20260428/{Path(args.output_root).resolve().relative_to(Path(args.stage_root).resolve())}/{dataset}"
    cmd = docker_prefix(args) + [
        "python",
        "scripts/run_combined_promoted_explainability.py",
        "--dataset",
        dataset,
        "--graphs-dir",
        cfg["graphs"],
        "--subgraph-masks",
        cfg["mask"],
        "--normalization-key",
        cfg["normalization"],
        "--fixed-config",
        "/workspace/docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json",
        "--output-dir",
        output_dir,
        "--locations-file",
        cfg["location"],
    ]
    if cfg["location_kind"] == "polygons":
        cmd.append("--locations-are-polygons")
    if args.resume:
        cmd.append("--resume")
    if args.skip_plots:
        cmd.append("--skip-plots")
    return cmd


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + quote(cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def stage_host_path(args: argparse.Namespace, container_path: str) -> Path:
    prefix = "/submission_ready_20260428/"
    if not container_path.startswith(prefix):
        raise ValueError(f"Expected a /submission_ready_20260428 path, got {container_path}")
    return Path(args.stage_root).resolve() / container_path.removeprefix(prefix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--datasets", nargs="+", default=("cosmx", "imc", "codex"), choices=sorted(DATASETS))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    if args.execute and output_root.exists() and not args.resume:
        raise SystemExit(f"Refusing to write into existing explainability root: {output_root}")

    print(f"# Output root: {output_root}")
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}")
    commands: list[tuple[str, str, list[str]]] = []
    for dataset in args.datasets:
        commands.append((dataset, "locations", location_command(args, dataset)))
        commands.append((dataset, "explainability", explainability_command(args, dataset)))
    for _, _, cmd in commands:
        print(quote(cmd))
    if not args.execute:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    for dataset, kind, cmd in commands:
        if args.resume and kind == "locations":
            location_path = stage_host_path(args, DATASETS[dataset]["location"])
            if location_path.exists():
                print(f"Skipping existing {dataset} locations: {location_path}")
                continue
        rc = run_logged(cmd, output_root / "logs" / f"{dataset}_{kind}.log")
        if rc != 0:
            print(f"{dataset} {kind} failed; see {output_root / 'logs' / f'{dataset}_{kind}.log'}")
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
