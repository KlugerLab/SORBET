#!/usr/bin/env python3
"""Prepare and optionally run a run_5612 -> run_5619 batch holdout for top models."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, List


FAMILIES = ("subgraph_attention", "uncertainty_heuristic", "dispersion_shrinkage")


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def shell_join(parts: Iterable[str]) -> str:
    escaped = []
    for part in parts:
        if part.replace("/", "").replace(".", "").replace("_", "").replace("-", "").replace(":", "").isalnum():
            escaped.append(part)
        else:
            escaped.append("'" + part.replace("'", "'\"'\"'") + "'")
    return " ".join(escaped)


def graph_ids(graphs_dir: Path, prefix: str) -> List[str]:
    ids = sorted(path.stem for path in graphs_dir.glob(f"{prefix}_fov_*.h5py"))
    if not ids:
        raise FileNotFoundError(f"No graph files found in {graphs_dir} for prefix {prefix}")
    return ids


def docker_command(repo_root: Path, image: str, output_root: Path, family: str) -> List[str]:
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
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        "-e",
        "NUMBA_CACHE_DIR=/tmp/numba-cache",
        "-v",
        f"{repo_root}:/workspace",
        "-w",
        "/workspace",
        image,
        "python",
        "scripts/run_baseline_export_perf.py",
        "--graphs_dir",
        "/workspace/data/CosMx/graphs",
        "--output_dir",
        f"/workspace/{output_root}",
        "--subgraph_masks",
        "/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p",
        "--normalization_key",
        "spanorm_to_range",
        "--params_file",
        f"/workspace/docs/external_top_models_repro/search_spaces/final/{family}.json",
        "--output_dirname",
        f"{family}_batch_holdout_run5612_to_run5619",
        "--repeat",
        "0",
        "--splits",
        "0",
        "--stage2_readout",
        "none",
        "--fixed_config",
        f"/workspace/docs/external_top_models_repro/selected_configs/{family}.json",
        "--no_validation",
    ]


def write_split_files(output_root: Path, train_ids: List[str], test_ids: List[str]) -> None:
    repeat_dir = output_root / "repeat_0"
    repeat_dir.mkdir(parents=True, exist_ok=False)
    with (repeat_dir / "data_split_no_val.json").open("w") as handle:
        json.dump([[train_ids, test_ids]], handle)
    with (repeat_dir / "data_split.json").open("w") as handle:
        json.dump([[train_ids, [], test_ids]], handle)
    manifest = {
        "protocol": "batch_holdout",
        "train_selector": "run_5612",
        "test_selector": "run_5619",
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "note": "Separate robustness benchmark; does not replace official 10x5 held-out CV metric.",
    }
    with (output_root / "batch_holdout_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", default=f"outputs/model_search_10x5_docker_batch_holdout_{timestamp()}")
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without creating outputs or running models.")
    parser.add_argument("--execute", action="store_true", help="Create split files and execute Docker training commands.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_root = Path(args.output_root)
    graphs_dir = repo_root / "data" / "CosMx" / "graphs"
    train_ids = graph_ids(graphs_dir, "run_5612")
    test_ids = graph_ids(graphs_dir, "run_5619")

    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing output root: {output_root}")
    commands = [docker_command(repo_root, args.docker_image, output_root, family) for family in FAMILIES]

    print(f"Batch holdout train graphs: {len(train_ids)} run_5612")
    print(f"Batch holdout test graphs: {len(test_ids)} run_5619")
    print(f"Output root: {output_root}")
    for command in commands:
        print(shell_join(command))

    if args.dry_run or not args.execute:
        print("Dry run only. Re-run with --execute to create the output root and train the models.")
        return 0

    write_split_files(output_root, train_ids, test_ids)
    for command in commands:
        subprocess.run(command, cwd=repo_root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
