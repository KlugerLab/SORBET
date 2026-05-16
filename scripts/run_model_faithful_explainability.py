#!/usr/bin/env python3
"""Run model-faithful CPS/IDWS explainability for promoted datasets.

This wrapper reuses the already regenerated promoted combined-model embeddings
and computes the new attribution-weighted CPS/IDWS scores into a fresh output
root. It then regenerates IDWS UMAP and per-graph tissue plots from those
precomputed scores without overwriting the older explainability packet.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_SOURCE_EXPLAINABILITY_ROOT = (
    DEFAULT_STAGE_ROOT / "explainability_runs" / "promoted_uncertainty_heuristic_dataset_norm_001"
)
DEFAULT_CPS_ROOT = DEFAULT_STAGE_ROOT / "downstream_runs" / "model_faithful_cps_by_dataset_20260516_001"
DEFAULT_OUTPUT_ROOT = (
    DEFAULT_STAGE_ROOT / "explainability_runs" / "promoted_uncertainty_heuristic_model_faithful_idws_20260516_001"
)

DATASETS = {
    "cosmx": {
        "location": DEFAULT_STAGE_ROOT / "explainability_locations" / "cosmx_combined_polygons.p",
        "locations_are_polygons": True,
    },
    "imc": {
        "location": DEFAULT_STAGE_ROOT / "explainability_locations" / "imc_cell_locations.p",
        "locations_are_polygons": False,
    },
    "codex": {
        "location": DEFAULT_STAGE_ROOT / "explainability_locations" / "codex_cell_locations.p",
        "locations_are_polygons": False,
    },
}


def quote(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def docker_prefix(args: argparse.Namespace) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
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
        "-w",
        "/workspace",
        args.docker_image,
    ]


def attribution_command(args: argparse.Namespace, dataset: str) -> list[str]:
    source_root = Path(args.source_explainability_root).resolve() / dataset
    output_root = Path(args.cps_root).resolve() / dataset
    cmd = docker_prefix(args) + [
        "python",
        "scripts/run_model_faithful_cps_attribution.py",
        "--model-root",
        str(source_root / "models" / "combined"),
        "--subgraphs-dir",
        str(source_root / "_subgraphs_tmp"),
        "--cell-embedding-npz",
        str(source_root / "cell_embeddings.npz"),
        "--subgraph-embedding-npz",
        str(source_root / "sg_embeddings.npz"),
        "--output-root",
        str(output_root),
        "--ig-steps",
        str(args.ig_steps),
        "--baseline",
        str(args.baseline),
        "--random-trials",
        str(args.random_trials),
        "--idws-p",
        str(args.idws_p),
    ]
    if args.max_subgraphs:
        cmd.extend(["--max-subgraphs", str(args.max_subgraphs)])
    if args.resume:
        cmd.append("--resume")
    return cmd


def plot_commands(args: argparse.Namespace, dataset: str) -> list[list[str]]:
    output_root = Path(args.output_root).resolve() / dataset
    cps_root = Path(args.cps_root).resolve() / dataset
    location = DATASETS[dataset]["location"]
    idw_scores = "model_faithful_idw_scores.npz"
    commands = [
        docker_prefix(args)
        + [
            "python",
            "scripts/3_1_plot_idws_embeddings.py",
            str(output_root),
            str(args.umap_k),
            "-p",
            str(args.idws_p),
            "--idw_scores_filename",
            idw_scores,
            "--precomputed_scores_npz",
            str(cps_root / "attribution_weighted_idws_scores.npz"),
        ],
        docker_prefix(args)
        + [
            "python",
            "scripts/3_2_plot_idws_cell_plots.py",
            str(output_root),
            str(location),
            "-p",
            str(args.idws_p),
            "--idw_scores_filename",
            idw_scores,
        ],
    ]
    if DATASETS[dataset]["locations_are_polygons"]:
        commands[-1].append("--is_polygons")
    return commands


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + quote(cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def ensure_link(link_path: Path, target: Path, *, resume: bool) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        if resume:
            return
        raise FileExistsError(f"Refusing to overwrite existing path: {link_path}")
    link_path.symlink_to(target)


def prepare_reasoning_like_root(args: argparse.Namespace, dataset: str) -> None:
    source_root = Path(args.source_explainability_root).resolve() / dataset
    output_root = Path(args.output_root).resolve() / dataset
    if output_root.exists() and any(output_root.iterdir()) and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing output root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    for subdir in ("models", "statistics", "embeddings", "plots", "logs"):
        (output_root / subdir).mkdir(parents=True, exist_ok=True)
    ensure_link(output_root / "cell_embeddings.npz", source_root / "cell_embeddings.npz", resume=args.resume)
    ensure_link(output_root / "sg_embeddings.npz", source_root / "sg_embeddings.npz", resume=args.resume)
    ensure_link(
        output_root / "embeddings" / "cell_niche_embedding_dimred_coords.npz",
        source_root / "embeddings" / "cell_niche_embedding_dimred_coords.npz",
        resume=args.resume,
    )
    ensure_link(
        output_root / "embeddings" / "subgraph_embedding_dimred_coords.npz",
        source_root / "embeddings" / "subgraph_embedding_dimred_coords.npz",
        resume=args.resume,
    )


def summarize(args: argparse.Namespace) -> None:
    summary_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        cps_root = Path(args.cps_root).resolve() / dataset
        output_root = Path(args.output_root).resolve() / dataset
        summary_path = cps_root / "model_faithful_cps_summary.json"
        if summary_path.exists():
            with summary_path.open(encoding="utf-8") as handle:
                row = json.load(handle)
            row = {"dataset": dataset, **row, "plot_root": str(output_root)}
            summary_rows.append(row)
        for root, artifact_group in ((cps_root, "cps_attribution"), (output_root, "idws_tissue_plots")):
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() and not path.is_symlink():
                    continue
                row = {
                    "dataset": dataset,
                    "artifact_group": artifact_group,
                    "path": str(path),
                    "relative_path": str(path.relative_to(root)),
                    "is_symlink": bool(path.is_symlink()),
                    "size_bytes": "",
                    "sha256": "",
                    "symlink_target": "",
                }
                if path.is_symlink():
                    row["symlink_target"] = os.readlink(path)
                else:
                    row["size_bytes"] = int(path.stat().st_size)
                    row["sha256"] = sha256_file(path)
                manifest_rows.append(row)
    if summary_rows and args.write_summary:
        write_csv(Path(args.write_summary), summary_rows)
    if manifest_rows and args.write_manifest:
        write_csv(Path(args.write_manifest), manifest_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-explainability-root", default=str(DEFAULT_SOURCE_EXPLAINABILITY_ROOT))
    parser.add_argument("--cps-root", default=str(DEFAULT_CPS_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--datasets", nargs="+", default=("cosmx", "imc", "codex"), choices=sorted(DATASETS))
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-attribution", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--max-subgraphs", type=int, default=0)
    parser.add_argument("--ig-steps", type=int, default=24)
    parser.add_argument("--baseline", choices=["zero", "mean"], default="zero")
    parser.add_argument("--random-trials", type=int, default=5)
    parser.add_argument("--idws-p", type=float, default=3.0)
    parser.add_argument("--umap-k", type=int, default=10)
    parser.add_argument(
        "--write-summary",
        default="docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv",
    )
    parser.add_argument(
        "--write-manifest",
        default="docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}")
    print(f"# CPS root: {Path(args.cps_root).resolve()}")
    print(f"# Plot root: {Path(args.output_root).resolve()}")

    commands: list[tuple[str, str, list[str]]] = []
    for dataset in args.datasets:
        if not args.skip_attribution:
            commands.append((dataset, "attribution", attribution_command(args, dataset)))
        if not args.skip_plots and not args.max_subgraphs:
            commands.extend((dataset, f"plot_{idx}", cmd) for idx, cmd in enumerate(plot_commands(args, dataset)))

    for _, _, cmd in commands:
        print(quote(cmd))
    if not args.execute:
        return 0

    for dataset in args.datasets:
        if not args.skip_plots and not args.max_subgraphs:
            prepare_reasoning_like_root(args, dataset)

    for dataset, step, cmd in commands:
        if args.resume and step == "attribution" and (Path(args.cps_root).resolve() / dataset / "model_faithful_cps_summary.json").exists():
            print(f"Skipping existing {dataset} attribution")
            continue
        rc = run_logged(cmd, Path(args.output_root).resolve() / "logs" / f"{dataset}_{step}.log")
        if rc != 0:
            print(f"{dataset} {step} failed; see {Path(args.output_root).resolve() / 'logs' / f'{dataset}_{step}.log'}")
            return rc
    summarize(args)
    print("Model-faithful explainability complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
