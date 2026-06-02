#!/usr/bin/env python3
"""Command surface for sparse-CCA marker-prioritization deliverables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_CV_SUMMARY = ROOT / "docs/external_top_models_repro/metrics/sparse_cca_cv_summary_20260512.csv"
DEFAULT_OUTPUT_ROOT = STAGE_ROOT / "downstream_runs/sparse_cca_marker_prioritization_current"

DATASET_CONFIG = {
    "cosmx": {
        "reasoning_root": STAGE_ROOT / "downstream_runs/sparse_cca_promoted_20260512_full_001/cosmx",
        "graphs": Path("/home/shay/SORBET/data/CosMx/graphs"),
        "data_key": "spanorm_to_range",
    },
    "imc": {
        "reasoning_root": STAGE_ROOT / "downstream_runs/sparse_cca_promoted_20260512_full_001/imc",
        "graphs": STAGE_ROOT / "regenerated/IMC/graphs",
        "data_key": "z-normalize",
    },
    "codex": {
        "reasoning_root": STAGE_ROOT / "downstream_runs/sparse_cca_promoted_20260512_full_001/codex",
        "graphs": STAGE_ROOT / "regenerated/CODEX/graphs",
        "data_key": "to-range",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cv_lambdas(path: Path) -> dict[str, float]:
    return {row["dataset"]: float(row["best_lambda_x"]) for row in read_csv(path)}


def command_to_string(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def ensure_link(link_path: Path, target: Path, *, resume: bool) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    target = target.resolve()
    if link_path.exists() or link_path.is_symlink():
        if resume:
            return
        raise FileExistsError(f"Refusing to overwrite existing path: {link_path}")
    link_path.symlink_to(target)


def prepare_combined_output_root(dataset: str, output_dir: Path, *, resume: bool) -> None:
    source_root = Path(DATASET_CONFIG[dataset]["reasoning_root"])
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("models", "statistics", "embeddings", "plots"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    ensure_link(output_dir / "cell_embeddings.npz", source_root / "cell_embeddings.npz", resume=resume)
    ensure_link(output_dir / "sg_embeddings.npz", source_root / "sg_embeddings.npz", resume=resume)


def combined_commands(args: argparse.Namespace) -> list[dict[str, object]]:
    lambdas = cv_lambdas(args.cv_summary)
    rows: list[dict[str, object]] = []
    for dataset in args.datasets:
        cfg = DATASET_CONFIG[dataset]
        output_dir = args.output_root / dataset
        command = [
            "python",
            "scripts/5_2_fit_sparse_cca_combined.py",
            str(output_dir),
            str(cfg["graphs"]),
            str(cfg["data_key"]),
            str(lambdas[dataset]),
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
            "5",
            "--hops",
            args.hops,
            "--resume_component_checkpoints",
            "--fail_on_incomplete",
        ]
        if args.max_cells:
            command.extend(["--max_cells", str(args.max_cells)])
        if args.resume:
            command.append("--resume_existing")
        rows.append(
            {
                "dataset": dataset,
                "step": "combined_sparse_cca",
                "output_dir": str(output_dir),
                "graphs": str(cfg["graphs"]),
                "data_key": cfg["data_key"],
                "lambda_x": lambdas[dataset],
                "command": command_to_string(command),
            }
        )
    return rows


def execute_commands(rows: list[dict[str, object]]) -> None:
    for row in rows:
        command = shlex.split(str(row["command"]))
        print(f"[execute] {row['dataset']} {row['step']}")
        print(row["command"])
        subprocess.run(command, cwd=ROOT, check=True)


def do_combined(args: argparse.Namespace) -> int:
    rows = combined_commands(args)
    for row in rows:
        print(row["command"])
    if args.command_log:
        write_csv(args.command_log, rows, ["dataset", "step", "output_dir", "graphs", "data_key", "lambda_x", "command"])
        print(f"Wrote {args.command_log}")
    if args.execute:
        for row in rows:
            prepare_combined_output_root(str(row["dataset"]), Path(str(row["output_dir"])), resume=args.resume)
        execute_commands(rows)
        full_dataset_set = set(args.datasets) == set(DATASET_CONFIG)
        full_hop_set = {int(h.strip()) for h in args.hops.split(",") if h.strip()} == {0, 1, 2, 3}
        if args.skip_summary or not (full_dataset_set and full_hop_set):
            print("Skipping all-dataset sparse CCA marker-program summary for partial combined run.")
        else:
            summarize_cmd = [
                "python",
                "scripts/summarize_sparse_cca_marker_programs.py",
                "--output-root",
                str(args.output_root),
            ]
            print(command_to_string(summarize_cmd))
            subprocess.run(summarize_cmd, cwd=ROOT, check=True)
    else:
        print("Dry-run only. Pass --execute to launch combined sparse CCA.")
    return 0


def do_local_moran(args: argparse.Namespace) -> int:
    required = args.output_root / "marker_weight_norms.csv"
    output = args.output_root / "local_moran_summary.csv"
    detail = args.output_root / "local_moran_detail.csv"
    manifest = args.output_root / "local_moran_manifest.csv"
    command = [
        "python",
        "scripts/compute_sparse_cca_local_moran.py",
        "--marker-weights",
        str(required),
        "--output",
        str(output),
        "--detail-output",
        str(detail),
        "--manifest-output",
        str(manifest),
        "--datasets",
        *args.datasets,
        "--nperms",
        str(args.nperms),
        "--shell-size",
        str(args.shell_size),
        "--workers",
        str(args.workers),
    ]
    if args.max_markers:
        command.extend(["--max-markers", str(args.max_markers)])
    if args.max_graphs:
        command.extend(["--max-graphs", str(args.max_graphs)])
    rows = [
        {
            "step": "local_moran",
            "required_input": str(required),
            "output": str(output),
            "status": "ready_to_run" if required.is_file() else "blocked_missing_ranked_markers",
            "command": command_to_string(command),
        }
    ]
    if args.command_log:
        write_csv(args.command_log, rows, ["step", "required_input", "output", "status", "command"])
        print(f"Wrote {args.command_log}")
    for row in rows:
        print(f"{row['status']}: {row['command']}")
    if args.execute and rows[0]["status"] != "ready_to_run":
        raise SystemExit("Local Moran's I is blocked until ranked sparse-CCA marker outputs exist.")
    if args.execute:
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


def do_marker_subset(args: argparse.Namespace) -> int:
    required = args.output_root / "ranked_markers_cosmx.csv"
    command = [
        "python",
        "scripts/run_scca_marker_subset_performance.py",
        "--output-root",
        str(args.output_root),
        "--n-gpus",
        str(args.n_gpus),
        "--repeats",
        str(args.repeats),
    ]
    if args.launch:
        command.append("--launch")
    if args.summarize:
        command.append("--summarize")
    if args.resume:
        command.append("--resume")
    if args.foreground:
        command.append("--foreground")
    if args.dry_run:
        command.append("--dry-run")
    if args.fail_on_missing:
        command.append("--fail-on-missing")
    rows = [
        {
            "step": "marker_subset_performance",
            "required_input": str(required),
            "output": str(args.output_root / "marker_subset_performance.csv"),
            "status": "ready_to_plan" if required.is_file() else "blocked_missing_cosmx_ranked_markers",
            "command": command_to_string(command),
        }
    ]
    if args.command_log:
        write_csv(args.command_log, rows, ["step", "required_input", "output", "status", "command"])
        print(f"Wrote {args.command_log}")
    for row in rows:
        print(f"{row['status']}: {row['command']}")
    if args.execute and rows[0]["status"] != "ready_to_plan":
        raise SystemExit("Marker-subset performance is blocked until CosMx ranked sparse-CCA markers exist.")
    if args.execute:
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


def do_summarize(args: argparse.Namespace) -> int:
    files = [
        "marker_weight_norms.csv",
        "marker_program_heatmap_source.csv",
        "ranked_markers_cosmx.csv",
        "ranked_markers_imc.csv",
        "ranked_markers_codex.csv",
        "local_moran_summary.csv",
        "local_moran_detail.csv",
        "marker_subset_performance.csv",
        "sparse_cca_artifact_manifest.csv",
    ]
    rows = []
    for name in files:
        path = args.output_root / name
        rows.append({"artifact": name, "path": str(path), "exists": int(path.is_file()), "size_bytes": path.stat().st_size if path.is_file() else 0})
    write_csv(args.summary_output, rows, ["artifact", "path", "exists", "size_bytes"])
    print(f"Wrote {args.summary_output}")
    missing = [row["artifact"] for row in rows if not row["exists"]]
    if missing:
        print("Missing sparse-CCA marker-prioritization artifacts:")
        for item in missing:
            print(f"- {item}")
        return 1 if args.fail_on_missing else 0
    return 0


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--command-log", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    combined = sub.add_parser("combined")
    add_common(combined)
    combined.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    combined.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIG), default=["cosmx", "imc", "codex"])
    combined.add_argument("--max-iters", type=int, default=100)
    combined.add_argument("--learning-rate", type=float, default=1e-2)
    combined.add_argument("--batch-size", type=int, default=262144)
    combined.add_argument("--max-cells", type=int, default=0)
    combined.add_argument("--init-max-rows", type=int, default=50000)
    combined.add_argument("--init-seed", type=int, default=0)
    combined.add_argument("--init-method", choices=["cca", "cov_svd"], default="cov_svd")
    combined.add_argument("--hops", default="0,1,2,3")
    combined.add_argument("--skip-summary", action="store_true")
    combined.set_defaults(func=do_combined)

    local_moran = sub.add_parser("local-moran")
    add_common(local_moran)
    local_moran.add_argument("--datasets", nargs="+", default=["cosmx"], choices=sorted(DATASET_CONFIG))
    local_moran.add_argument("--nperms", type=int, default=99)
    local_moran.add_argument("--shell-size", type=int, default=3)
    local_moran.add_argument("--max-markers", type=int, default=0)
    local_moran.add_argument("--max-graphs", type=int, default=0)
    local_moran.add_argument("--workers", type=int, default=1)
    local_moran.set_defaults(func=do_local_moran)

    marker_subset = sub.add_parser("marker-subset-performance")
    add_common(marker_subset)
    marker_subset.add_argument("--launch", action="store_true")
    marker_subset.add_argument("--summarize", action="store_true")
    marker_subset.add_argument("--foreground", action="store_true")
    marker_subset.add_argument("--dry-run", action="store_true")
    marker_subset.add_argument("--n-gpus", type=int, default=1)
    marker_subset.add_argument("--repeats", default="all")
    marker_subset.add_argument("--fail-on-missing", action="store_true")
    marker_subset.set_defaults(func=do_marker_subset)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    summarize.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_status_20260521.csv",
    )
    summarize.add_argument("--fail-on-missing", action="store_true")
    summarize.set_defaults(func=do_summarize)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
