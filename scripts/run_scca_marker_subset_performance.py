#!/usr/bin/env python3
"""Prepare and run same-split marker-subset SORBET runs for Fig. 5."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path("/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current")
FULL_SUMMARY = ROOT / "docs/external_top_models_repro/metrics/final_summary.csv"
FIXED_CONFIG = ROOT / "docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json"
SPLIT_SOURCE = ROOT / "docs/external_top_models_repro/splits"
COSMX_GRAPHS = ROOT / "data/CosMx/graphs"
COSMX_MASK = ROOT / "data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def command_to_string(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def selected_and_excluded_markers(ranked_path: Path) -> tuple[list[str], list[str]]:
    rows = read_csv(ranked_path)
    selected = [row["marker"] for row in rows if int(float(row["selected"]))]
    excluded = [row["marker"] for row in rows if not int(float(row["selected"]))]
    if not selected:
        raise ValueError("No selected CosMx sparse CCA markers")
    if not excluded:
        policy = rows[0].get("selection_policy", "unknown") if rows else "unknown"
        value = rows[0].get("selection_value", "unknown") if rows else "unknown"
        raise ValueError(
            "No excluded CosMx markers; marker-subset ROC cannot be computed "
            f"under selection policy {policy}={value}"
        )
    return selected, excluded


def write_marker_file(path: Path, markers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if existing == markers:
            return
        raise FileExistsError(f"Refusing to overwrite marker file with different content: {path}")
    path.write_text("\n".join(markers) + "\n", encoding="utf-8")


def ensure_selected_summary(output_root: Path) -> None:
    path = output_root / "selected_configs_summary.csv"
    if path.is_file():
        return
    fields = [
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
    ]
    write_csv(
        path,
        [
            {
                "family": "uncertainty_heuristic",
                "config_path": str(FIXED_CONFIG),
                "config_sha256": sha256_file(FIXED_CONFIG),
                "validation_graph_auc_mean": 0.0,
                "validation_graph_auc_std": 0.0,
                "validation_subgraph_auc_mean": 0.0,
                "validation_subgraph_auc_std": 0.0,
                "config_total_hidden_units": 0,
                "config_total_layers": 0,
                "learning_rate": 0.001,
            }
        ],
        fields,
    )


def subset_graphs(graphs_dir: Path, markers_file: Path, output_dir: Path, *, resume: bool) -> None:
    if output_dir.is_dir() and any(output_dir.glob("*.h5py")):
        if resume:
            return
        raise FileExistsError(f"Refusing to overwrite existing subset graph root: {output_dir}")
    command = [
        sys.executable,
        "scripts/subset_graphs_by_markers.py",
        "--graphs_dir",
        str(graphs_dir),
        "--markers_file",
        str(markers_file),
        "--output_dir",
        str(output_dir),
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def model_search_command(graphs_dir: Path, output_root: Path, *, n_gpus: int, repeats: str) -> list[str]:
    return [
        sys.executable,
        "scripts/run_model_search_pipeline.py",
        "--stage",
        "final",
        "--graphs_dir",
        str(graphs_dir),
        "--subgraph_masks",
        str(COSMX_MASK),
        "--output_root",
        str(output_root),
        "--split_source_root",
        str(SPLIT_SOURCE),
        "--family_keys",
        "uncertainty_heuristic",
        "--final_repeats",
        repeats,
        "--n_gpus",
        str(n_gpus),
        "--ray_temp_base",
        str(Path("/tmp") / f"scca_marker_subset_{output_root.name}"),
    ]


def launch_command(command: list[str], log_path: Path, *, foreground: bool) -> int | None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("Command: " + command_to_string(command) + "\n\n")
        handle.flush()
        if foreground:
            proc = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            return int(proc.returncode)
        proc = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    return int(proc.pid)


def running_inside_docker() -> bool:
    return Path("/.dockerenv").exists()


def final_summary_row(output_root: Path) -> dict[str, Any] | None:
    path = output_root / "final_summary.csv"
    if not path.is_file():
        return None
    rows = read_csv(path)
    for row in rows:
        if row["family"] == "uncertainty_heuristic":
            return row
    return None


def official_full_row() -> dict[str, Any]:
    rows = read_csv(FULL_SUMMARY)
    for row in rows:
        if row["family"] == "uncertainty_heuristic":
            return {
                "marker_set": "full",
                "auroc": row.get("test_graph_auc_mean", row.get("mean_graph_auroc", "")),
                "auroc_std": row.get("test_graph_auc_std", row.get("std_graph_auroc", "")),
                "n_splits": row.get("n_splits", "50"),
                "status": "official_full_reference",
                "output_root": "outputs/model_search_10x5_docker",
            }
    raise ValueError(f"Could not find uncertainty_heuristic in {FULL_SUMMARY}")


def summarize_outputs(args: argparse.Namespace) -> int:
    output_root = args.output_root.resolve()
    run_root = output_root / "marker_subset_10x5"
    rows = [official_full_row()]
    missing = []
    for marker_set in ("scca_selected", "scca_excluded"):
        summary = final_summary_row(run_root / marker_set)
        if summary is None:
            missing.append(marker_set)
            continue
        rows.append(
            {
                "marker_set": marker_set,
                "auroc": summary["test_graph_auc_mean"],
                "auroc_std": summary["test_graph_auc_std"],
                "n_splits": summary["n_splits"],
                "status": "complete",
                "output_root": str(run_root / marker_set),
            }
        )
    status_rows = []
    for marker_set in ("full", "scca_selected", "scca_excluded"):
        if marker_set == "full":
            status = "complete"
            root = Path("outputs/model_search_10x5_docker")
        else:
            root = run_root / marker_set
            status = "complete" if final_summary_row(root) is not None else "missing_or_running"
        status_rows.append({"marker_set": marker_set, "status": status, "output_root": str(root)})
    write_csv(output_root / "marker_subset_performance_status.csv", status_rows, ["marker_set", "status", "output_root"])
    if missing:
        print(f"Marker-subset outputs are not complete yet: {', '.join(missing)}")
        return 1 if args.fail_on_missing else 0
    write_csv(
        output_root / "marker_subset_performance.csv",
        rows,
        ["marker_set", "auroc", "auroc_std", "n_splits", "status", "output_root"],
    )
    print(f"Wrote {output_root / 'marker_subset_performance.csv'}")
    return 0


def prepare_and_launch(args: argparse.Namespace) -> int:
    if running_inside_docker() and not args.foreground and not args.dry_run:
        raise RuntimeError(
            "Refusing to launch background marker-subset jobs from inside a short-lived Docker container. "
            "Use --foreground, run this script on the host, or launch an outer detached Docker container."
        )
    output_root = args.output_root.resolve()
    selected, excluded = selected_and_excluded_markers(output_root / "ranked_markers_cosmx.csv")
    marker_root = output_root / "marker_sets"
    selected_file = marker_root / "scca_selected_markers.txt"
    excluded_file = marker_root / "scca_excluded_markers.txt"
    write_marker_file(selected_file, selected)
    write_marker_file(excluded_file, excluded)

    graph_root = output_root / "marker_subset_graphs"
    subset_graphs(COSMX_GRAPHS, selected_file, graph_root / "scca_selected", resume=args.resume)
    subset_graphs(COSMX_GRAPHS, excluded_file, graph_root / "scca_excluded", resume=args.resume)

    run_root = output_root / "marker_subset_10x5"
    launch_rows = []
    for marker_set in ("scca_selected", "scca_excluded"):
        out = run_root / marker_set
        out.mkdir(parents=True, exist_ok=True)
        ensure_selected_summary(out)
        command = model_search_command(graph_root / marker_set, out, n_gpus=args.n_gpus, repeats=args.repeats)
        log_path = output_root / "logs" / f"{marker_set}_10x5.log"
        if args.dry_run:
            status: str | int = "dry_run"
            print(command_to_string(command))
        else:
            result = launch_command(command, log_path, foreground=args.foreground)
            status = f"exit_{result}" if args.foreground else f"pid_{result}"
        launch_rows.append(
            {
                "marker_set": marker_set,
                "n_markers": len(selected) if marker_set == "scca_selected" else len(excluded),
                "graphs_dir": str(graph_root / marker_set),
                "output_root": str(out),
                "log_path": str(log_path),
                "status": status,
                "command": command_to_string(command),
            }
        )
    write_csv(
        output_root / "marker_subset_launch_manifest.csv",
        launch_rows,
        ["marker_set", "n_markers", "graphs_dir", "output_root", "log_path", "status", "command"],
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--repeats", default="all")
    parser.add_argument("--fail-on-missing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rc = 0
    if args.launch:
        rc = max(rc, prepare_and_launch(args))
    if args.summarize or not args.launch:
        rc = max(rc, summarize_outputs(args))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
