#!/usr/bin/env python3
"""Audit the CosMx graph-generation pipeline against the older reference code.

This audit is intentionally about graph creation, not model training. It compares:

1. Current repo graph-generation scripts and graph files.
2. The older reference code under /banach1/joe/share/SORBET.
3. The historical graph files under /banach1/joe/projects/SORBET/data/CosMx/graphs.

It writes a markdown report plus CSV/diff artifacts under docs/.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import h5py
import numpy as np
import pandas as pd


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_REPO = Path("/banach1/joe/share/SORBET")
DEFAULT_HISTORICAL_GRAPHS = Path("/banach1/joe/projects/SORBET/data/CosMx/graphs")
DEFAULT_RAW_DIR = Path("/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata")
DEFAULT_PROCESSED_DIR = Path("/banach1/joe/SORBET_raw/data/CosMx/processed_data")
DEFAULT_OUT_DIR = DEFAULT_REPO_ROOT / "docs/cosmx_graph_generation_pipeline"
DEFAULT_REPORT = DEFAULT_REPO_ROOT / "docs/COSMX_GRAPH_GENERATION_PIPELINE_AUDIT.md"

SKIPPED_FOVS = {("run_5612", 10), ("run_5619", 18), ("run_5619", 23)}


@dataclass
class GraphSummary:
    graph_id: str
    path: Path
    exists: bool
    size_bytes: int | None = None
    sha256: str | None = None
    node_count: int | None = None
    edge_count: int | None = None
    label: str | None = None
    node_data_keys: list[str] | None = None
    node_data_shapes: dict[str, list[int]] | None = None
    error: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(path: Path) -> str:
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(path: Path) -> str:
    if not (path / ".git").exists():
        return "not a git repo"
    try:
        return subprocess.check_output(
            [
                "git",
                f"--git-dir={path / '.git'}",
                f"--work-tree={path}",
                "rev-parse",
                "--short",
                "HEAD",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def graph_summary(path: Path) -> GraphSummary:
    summary = GraphSummary(graph_id=path.stem, path=path, exists=path.exists())
    if not path.exists():
        return summary
    summary.size_bytes = path.stat().st_size
    summary.sha256 = sha256_file(path)
    try:
        with h5py.File(path, "r") as h5:
            summary.node_count = int(h5["vertices"].shape[0])
            summary.edge_count = int(h5["edges"].shape[0])
            if "graph_label" in h5:
                summary.label = json.dumps(np.asarray(h5["graph_label"]).reshape(-1).tolist())
            shapes: dict[str, list[int]] = {}
            if "node_data" in h5:
                for key in sorted(h5["node_data"].keys()):
                    data_path = f"node_data/{key}/data"
                    if data_path in h5:
                        shapes[key] = [int(v) for v in h5[data_path].shape]
            summary.node_data_shapes = shapes
            summary.node_data_keys = sorted(shapes)
    except Exception as exc:  # noqa: BLE001 - audit should keep going.
        summary.error = repr(exc)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_cell_sets(path: Path) -> dict[int, set[int]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["fov", "cell_ID"])
    out: dict[int, set[int]] = {}
    for fov, grp in df.groupby("fov"):
        out[int(fov)] = set(int(v) for v in grp["cell_ID"].dropna().values)
    return out


def graph_id_for(run: str, fov: int) -> str:
    if run == "run_5612":
        return f"run_5612_fov_{fov}"
    if run == "run_5619":
        return f"run_5619_fov_{fov}"
    raise ValueError(run)


def build_raw_processed_count_rows(
    *,
    raw_dir: Path,
    processed_dir: Path,
    current_graphs: dict[str, GraphSummary],
    historical_graphs: dict[str, GraphSummary],
) -> list[dict[str, Any]]:
    files = {
        "run_5612": {
            "raw": raw_dir / "Run5612_TMA1_exprMat_file.csv",
            "processed_marker": processed_dir / "tma_1_run_5612_processed.csv",
            "metadata": processed_dir / "metadata_tma_1_run5612.csv",
        },
        "run_5619": {
            "raw": raw_dir / "Run5619_TMA2_exprMat_file.csv",
            "processed_marker": processed_dir / "tma_2_run_5619_processed.csv",
            "metadata": processed_dir / "metadata_tma_2_run5619.csv",
        },
    }
    rows: list[dict[str, Any]] = []
    for run, paths in files.items():
        raw_sets = read_cell_sets(paths["raw"])
        processed_sets = read_cell_sets(paths["processed_marker"])
        metadata_sets = read_cell_sets(paths["metadata"])
        fovs = sorted(set(raw_sets) | set(processed_sets) | set(metadata_sets))
        for fov in fovs:
            if (run, fov) in SKIPPED_FOVS:
                continue
            gid = graph_id_for(run, fov)
            raw = raw_sets.get(fov, set())
            processed = processed_sets.get(fov, set())
            metadata = metadata_sets.get(fov, set())
            current = current_graphs.get(gid)
            historical = historical_graphs.get(gid)
            raw_metadata_intersection = raw & metadata
            processed_metadata_intersection = processed & metadata
            rows.append(
                {
                    "graph_id": gid,
                    "run": run,
                    "fov": fov,
                    "raw_expr_cells": len(raw),
                    "processed_marker_cells": len(processed),
                    "metadata_cells": len(metadata),
                    "raw_metadata_intersection_cells": len(raw_metadata_intersection),
                    "processed_metadata_intersection_cells": len(processed_metadata_intersection),
                    "current_graph_nodes": current.node_count if current else "",
                    "historical_graph_nodes": historical.node_count if historical else "",
                    "current_minus_historical_nodes": (
                        current.node_count - historical.node_count
                        if current and historical and current.node_count is not None and historical.node_count is not None
                        else ""
                    ),
                    "raw_intersection_minus_current_nodes": (
                        len(raw_metadata_intersection) - current.node_count
                        if current and current.node_count is not None
                        else ""
                    ),
                    "processed_intersection_minus_historical_nodes": (
                        len(processed_metadata_intersection) - historical.node_count
                        if historical and historical.node_count is not None
                        else ""
                    ),
                }
            )
    return rows


def diff_files(current: Path, reference: Path, out_path: Path) -> tuple[bool, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not current.exists() and not reference.exists():
        out_path.write_text("Both files are missing.\n")
        return False, "both missing"
    if not reference.exists():
        out_path.write_text(f"Reference file missing: {reference}\nCurrent file exists: {current}\n")
        return False, "reference missing"
    if not current.exists():
        out_path.write_text(f"Current file missing: {current}\nReference file exists: {reference}\n")
        return False, "current missing"
    current_lines = current.read_text(errors="ignore").splitlines(keepends=True)
    reference_lines = reference.read_text(errors="ignore").splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            reference_lines,
            current_lines,
            fromfile=str(reference),
            tofile=str(current),
        )
    )
    out_path.write_text("".join(diff) if diff else "No differences.\n")
    return len(diff) == 0, f"{len(diff)} diff lines"


def graph_comparison_rows(current_graph_dir: Path, historical_graph_dir: Path) -> tuple[list[dict[str, Any]], dict[str, GraphSummary], dict[str, GraphSummary]]:
    current = {p.stem: graph_summary(p) for p in sorted(current_graph_dir.glob("*.h5py"))}
    historical = {p.stem: graph_summary(p) for p in sorted(historical_graph_dir.glob("*.h5py"))}
    graph_ids = sorted(set(current) | set(historical))
    rows: list[dict[str, Any]] = []
    for gid in graph_ids:
        cur = current.get(gid) or GraphSummary(gid, current_graph_dir / f"{gid}.h5py", False)
        old = historical.get(gid) or GraphSummary(gid, historical_graph_dir / f"{gid}.h5py", False)
        rows.append(
            {
                "graph_id": gid,
                "current_path": str(cur.path),
                "historical_path": str(old.path),
                "current_exists": cur.exists,
                "historical_exists": old.exists,
                "same_sha256": cur.sha256 == old.sha256 if cur.sha256 and old.sha256 else False,
                "current_sha256": cur.sha256 or "",
                "historical_sha256": old.sha256 or "",
                "current_size_bytes": cur.size_bytes or "",
                "historical_size_bytes": old.size_bytes or "",
                "current_nodes": cur.node_count if cur.node_count is not None else "",
                "historical_nodes": old.node_count if old.node_count is not None else "",
                "node_delta_current_minus_historical": (
                    cur.node_count - old.node_count
                    if cur.node_count is not None and old.node_count is not None
                    else ""
                ),
                "current_edges": cur.edge_count if cur.edge_count is not None else "",
                "historical_edges": old.edge_count if old.edge_count is not None else "",
                "edge_delta_current_minus_historical": (
                    cur.edge_count - old.edge_count
                    if cur.edge_count is not None and old.edge_count is not None
                    else ""
                ),
                "same_label": cur.label == old.label if cur.label and old.label else "",
                "current_label": cur.label or "",
                "historical_label": old.label or "",
                "current_node_data_keys": ";".join(cur.node_data_keys or []),
                "historical_node_data_keys": ";".join(old.node_data_keys or []),
                "current_error": cur.error or "",
                "historical_error": old.error or "",
            }
        )
    return rows, current, historical


def summarize_numbers(values: list[int]) -> str:
    if not values:
        return "n/a"
    return f"min={min(values)}, mean={mean(values):.2f}, max={max(values)}, total={sum(values)}"


def write_report(
    *,
    path: Path,
    generated_at: str,
    repo_root: Path,
    reference_repo: Path,
    historical_graph_dir: Path,
    current_graph_dir: Path,
    raw_dir: Path,
    processed_dir: Path,
    out_dir: Path,
    graph_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
) -> None:
    current_node_counts = [int(r["current_nodes"]) for r in graph_rows if r["current_nodes"] != ""]
    historical_node_counts = [int(r["historical_nodes"]) for r in graph_rows if r["historical_nodes"] != ""]
    node_deltas = [int(r["node_delta_current_minus_historical"]) for r in graph_rows if r["node_delta_current_minus_historical"] != ""]
    edge_deltas = [int(r["edge_delta_current_minus_historical"]) for r in graph_rows if r["edge_delta_current_minus_historical"] != ""]
    same_sha = sum(1 for r in graph_rows if r["same_sha256"] is True)
    same_nodes = sum(1 for r in graph_rows if r["current_nodes"] == r["historical_nodes"] and r["current_nodes"] != "")
    current_key_sets = sorted({r["current_node_data_keys"] for r in graph_rows if r["current_node_data_keys"]})
    historical_key_sets = sorted({r["historical_node_data_keys"] for r in graph_rows if r["historical_node_data_keys"]})
    current_equals_raw_intersection = sum(1 for r in cell_rows if r["raw_intersection_minus_current_nodes"] == 0)
    historical_equals_processed_intersection = sum(1 for r in cell_rows if r["processed_intersection_minus_historical_nodes"] == 0)

    lines = [
        "# CosMx Graph Generation Pipeline Audit",
        "",
        f"Generated: {generated_at}",
        "",
        "## Short Answer",
        "",
        f"The current submission graphs in `{current_graph_dir}` are generated by the current repo pipeline from raw CosMx expression plus processed spatial metadata/edges. They are not the older historical graph files in `{historical_graph_dir}`.",
        "",
        f"- Current repo: `{repo_root}` at commit `{git_head(repo_root)}`",
        f"- Older reference repo: `{reference_repo}` at commit `{git_head(reference_repo)}`",
        f"- Raw expression input directory: `{raw_dir}`",
        f"- Processed spatial input directory: `{processed_dir}`",
        f"- Current graph root: `{current_graph_dir}`",
        f"- Historical comparison graph root: `{historical_graph_dir}`",
        "",
        "## Current Graph-Creation Pipeline",
        "",
        "1. `scripts/run_full_pipeline_from_raw.sh` sets `GRAPHS_DIR=\"$(pwd)/data/CosMx/graphs\"`.",
        "2. It calls `scripts/0_preprocess_cosmx_raw_to_graphs.py` with raw expression matrices from shared raw storage and writes `.h5py` graphs to the repo-local graph root.",
        "3. `0_preprocess_cosmx_raw_to_graphs.py` reads `Run5612_TMA1_exprMat_file.csv` and `Run5619_TMA2_exprMat_file.csv`, uses processed metadata and `dist_3xradius` edge CSVs for spatial structure, excludes FOV 10/18/23, maps labels from clinical response, and keeps the raw-expression/metadata cell intersection.",
        "4. `SORBET.data_handling.OmicsGraph` currently preserves singleton vertices at graph construction. This is a substantive difference from the older reference `OmicsGraph`, which removed isolated nodes inside `__init__`.",
        "5. The raw preprocessing script writes baseline node-data keys: `non_normalized`, `log_normalize`, `total_count`, `z-normalize`, `to-range`, and `mnn` when MNN succeeds.",
        "6. Later preprocessing/experiment scripts add the keys used by the top model packet, especially `spanorm_to_range`; the current graph files also contain additional embedding keys such as `novae` and `latent_inhouse`.",
        "",
        "## Older Reference Pipeline",
        "",
        f"The older reference code path inspected here is `{reference_repo}/0_preprocess_cosmx_melanoma.py`. It uses processed marker tables (`tma_1_run_5612_processed.csv`, `tma_2_run_5619_processed.csv`) rather than the raw expression matrices used by the current raw-to-graph script. Its `OmicsGraph` implementation removes singleton graph nodes during construction.",
        "",
        "## Quantitative Graph Comparison",
        "",
        f"- Graph IDs compared: `{len(graph_rows)}`",
        f"- Same SHA256: `{same_sha}/{len(graph_rows)}`",
        f"- Same node count: `{same_nodes}/{len(graph_rows)}`",
        f"- Current node counts: `{summarize_numbers(current_node_counts)}`",
        f"- Historical node counts: `{summarize_numbers(historical_node_counts)}`",
        f"- Node deltas, current minus historical: `{summarize_numbers(node_deltas)}`",
        f"- Edge deltas, current minus historical: `{summarize_numbers(edge_deltas)}`",
        f"- Current graph nodes equal raw-expression/metadata intersections for `{current_equals_raw_intersection}/{len(cell_rows)}` FOVs.",
        f"- Historical graph nodes equal processed-marker/metadata intersections for `{historical_equals_processed_intersection}/{len(cell_rows)}` FOVs. The mismatch is expected because the old graph model removed singleton nodes after loading processed marker cells.",
        "",
        "Current node-data key sets:",
        "",
    ]
    for key_set in current_key_sets:
        lines.append(f"- `{key_set}`")
    lines.extend(["", "Historical node-data key sets:", ""])
    for key_set in historical_key_sets:
        lines.append(f"- `{key_set}`")

    lines.extend(
        [
            "",
            "## Main Code Changes That Affect Graph Contents",
            "",
            "| Area | Current behavior | Older reference behavior | Impact |",
            "| --- | --- | --- | --- |",
            "| Expression source | Reads raw `Run*_exprMat_file.csv` matrices in `0_preprocess_cosmx_raw_to_graphs.py`. | Reads processed marker tables in `0_preprocess_cosmx_melanoma.py`. | Values and included cells are controlled by raw expression plus metadata intersection, not only processed marker tables. |",
            "| Singleton cells | Current `OmicsGraph` preserves all passed vertices. | Older `OmicsGraph` removed isolated nodes in `__init__`. | Current graphs have more nodes for every compared FOV; masks generated on current graphs align to current node counts. |",
            "| SpaNorm placement | `0_preprocess_cosmx_raw_to_graphs.py` writes base normalizations; SpaNorm variants are added in later scripts such as `add_spanorm_to_graphs.py` or preprocessing experiment helpers. | Older CosMx melanoma script directly called `normalize_graph_spatial_neighbor_median(graph)` before dumping graphs. | Current graph files can carry several SpaNorm variants; the top model uses `spanorm_to_range`. |",
            "| Feature payload | Current graph files contain `spanorm_to_range`, `spanorm_k2`, `novae`, and `latent_inhouse` in addition to base keys. | Historical graphs contain base keys plus `spanorm`. | Current source-of-truth files are larger and have extra node-data keys. |",
            "| Subgraph extraction CLI | Current `0_1_preprocess_subgraph_extraction.py` accepts explicit graph/mask roots and adds weighted S100B extraction. | Older script used hardcoded dataset graph/mask roots. | Current masks can be regenerated against the exact graph root being audited. |",
            "| Mask safety | Current `make_subgraph` validates boolean mask length. | Older implementation did not perform this length check. | Misaligned masks fail earlier instead of silently indexing the wrong graph representation. |",
            "",
            "## Generated Audit Artifacts",
            "",
            f"- Graph comparison CSV: `{out_dir / 'current_vs_historical_graphs.csv'}`",
            f"- Raw/processed cell count CSV: `{out_dir / 'raw_processed_cell_counts.csv'}`",
            f"- Code comparison CSV: `{out_dir / 'code_comparison.csv'}`",
            f"- Diffs directory: `{out_dir / 'diffs'}`",
            "",
            "## Interpretation",
            "",
            "The biggest graph-content change is the combination of raw-expression graph construction and singleton preservation. The current files are therefore not byte-compatible with the historical Joe graph files, and they should not be mixed with masks generated on the historical graph root. For the submission packet, use the current repo-local graph files and regenerate masks from that same graph root.",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--reference-repo", type=Path, default=DEFAULT_REFERENCE_REPO)
    parser.add_argument("--historical-graphs", type=Path, default=DEFAULT_HISTORICAL_GRAPHS)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve(strict=False)
    reference_repo = args.reference_repo.resolve(strict=False)
    current_graph_dir = repo_root / "data/CosMx/graphs"
    generated_at = datetime.now(timezone.utc).isoformat()

    graph_rows, current_graphs, historical_graphs = graph_comparison_rows(current_graph_dir, args.historical_graphs)
    write_csv(
        args.out_dir / "current_vs_historical_graphs.csv",
        graph_rows,
        [
            "graph_id",
            "current_path",
            "historical_path",
            "current_exists",
            "historical_exists",
            "same_sha256",
            "current_sha256",
            "historical_sha256",
            "current_size_bytes",
            "historical_size_bytes",
            "current_nodes",
            "historical_nodes",
            "node_delta_current_minus_historical",
            "current_edges",
            "historical_edges",
            "edge_delta_current_minus_historical",
            "same_label",
            "current_label",
            "historical_label",
            "current_node_data_keys",
            "historical_node_data_keys",
            "current_error",
            "historical_error",
        ],
    )

    cell_rows = build_raw_processed_count_rows(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        current_graphs=current_graphs,
        historical_graphs=historical_graphs,
    )
    write_csv(
        args.out_dir / "raw_processed_cell_counts.csv",
        cell_rows,
        [
            "graph_id",
            "run",
            "fov",
            "raw_expr_cells",
            "processed_marker_cells",
            "metadata_cells",
            "raw_metadata_intersection_cells",
            "processed_metadata_intersection_cells",
            "current_graph_nodes",
            "historical_graph_nodes",
            "current_minus_historical_nodes",
            "raw_intersection_minus_current_nodes",
            "processed_intersection_minus_historical_nodes",
        ],
    )

    comparisons = [
        (
            "cosmx_raw_to_graphs",
            repo_root / "scripts/0_preprocess_cosmx_raw_to_graphs.py",
            reference_repo / "0_preprocess_cosmx_raw_to_graphs.py",
        ),
        (
            "cosmx_melanoma_processed_pipeline",
            repo_root / "scripts/0_preprocess_cosmx_melanoma.py",
            reference_repo / "0_preprocess_cosmx_melanoma.py",
        ),
        (
            "subgraph_extraction",
            repo_root / "scripts/0_1_preprocess_subgraph_extraction.py",
            reference_repo / "0_1_preprocess_subgraph_extraction.py",
        ),
        (
            "graph_model",
            repo_root / "SORBET/data_handling/graph_model.py",
            reference_repo / "SORBET/data_handling/graph_model.py",
        ),
        (
            "normalize",
            repo_root / "SORBET/data_handling/normalize.py",
            reference_repo / "SORBET/data_handling/normalize.py",
        ),
        (
            "data_handling_init",
            repo_root / "SORBET/data_handling/__init__.py",
            reference_repo / "SORBET/data_handling/__init__.py",
        ),
    ]
    diff_rows: list[dict[str, Any]] = []
    for name, current, reference in comparisons:
        diff_path = args.out_dir / "diffs" / f"{name}.diff"
        same, detail = diff_files(current, reference, diff_path)
        diff_rows.append(
            {
                "component": name,
                "current_path": str(current),
                "reference_path": str(reference),
                "current_exists": current.exists(),
                "reference_exists": reference.exists(),
                "same_file_sha256": sha256_text(current) == sha256_text(reference) if current.exists() and reference.exists() else False,
                "current_sha256": sha256_text(current),
                "reference_sha256": sha256_text(reference),
                "diff_path": str(diff_path),
                "diff_status": "same" if same else detail,
            }
        )
    write_csv(
        args.out_dir / "code_comparison.csv",
        diff_rows,
        [
            "component",
            "current_path",
            "reference_path",
            "current_exists",
            "reference_exists",
            "same_file_sha256",
            "current_sha256",
            "reference_sha256",
            "diff_path",
            "diff_status",
        ],
    )

    write_report(
        path=args.report,
        generated_at=generated_at,
        repo_root=repo_root,
        reference_repo=reference_repo,
        historical_graph_dir=args.historical_graphs,
        current_graph_dir=current_graph_dir,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        out_dir=args.out_dir,
        graph_rows=graph_rows,
        cell_rows=cell_rows,
    )
    print(f"CosMx graph-generation pipeline audit written to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
