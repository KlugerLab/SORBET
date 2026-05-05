#!/usr/bin/env python3
"""Audit fixed-mask alignment between the successful CosMx run and reference graphs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import h5py
import numpy as np


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
MASK_NAME = "microenvironment_Mean.S100B_10_50_0.p"


@dataclass
class GraphInfo:
    path: Path
    exists: bool
    size_bytes: int | None = None
    mtime_utc: str | None = None
    sha256: str | None = None
    node_count: int | None = None
    edge_shape: str | None = None
    graph_label: str | None = None
    feature_shapes: str | None = None
    error: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mtime_utc(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def graph_info(path: Path) -> GraphInfo:
    if not path.exists():
        return GraphInfo(path=path, exists=False)

    info = GraphInfo(
        path=path,
        exists=True,
        size_bytes=path.stat().st_size,
        mtime_utc=mtime_utc(path),
        sha256=sha256_file(path),
    )
    try:
        with h5py.File(path, "r") as h5:
            info.node_count = int(h5["vertices"].shape[0])
            info.edge_shape = json.dumps(list(h5["edges"].shape))
            if "graph_label" in h5:
                info.graph_label = json.dumps(np.asarray(h5["graph_label"]).reshape(-1).tolist())
            shapes: dict[str, list[int]] = {}
            if "node_data" in h5:
                for key in sorted(h5["node_data"].keys()):
                    data_path = f"node_data/{key}/data"
                    if data_path in h5:
                        shapes[key] = list(h5[data_path].shape)
            info.feature_shapes = json.dumps(shapes, sort_keys=True)
    except Exception as exc:  # noqa: BLE001 - audit should keep going.
        info.error = repr(exc)
    return info


def read_inventory(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def inventory_by_graph_id(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("kind") != "graph_h5py":
            continue
        graph_id = Path(row["path"]).stem
        out[graph_id] = row
    return out


def load_mask(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as fh:
        return pickle.load(fh)


def mask_indices(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype.kind == "b":
        return np.flatnonzero(arr)
    return arr.astype(np.int64, copy=False).reshape(-1)


def mask_stats(mask_record: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    graphs = mask_record["graphs"]
    subgraph_mapping = mask_record["subgraph_mapping"]
    masks = mask_record["masks"]

    for graph_id in sorted(subgraph_mapping):
        subgraph_ids = list(subgraph_mapping.get(graph_id, []))
        sizes: list[int] = []
        max_indices: list[int] = []
        min_indices: list[int] = []
        all_indices: list[int] = []
        mask_lengths: set[int] = set()
        for subgraph_id in subgraph_ids:
            raw_mask = np.asarray(masks[subgraph_id])
            mask_lengths.add(int(raw_mask.shape[0]) if raw_mask.ndim > 0 else int(raw_mask.size))
            idx = mask_indices(raw_mask)
            all_indices.extend(int(v) for v in idx.tolist())
            sizes.append(int(idx.size))
            if idx.size:
                min_indices.append(int(idx.min()))
                max_indices.append(int(idx.max()))
        rows.append(
            {
                "graph_id": graph_id,
                "graph_filename": graphs.get(graph_id, ""),
                "n_subgraphs": len(subgraph_ids),
                "mask_lengths_unique": ";".join(str(v) for v in sorted(mask_lengths)),
                "max_mask_index": max(max_indices) if max_indices else "",
                "min_mask_index": min(min_indices) if min_indices else "",
                "min_subgraph_size": min(sizes) if sizes else "",
                "mean_subgraph_size": f"{mean(sizes):.6f}" if sizes else "",
                "max_subgraph_size": max(sizes) if sizes else "",
                "_all_indices": sorted(set(all_indices)),
            }
        )
    return rows


def find_related_logs(root: Path, run_id: str) -> list[Path]:
    if not root.exists():
        return []
    matches: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name_hit = run_id in path.name
        text_hit = False
        if path.suffix.lower() in {".log", ".txt", ".json", ".csv", ".md"} or name_hit:
            try:
                text_hit = run_id in path.read_text(errors="ignore")
            except Exception:
                text_hit = False
        if name_hit or text_hit:
            matches.append(path)
    return sorted(matches)


def extract_command_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(errors="ignore")
    except Exception:
        return []
    lines: list[str] = []
    for line in text.splitlines():
        if "Command:" in line and "run_baseline_export_perf.py" in line:
            lines.append(line.split("Command:", 1)[1].strip())
        elif "run_baseline_export_perf.py" in line and "--graphs_dir" in line:
            lines.append(line.strip())
    return lines


def arg_value(command: str, arg: str) -> str:
    parts = command.split()
    for i, part in enumerate(parts):
        if part == arg and i + 1 < len(parts):
            return parts[i + 1]
    return ""


def resolve_workspace_path(path: str, repo_root: Path) -> str:
    if path.startswith("/workspace/"):
        return str(repo_root / path.removeprefix("/workspace/"))
    if path == "/workspace":
        return str(repo_root)
    return path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--successful-graphs", type=Path, default=DEFAULT_REPO_ROOT / "data/CosMx/graphs")
    parser.add_argument("--banach-graphs", type=Path, default=Path("/banach1/joe/projects/SORBET/data/CosMx/graphs"))
    parser.add_argument("--successful-mask", type=Path, default=DEFAULT_REPO_ROOT / f"data/CosMx/subgraph_masks/{MASK_NAME}")
    parser.add_argument(
        "--bundle-mask",
        type=Path,
        default=DEFAULT_REPO_ROOT / f"outputs/model_search_10x5_docker/reproduction_bundle/data/CosMx/subgraph_masks/{MASK_NAME}",
    )
    parser.add_argument("--banach-mask", type=Path, default=Path(f"/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/{MASK_NAME}"))
    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_REPO_ROOT / "outputs/model_search_10x5_docker/reproduction_bundle/provenance/input_file_inventory.csv",
    )
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_REPO_ROOT / "outputs/model_search_10x5_docker")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPO_ROOT / "docs/fixed_mask_graph_alignment")
    parser.add_argument("--run-id", default="uncertainty_heuristic_final")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    inventory_rows = read_inventory(args.inventory)
    inv_by_graph = inventory_by_graph_id(inventory_rows)

    successful_files = {p.stem: p for p in sorted(args.successful_graphs.glob("*.h5py"))}
    banach_files = {p.stem: p for p in sorted(args.banach_graphs.glob("*.h5py"))}
    graph_ids = sorted(set(successful_files) | set(banach_files) | set(inv_by_graph))

    graph_rows: list[dict[str, Any]] = []
    successful_info: dict[str, GraphInfo] = {}
    banach_info: dict[str, GraphInfo] = {}
    for graph_id in graph_ids:
        s_info = graph_info(successful_files.get(graph_id, args.successful_graphs / f"{graph_id}.h5py"))
        b_info = graph_info(banach_files.get(graph_id, args.banach_graphs / f"{graph_id}.h5py"))
        successful_info[graph_id] = s_info
        banach_info[graph_id] = b_info
        inv = inv_by_graph.get(graph_id, {})
        graph_rows.append(
            {
                "graph_id": graph_id,
                "successful_path": str(s_info.path),
                "banach1_path": str(b_info.path),
                "inventory_path": inv.get("path", ""),
                "successful_size_bytes": s_info.size_bytes or "",
                "banach1_size_bytes": b_info.size_bytes or "",
                "inventory_size_bytes": inv.get("size_bytes", ""),
                "successful_mtime_utc": s_info.mtime_utc or "",
                "banach1_mtime_utc": b_info.mtime_utc or "",
                "inventory_mtime_utc": inv.get("mtime_utc", ""),
                "successful_sha256": s_info.sha256 or "",
                "banach1_sha256": b_info.sha256 or "",
                "inventory_sha256": inv.get("sha256", ""),
                "successful_nodes": s_info.node_count if s_info.node_count is not None else "",
                "banach1_nodes": b_info.node_count if b_info.node_count is not None else "",
                "same_sha256": bool(s_info.sha256 and b_info.sha256 and s_info.sha256 == b_info.sha256),
                "same_nodes": bool(s_info.node_count is not None and s_info.node_count == b_info.node_count),
                "successful_feature_shapes": s_info.feature_shapes or "",
                "banach1_feature_shapes": b_info.feature_shapes or "",
                "successful_error": s_info.error or "",
                "banach1_error": b_info.error or "",
            }
        )

    write_csv(
        out_dir / "graph_checksum_comparison.csv",
        graph_rows,
        [
            "graph_id",
            "successful_path",
            "banach1_path",
            "inventory_path",
            "successful_size_bytes",
            "banach1_size_bytes",
            "inventory_size_bytes",
            "successful_mtime_utc",
            "banach1_mtime_utc",
            "inventory_mtime_utc",
            "successful_sha256",
            "banach1_sha256",
            "inventory_sha256",
            "successful_nodes",
            "banach1_nodes",
            "same_sha256",
            "same_nodes",
            "successful_feature_shapes",
            "banach1_feature_shapes",
            "successful_error",
            "banach1_error",
        ],
    )

    mask_record = load_mask(args.bundle_mask) or load_mask(args.successful_mask) or load_mask(args.banach_mask)
    mask_rows: list[dict[str, Any]] = []
    if mask_record is not None:
        for row in mask_stats(mask_record):
            graph_id = row["graph_id"]
            s_nodes = successful_info.get(graph_id, GraphInfo(Path(""), False)).node_count
            b_nodes = banach_info.get(graph_id, GraphInfo(Path(""), False)).node_count
            max_idx = row["max_mask_index"]
            max_idx_int = int(max_idx) if max_idx != "" else None
            all_indices = row.pop("_all_indices", [])
            successful_oob = [idx for idx in all_indices if s_nodes is not None and idx >= s_nodes]
            banach_oob = [idx for idx in all_indices if b_nodes is not None and idx >= b_nodes]
            row.update(
                {
                    "successful_nodes": s_nodes if s_nodes is not None else "",
                    "banach1_nodes": b_nodes if b_nodes is not None else "",
                    "aligns_successful": bool(max_idx_int is not None and s_nodes is not None and max_idx_int < s_nodes),
                    "aligns_banach1": bool(max_idx_int is not None and b_nodes is not None and max_idx_int < b_nodes),
                    "successful_margin_nodes": (s_nodes - 1 - max_idx_int) if max_idx_int is not None and s_nodes is not None else "",
                    "banach1_margin_nodes": (b_nodes - 1 - max_idx_int) if max_idx_int is not None and b_nodes is not None else "",
                    "first_successful_oob_index": successful_oob[0] if successful_oob else "",
                    "first_banach1_oob_index": banach_oob[0] if banach_oob else "",
                    "successful_oob_index_count": len(successful_oob),
                    "banach1_oob_index_count": len(banach_oob),
                    "suspect_1945_vs_1943": bool(max_idx_int == 1945 or b_nodes == 1943),
                }
            )
            mask_rows.append(row)

    write_csv(
        out_dir / "mask_index_vs_node_count.csv",
        mask_rows,
        [
            "graph_id",
            "graph_filename",
            "n_subgraphs",
            "mask_lengths_unique",
            "min_mask_index",
            "max_mask_index",
            "min_subgraph_size",
            "mean_subgraph_size",
            "max_subgraph_size",
            "successful_nodes",
            "banach1_nodes",
            "aligns_successful",
            "aligns_banach1",
            "successful_margin_nodes",
            "banach1_margin_nodes",
            "first_successful_oob_index",
            "first_banach1_oob_index",
            "successful_oob_index_count",
            "banach1_oob_index_count",
            "suspect_1945_vs_1943",
        ],
    )

    related_logs = find_related_logs(args.outputs_root, args.run_id)
    command_rows: list[dict[str, str]] = []
    for path in related_logs:
        for command in extract_command_lines(path):
            graphs_dir = arg_value(command, "--graphs_dir")
            data_dir = arg_value(command, "--data_dir")
            command_rows.append(
                {
                    "log_path": str(path.relative_to(repo_root) if path.is_relative_to(repo_root) else path),
                    "command": command,
                    "graphs_dir": graphs_dir,
                    "data_dir": data_dir,
                    "resolved_graphs_dir": resolve_workspace_path(graphs_dir, repo_root) if graphs_dir else "",
                    "resolved_data_dir": resolve_workspace_path(data_dir, repo_root) if data_dir else "",
                    "subgraph_masks": arg_value(command, "--subgraph_masks"),
                    "resolved_subgraph_masks": resolve_workspace_path(arg_value(command, "--subgraph_masks"), repo_root)
                    if arg_value(command, "--subgraph_masks")
                    else "",
                    "no_validation": str("--no_validation" in command.split()),
                    "stochastic_anchors": str("--stochastic_anchors" in command.split()),
                }
            )

    docker_mounts = [
        "-v /home/shay/SORBET:/workspace",
    ]
    command_md = out_dir / "command_path_resolution.md"
    with command_md.open("w") as fh:
        fh.write("# Command Path Resolution\n\n")
        fh.write(f"Generated UTC: `{datetime.now(timezone.utc).isoformat()}`\n\n")
        fh.write("## Docker Mount Evidence\n\n")
        fh.write("The successful model-search audit documents the launch mount:\n\n")
        for mount in docker_mounts:
            fh.write(f"- `{mount}`\n")
        fh.write("\nTherefore `/workspace/data/CosMx/graphs` resolves to ")
        fh.write(f"`{repo_root / 'data/CosMx/graphs'}` for that run, not to `/banach1/joe/projects/SORBET/data/CosMx/graphs`.\n\n")
        fh.write("## Related Log Files\n\n")
        for path in related_logs:
            rel = path.relative_to(repo_root) if path.is_relative_to(repo_root) else path
            fh.write(f"- `{rel}`\n")
        fh.write("\n## Parsed Commands\n\n")
        if not command_rows:
            fh.write("No command lines were parsed.\n")
        else:
            for row in command_rows:
                fh.write(f"### `{row['log_path']}`\n\n")
                fh.write(f"- command: `{row['command']}`\n")
                fh.write(f"- `--graphs_dir`: `{row['graphs_dir']}`\n")
                fh.write(f"- resolved graphs dir: `{row['resolved_graphs_dir']}`\n")
                fh.write(f"- `--data_dir`: `{row['data_dir'] or 'not present'}`\n")
                fh.write(f"- `--subgraph_masks`: `{row['subgraph_masks']}`\n")
                fh.write(f"- resolved mask path: `{row['resolved_subgraph_masks']}`\n")
                fh.write(f"- `--no_validation`: `{row['no_validation']}`\n")
                fh.write(f"- `--stochastic_anchors`: `{row['stochastic_anchors']}`\n\n")

    mask_paths = [
        ("successful_run_mask", args.successful_mask),
        ("copied_bundle_mask", args.bundle_mask),
        ("banach1_mask", args.banach_mask),
    ]
    mask_path_rows = []
    for label, path in mask_paths:
        mask_path_rows.append(
            {
                "label": label,
                "path": str(path),
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else "",
                "mtime_utc": mtime_utc(path) if path.exists() else "",
                "sha256": sha256_file(path) if path.exists() else "",
            }
        )
    write_csv(
        out_dir / "mask_file_checksums.csv",
        mask_path_rows,
        ["label", "path", "exists", "size_bytes", "mtime_utc", "sha256"],
    )

    summary = {
        "repo_root": str(repo_root),
        "successful_graph_dir": str(args.successful_graphs),
        "banach_graph_dir": str(args.banach_graphs),
        "graph_rows": len(graph_rows),
        "same_sha256_count": sum(1 for row in graph_rows if row["same_sha256"]),
        "same_nodes_count": sum(1 for row in graph_rows if row["same_nodes"]),
        "mask_rows": len(mask_rows),
        "mask_aligns_successful_count": sum(1 for row in mask_rows if row["aligns_successful"]),
        "mask_aligns_banach1_count": sum(1 for row in mask_rows if row["aligns_banach1"]),
        "banach_misaligned_graphs": [row["graph_id"] for row in mask_rows if not row["aligns_banach1"]],
        "suspect_1945_vs_1943_rows": [row for row in mask_rows if row["suspect_1945_vs_1943"]],
        "command_count": len(command_rows),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
