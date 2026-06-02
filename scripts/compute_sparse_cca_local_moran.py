#!/usr/bin/env python3
"""Compute sparse Local Moran's I summaries for sparse CCA marker programs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import SORBET.data_handling as data_handling


DATASET_GRAPHS = {
    "cosmx": Path("/home/shay/SORBET/data/CosMx/graphs"),
    "imc": Path("/banach1/shay/submission_ready_20260428/regenerated/IMC/graphs"),
    "codex": Path("/banach1/shay/submission_ready_20260428/regenerated/CODEX/graphs"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def by_adjust(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)
    if m == 0:
        return pvalues
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * m * harmonic / np.arange(1, m + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def neighbor_index_lists(graph, shell_size: int) -> list[list[int]]:
    vertex_to_idx = {vertex: idx for idx, vertex in enumerate(graph.vertices)}
    neighborhoods: list[list[int]] = []
    for vertex in graph.vertices:
        neighbors = graph.get_khop_neighborhood(vertex, shell_size)
        neighborhoods.append([vertex_to_idx[nbr] for nbr in neighbors if nbr in vertex_to_idx and nbr != vertex])
    return neighborhoods


def neighbor_csr_matrix(graph, shell_size: int) -> sparse.csr_matrix:
    neighborhoods = neighbor_index_lists(graph, shell_size)
    row_idx: list[int] = []
    col_idx: list[int] = []
    for row, cols in enumerate(neighborhoods):
        row_idx.extend([row] * len(cols))
        col_idx.extend(cols)
    data = np.ones(len(row_idx), dtype=float)
    return sparse.csr_matrix((data, (row_idx, col_idx)), shape=(len(neighborhoods), len(neighborhoods)))


def local_i_for_graph(values: np.ndarray, adjacency: sparse.csr_matrix, rng: np.random.Generator, nperms: int) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.log10(np.asarray(values, dtype=float) + 1.0)
    x = x - np.nanmean(x)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    m2 = float(np.sum(x ** 2) / max(len(x), 1))
    if m2 <= 0:
        return np.zeros_like(x), np.ones_like(x), 0
    neighbor_sum = np.asarray(adjacency @ x).reshape(-1)
    observed = x * neighbor_sum / m2

    if nperms <= 0:
        return observed, np.ones_like(observed), 0

    # Match the original SORBET Local Moran implementation: each observed cell
    # is compared with a pooled null distribution containing all cells over all
    # permutations for the same graph and marker. Comparing each cell only with
    # its own B permuted values makes the empirical p-value resolution too
    # coarse for BY correction across thousands of cells.
    baseline = np.empty((nperms, len(x)), dtype=float)
    for perm_idx in range(nperms):
        perm = rng.permutation(x)
        perm_sum = np.asarray(adjacency @ perm).reshape(-1)
        baseline[perm_idx] = perm * perm_sum / m2
    pooled = np.sort(baseline.reshape(-1))
    null_size = len(pooled)
    # Vectorized empirical tails against the pooled null distribution.
    lesser = np.searchsorted(pooled, observed, side="right") / null_size
    greater = (null_size - np.searchsorted(pooled, observed, side="left")) / null_size
    pvals = np.minimum(greater, lesser)
    return observed, pvals, null_size


def selected_markers(marker_weights: Path, dataset: str, *, top_unselected: int) -> tuple[list[str], list[str], dict[str, dict[str, str]]]:
    rows = [row for row in read_csv(marker_weights) if row["dataset"] == dataset]
    if not rows:
        raise ValueError(f"No marker weights for dataset {dataset} in {marker_weights}")
    rows.sort(key=lambda row: int(row["rank"]))
    selected = [row["marker"] for row in rows if int(float(row["selected"]))]
    unselected = [row["marker"] for row in rows if not int(float(row["selected"]))]
    if top_unselected and len(unselected) > top_unselected:
        unselected = unselected[:top_unselected]
    return selected, unselected, {row["marker"]: row for row in rows}


def graph_detail_rows(task: tuple[str, str, list[str], int, int, int, float]) -> list[dict[str, Any]]:
    dataset, graph_path_str, markers, shell_size, nperms, seed, alpha = task
    graph_path = Path(graph_path_str)
    graph = data_handling.load_omicsgraph(str(graph_path))
    marker_names, marker_data = graph.get_node_data("non_normalized")
    marker_to_idx = {marker: idx for idx, marker in enumerate(marker_names)}
    adjacency = neighbor_csr_matrix(graph, shell_size)
    label = int(np.asarray(graph.graph_label).reshape(-1)[0])

    rows: list[dict[str, Any]] = []
    for marker in markers:
        if marker not in marker_to_idx:
            continue
        values = marker_data[:, marker_to_idx[marker]]
        seed_digest = hashlib.sha1(f"{dataset}|{graph_path.name}|{marker}".encode("utf-8")).hexdigest()[:8]
        rng = np.random.default_rng(seed + int(seed_digest, 16))
        local_i, pvals, null_size = local_i_for_graph(values, adjacency, rng, nperms)
        qvals = by_adjust(pvals)
        sig = qvals <= alpha
        rows.append(
            {
                "dataset": dataset,
                "graph_id": graph_path.stem,
                "marker": marker,
                "graph_label": label,
                "n_cells": len(local_i),
                "mean_local_i": float(np.mean(local_i)),
                "median_local_i": float(np.median(local_i)),
                "min_p": float(np.min(pvals)) if len(pvals) else 1.0,
                "min_q": float(np.min(qvals)) if len(qvals) else 1.0,
                "null_size": int(null_size),
                "significant_count": int(np.count_nonzero(sig)),
                "cluster_count": int(np.count_nonzero(sig & (local_i > 0))),
                "dispersive_count": int(np.count_nonzero(sig & (local_i < 0))),
            }
        )
    return rows


def summarize_dataset(args: argparse.Namespace, dataset: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    graphs_dir = Path(args.graphs_dir.get(dataset, DATASET_GRAPHS[dataset])) if isinstance(args.graphs_dir, dict) else DATASET_GRAPHS[dataset]
    selected, unselected, weight_rows = selected_markers(args.marker_weights, dataset, top_unselected=args.top_unselected)
    markers = selected + unselected
    if args.max_markers:
        markers = markers[: args.max_markers]
    graph_paths = sorted(graphs_dir.glob("*.h5py"))
    if args.max_graphs:
        graph_paths = graph_paths[: args.max_graphs]
    if not graph_paths:
        raise FileNotFoundError(f"No .h5py graphs under {graphs_dir}")

    tasks = [
        (dataset, str(graph_path), markers, args.shell_size, args.nperms, args.seed, args.alpha)
        for graph_path in graph_paths
    ]
    detail_rows: list[dict[str, Any]] = []
    if args.workers > 1 and len(tasks) > 1:
        workers = min(args.workers, len(tasks))
        with mp.get_context("spawn").Pool(processes=workers) as pool:
            for rows in pool.map(graph_detail_rows, tasks):
                detail_rows.extend(rows)
    else:
        for task in tasks:
            detail_rows.extend(graph_detail_rows(task))

    summary_rows: list[dict[str, Any]] = []
    for marker in markers:
        rows = [row for row in detail_rows if row["marker"] == marker]
        if not rows:
            continue
        responder = [row for row in rows if int(row["graph_label"]) == 1]
        nonresponder = [row for row in rows if int(row["graph_label"]) == 0]
        weight_row = weight_rows.get(marker, {})
        summary_rows.append(
            {
                "dataset": dataset,
                "marker": marker,
                "selected": int(marker in selected),
                "rank": weight_row.get("rank", ""),
                "weight_norm": weight_row.get("weight_norm", ""),
                "responder_cluster_count": int(sum(int(row["cluster_count"]) for row in responder)),
                "nonresponder_cluster_count": int(sum(int(row["cluster_count"]) for row in nonresponder)),
                "responder_dispersive_count": int(sum(int(row["dispersive_count"]) for row in responder)),
                "nonresponder_dispersive_count": int(sum(int(row["dispersive_count"]) for row in nonresponder)),
                "significant_count": int(sum(int(row["significant_count"]) for row in rows)),
                "mean_local_i": float(np.mean([float(row["mean_local_i"]) for row in rows])),
                "min_p": float(np.min([float(row["min_p"]) for row in rows])),
                "min_q": float(np.min([float(row["min_q"]) for row in rows])),
                "n_graphs": len(rows),
            }
        )

    nonselected_rows = [row for row in summary_rows if not int(row["selected"])]
    if nonselected_rows:
        numeric_fields = [
            "responder_cluster_count",
            "nonresponder_cluster_count",
            "responder_dispersive_count",
            "nonresponder_dispersive_count",
            "significant_count",
            "mean_local_i",
            "min_p",
            "min_q",
        ]
        avg = {
            "dataset": dataset,
            "marker": "non_selected_average",
            "selected": 0,
            "rank": "",
            "weight_norm": "",
            "n_graphs": len(nonselected_rows),
        }
        for field in numeric_fields:
            avg[field] = float(np.mean([float(row[field]) for row in nonselected_rows]))
        summary_rows.append(avg)

    summary_rows.sort(key=lambda row: (row["dataset"] != "cosmx", not int(float(row["selected"])), int(row["rank"] or 10**9), row["marker"]))
    return summary_rows, detail_rows


def parse_graph_overrides(values: list[str]) -> dict[str, Path]:
    overrides = {}
    for value in values:
        dataset, path = value.split("=", 1)
        overrides[dataset] = Path(path)
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail-output", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["cosmx"], choices=sorted(DATASET_GRAPHS))
    parser.add_argument("--graphs-dir", action="append", default=[], help="Override as dataset=/path/to/graphs")
    parser.add_argument("--shell-size", type=int, default=3)
    parser.add_argument("--nperms", type=int, default=99)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-unselected", type=int, default=50)
    parser.add_argument("--max-markers", type=int, default=0)
    parser.add_argument("--max-graphs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260524)
    args = parser.parse_args()
    args.graphs_dir = parse_graph_overrides(args.graphs_dir)

    all_summary: list[dict[str, Any]] = []
    all_detail: list[dict[str, Any]] = []
    for dataset in args.datasets:
        summary, detail = summarize_dataset(args, dataset)
        all_summary.extend(summary)
        all_detail.extend(detail)

    summary_fields = [
        "dataset",
        "marker",
        "selected",
        "rank",
        "weight_norm",
        "responder_cluster_count",
        "nonresponder_cluster_count",
        "responder_dispersive_count",
        "nonresponder_dispersive_count",
        "significant_count",
        "mean_local_i",
        "min_p",
        "min_q",
        "n_graphs",
    ]
    detail_fields = [
        "dataset",
        "graph_id",
        "marker",
        "graph_label",
        "n_cells",
        "mean_local_i",
        "median_local_i",
        "min_p",
        "min_q",
        "null_size",
        "significant_count",
        "cluster_count",
        "dispersive_count",
    ]
    write_csv(args.output, all_summary, summary_fields)
    if args.detail_output:
        write_csv(args.detail_output, all_detail, detail_fields)
    if args.manifest_output:
        rows = []
        for path in [args.output, args.detail_output]:
            if path and path.is_file():
                rows.append({"artifact": path.name, "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
        write_csv(args.manifest_output, rows, ["artifact", "path", "size_bytes", "sha256"])
    print(f"Wrote Local Moran summary: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
