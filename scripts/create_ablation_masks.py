#!/usr/bin/env python3
"""Create small, explicit subgraph-mask variants for reviewer ablations.

The script avoids importing the torch-dependent SORBET package so it can run in
the lightweight local environment. It writes the same pickle payload shape used
by `load_subgraph_masking_record`: `graphs`, `subgraph_mapping`, and `masks`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


def decode_marker(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def graph_files(graphs_dir: Path) -> list[Path]:
    paths = sorted(graphs_dir.glob("*.h5py"))
    if not paths:
        raise FileNotFoundError(f"No .h5py graphs found in {graphs_dir}")
    return paths


def load_graph_arrays(path: Path, marker: str | None, node_data_key: str) -> dict[str, object]:
    with h5py.File(path, "r") as handle:
        vertices = np.asarray(handle["vertices"][:])
        edges = np.asarray(handle["edges"][:])
        result: dict[str, object] = {"vertices": vertices, "edges": edges}
        if marker is not None:
            markers = [decode_marker(x) for x in handle[f"node_data/{node_data_key}/markers"][:]]
            if marker not in markers:
                raise KeyError(f"Marker {marker!r} not found in {path} node_data/{node_data_key}; examples={markers[:8]}")
            marker_idx = markers.index(marker)
            result["marker_values"] = np.asarray(handle[f"node_data/{node_data_key}/data"][:, marker_idx], dtype=float)
        return result


def adjacency_from_edges(edges: np.ndarray) -> dict[object, set[object]]:
    adjacency: dict[object, set[object]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    return adjacency


def khop_neighbors(adjacency: dict[object, set[object]], vertex: object, hops: int) -> list[object]:
    # Mirrors OmicsGraph.get_khop_neighborhood: the seed itself is not returned.
    neighbors = set(adjacency.get(vertex, set()))
    frontier = set(neighbors)
    for _ in range(max(0, hops - 1)):
        if not frontier:
            break
        next_frontier = set()
        for item in frontier:
            next_frontier.update(adjacency.get(item, set()))
        next_frontier.difference_update(neighbors)
        neighbors.update(next_frontier)
        frontier = next_frontier
    neighbors.discard(vertex)
    return list(neighbors)


def masks_from_vertex_sets(vertices: np.ndarray, graph_id: str, vertex_sets: Iterable[Iterable[object]], prefix: str) -> tuple[list[str], dict[str, np.ndarray]]:
    vertex_to_idx = {vertex: idx for idx, vertex in enumerate(vertices)}
    subgraph_ids: list[str] = []
    masks: dict[str, np.ndarray] = {}
    for idx, vertex_set in enumerate(vertex_sets):
        subgraph_id = f"{graph_id}_{prefix}_{idx}"
        mask = np.zeros(len(vertices), dtype=bool)
        for vertex in vertex_set:
            pos = vertex_to_idx.get(vertex)
            if pos is not None:
                mask[pos] = True
        if not mask.any():
            mask[:] = True
        subgraph_ids.append(subgraph_id)
        masks[subgraph_id] = mask
    return subgraph_ids, masks


def whole_graph_vertex_sets(vertices: np.ndarray) -> list[np.ndarray]:
    return [vertices]


def microenvironment_vertex_sets(
    vertices: np.ndarray,
    edges: np.ndarray,
    marker_values: np.ndarray,
    k: int,
    minimum_size: int,
    overlap: int,
) -> list[list[object]]:
    adjacency = adjacency_from_edges(edges)
    value_by_vertex = {vertex: float(value) for vertex, value in zip(vertices, marker_values)}
    threshold = float(np.median(marker_values))
    queue = [vertices[idx] for idx in np.argsort(marker_values)]
    subgraphs: list[list[object]] = []

    while queue:
        seed = queue.pop()
        if value_by_vertex[seed] < threshold:
            break
        neighborhood_1 = khop_neighbors(adjacency, seed, 1)
        if neighborhood_1:
            n1_values = [value_by_vertex[node] for node in neighborhood_1 if node in value_by_vertex]
            if n1_values and float(np.median(n1_values)) >= threshold:
                neighborhood_k = khop_neighbors(adjacency, seed, k)
                neighborhood_exclude = set(khop_neighbors(adjacency, seed, k + overlap))
                if len(neighborhood_k) > minimum_size:
                    selected = list(neighborhood_k) + [seed]
                    subgraphs.append(selected)
                    neighborhood_exclude.add(seed)
                    queue = [node for node in queue if node not in neighborhood_exclude]
    if not subgraphs:
        subgraphs.append(list(vertices))
    return subgraphs


def write_manifest(rows: list[dict[str, object]], output: Path) -> None:
    if not rows:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kind", choices=("whole_graph", "microenvironment"), default="whole_graph")
    parser.add_argument("--marker", default=None, help="Marker for microenvironment masks.")
    parser.add_argument("--node-data-key", default="non_normalized")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--minimum-size", type=int, default=50)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--allow-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing mask: {args.output}")
    if args.kind == "microenvironment" and not args.marker:
        raise SystemExit("--marker is required for --kind microenvironment")

    graphs: dict[str, str] = {}
    subgraph_mapping: dict[str, list[str]] = {}
    masks: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for graph_path in graph_files(args.graphs_dir):
        graph_id = graph_path.stem
        arrays = load_graph_arrays(
            graph_path,
            marker=args.marker if args.kind == "microenvironment" else None,
            node_data_key=args.node_data_key,
        )
        vertices = arrays["vertices"]
        if args.kind == "whole_graph":
            vertex_sets = whole_graph_vertex_sets(vertices)
            prefix = "whole_graph"
        else:
            vertex_sets = microenvironment_vertex_sets(
                vertices=vertices,
                edges=arrays["edges"],
                marker_values=arrays["marker_values"],
                k=args.k,
                minimum_size=args.minimum_size,
                overlap=args.overlap,
            )
            prefix = f"microenvironment_k{args.k}_ms{args.minimum_size}_o{args.overlap}"
        subgraph_ids, graph_masks = masks_from_vertex_sets(vertices, graph_id, vertex_sets, prefix)
        graphs[graph_id] = graph_path.name
        subgraph_mapping[graph_id] = subgraph_ids
        masks.update(graph_masks)
        sizes = [int(np.asarray(graph_masks[subgraph_id]).sum()) for subgraph_id in subgraph_ids]
        rows.append(
            {
                "graph_id": graph_id,
                "graph_path": str(graph_path),
                "kind": args.kind,
                "marker": args.marker or "",
                "k": args.k,
                "minimum_size": args.minimum_size,
                "overlap": args.overlap,
                "n_vertices": int(len(vertices)),
                "n_subgraphs": len(subgraph_ids),
                "min_subgraph_size": min(sizes),
                "mean_subgraph_size": float(np.mean(sizes)),
                "max_subgraph_size": max(sizes),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump({"graphs": graphs, "subgraph_mapping": subgraph_mapping, "masks": masks}, handle)
    for row in rows:
        row["mask_path"] = str(args.output)
        row["mask_sha256"] = sha256_file(args.output)
    if args.manifest:
        write_manifest(rows, args.manifest)
    print(f"Wrote {args.output} ({len(graphs)} graphs, {sum(len(v) for v in subgraph_mapping.values())} subgraphs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
