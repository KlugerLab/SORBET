#!/usr/bin/env python3
"""Prepare IMC/CODEX graph artifacts for the regression ablation.

This creates a current-code, historical-semantics graph root by taking the
regenerated IMC/CODEX graphs, removing isolated vertices from every node-data
matrix, and adding an old-style `spanorm` key from `non_normalized`.

The output is diagnostic. It is not a replacement for the source-of-truth
CosMx benchmark or the regenerated IMC/CODEX artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

import SORBET.data_handling as data_handling


DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_REGENERATED_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "regression_audit/artifacts"

DATASETS = {
    "imc": {
        "display": "IMC",
        "graphs_rel": "IMC/graphs",
        "masks_rel": "IMC/subgraph_masks",
        "marker": "Cell_148Nd_PANCK",
        "mask_name": "microenvironment_Cell_148Nd_PANCK_10_50_0.p",
    },
    "codex": {
        "display": "CODEX",
        "graphs_rel": "CODEX/graphs",
        "masks_rel": "CODEX/subgraph_masks",
        "marker": "Cytokeratin",
        "mask_name": "microenvironment_Cytokeratin_10_50_0.p",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_singletons(graph: data_handling.OmicsGraph) -> int:
    singleton_nodes = set(nx.isolates(graph.graph))
    if not singleton_nodes:
        return 0
    singleton_indexes = {graph._vertex_indexing[node] for node in singleton_nodes}
    keep_mask = np.array(
        [idx not in singleton_indexes for idx in sorted(graph._vertex_indexing.values())],
        dtype=bool,
    )

    for key, payload in list(graph.node_attributes.items()):
        if payload is None:
            continue
        markers, node_data = payload
        graph.node_attributes[key] = [markers, node_data[keep_mask]]

    graph.graph.remove_nodes_from(singleton_nodes)
    graph.vertices = [vertex for vertex, keep in zip(graph.vertices, keep_mask) if keep]
    graph._vertex_indexing = {vertex: idx for idx, vertex in enumerate(graph.vertices)}
    assert len(graph.vertices) == nx.number_of_nodes(graph.graph)
    for payload in graph.node_attributes.values():
        if payload is None:
            continue
        assert payload[1].shape[0] == len(graph.vertices)
    return len(singleton_nodes)


def add_old_style_spanorm(graph: data_handling.OmicsGraph) -> None:
    if "spanorm" not in graph.get_node_data_types():
        data_handling.normalize_graph_spatial_neighbor_median(
            graph,
            input_data_key="non_normalized",
            output_data_key="spanorm",
            k_hop=1,
        )


def regenerate_mask(graphs_dir: Path, output_dir: Path, marker: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    extraction_args = {
        "marker": marker,
        "k": 10,
        "minimum_size": 50,
        "overlap": 0,
    }
    extraction_fn = lambda graph: data_handling.subgraph_extraction(
        graph,
        extraction_method="microenvironment",
        extraction_args=extraction_args,
    )
    masking = data_handling.get_subgraphs_from_dataset(str(graphs_dir), extraction_fn)
    mask_path = output_dir / f"microenvironment_{marker}_10_50_0.p"
    data_handling.dump_subgraph_masking_record(masking, str(mask_path))
    return mask_path


def prepare_dataset(dataset: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    cfg = DATASETS[dataset]
    source_graphs = Path(args.regenerated_root) / cfg["graphs_rel"]
    output_graphs = Path(args.output_root) / cfg["graphs_rel"]
    output_masks = Path(args.output_root) / cfg["masks_rel"]
    if not source_graphs.is_dir():
        raise FileNotFoundError(f"Missing regenerated graph root: {source_graphs}")
    if output_graphs.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing graph root: {output_graphs}")
    output_graphs.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for source_path in sorted(source_graphs.glob("*.h5py")):
        output_path = output_graphs / source_path.name
        graph = data_handling.load_omicsgraph(str(source_path))
        # Current regenerated graphs may carry nested label arrays. Historical
        # torch conversion expects graph_label to dump as shape (1, 1), which
        # means the in-memory value must be a one-element array before
        # dump_omicsgraph wraps it once.
        graph.graph_label = np.array([int(np.asarray(graph.graph_label).flat[0])])
        before_nodes = len(graph.vertices)
        before_edges = graph.graph.number_of_edges()
        removed = remove_singletons(graph)
        add_old_style_spanorm(graph)
        data_handling.dump_omicsgraph(graph, str(output_path))
        after_nodes = len(graph.vertices)
        after_edges = graph.graph.number_of_edges()
        rows.append(
            {
                "dataset": dataset,
                "graph_id": source_path.stem,
                "source_path": str(source_path),
                "output_path": str(output_path),
                "source_sha256": sha256_file(source_path),
                "output_sha256": sha256_file(output_path),
                "before_nodes": before_nodes,
                "after_nodes": after_nodes,
                "removed_singletons": removed,
                "before_edges": before_edges,
                "after_edges": after_edges,
                "node_data_keys": ",".join(sorted(graph.get_node_data_types())),
            }
        )

    mask_path = regenerate_mask(output_graphs, output_masks, cfg["marker"])
    rows.append(
        {
            "dataset": dataset,
            "graph_id": "__mask__",
            "source_path": "",
            "output_path": str(mask_path),
            "source_sha256": "",
            "output_sha256": sha256_file(mask_path),
            "before_nodes": "",
            "after_nodes": "",
            "removed_singletons": "",
            "before_edges": "",
            "after_edges": "",
            "node_data_keys": "",
        }
    )
    return rows


def copy_historical_splits(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root) / "historical_splits"
    reference_root = Path(args.reference_outputs_root)
    for dataset, cfg in DATASETS.items():
        display = cfg["display"]
        dataset_out = output_root / dataset
        dataset_out.mkdir(parents=True, exist_ok=True)
        for repeat in range(10):
            src = reference_root / display / "learning" / f"repeat_{repeat}" / "data_split.json"
            dst_dir = dataset_out / f"repeat_{repeat}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / "data_split.json"
            if dst.exists() and not args.allow_existing:
                raise FileExistsError(f"Refusing to overwrite existing split file: {dst}")
            shutil.copy2(src, dst)
            split = json.loads(dst.read_text())
            no_val = [[list(train) + list(val), list(test)] for train, val, test in split]
            no_val_path = dst_dir / "data_split_no_val.json"
            no_val_path.write_text(json.dumps(no_val), encoding="utf-8")


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "graph_id",
        "source_path",
        "output_path",
        "source_sha256",
        "output_sha256",
        "before_nodes",
        "after_nodes",
        "removed_singletons",
        "before_edges",
        "after_edges",
        "node_data_keys",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerated-root", type=Path, default=DEFAULT_REGENERATED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--reference-outputs-root", type=Path, default=Path("/banach1/joe/projects/SORBET/outputs"))
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/external_top_models_repro/manifests/imc_codex_regression_artifacts.csv"),
    )
    parser.add_argument("--allow-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        all_rows.extend(prepare_dataset(dataset, args))
    copy_historical_splits(args)
    write_manifest(all_rows, args.manifest)
    print(f"Wrote regression artifacts to {args.output_root}")
    print(f"Wrote manifest to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
