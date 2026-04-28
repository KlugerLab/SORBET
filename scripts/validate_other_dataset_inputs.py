#!/usr/bin/env python3
"""Validate raw/reference/regenerated IMC and CODEX submission inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import h5py


DEFAULT_ARTIFACT_ROOT = Path("/banach1/shay/submission_ready_20260428/regenerated")
DEFAULT_REFERENCE_DATA_ROOT = Path("/banach1/joe/projects/SORBET/data")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    raw_required: Sequence[Path]
    expected_graphs: int
    expected_positive: int
    normalization_key: str
    reference_normalization_key: str
    marker: str
    mask_name: str


DATASETS: Mapping[str, DatasetSpec] = {
    "imc": DatasetSpec(
        name="IMC",
        raw_required=(Path("IMC/raw_data/DCB"), Path("IMC/raw_data/NDB")),
        expected_graphs=29,
        expected_positive=11,
        normalization_key="z-normalize",
        reference_normalization_key="z-normalize",
        marker="Cell_148Nd_PANCK",
        mask_name="microenvironment_Cell_148Nd_PANCK_10_50_0.p",
    ),
    "codex": DatasetSpec(
        name="CODEX",
        raw_required=(Path("CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv"),),
        expected_graphs=35,
        expected_positive=17,
        normalization_key="to-range",
        reference_normalization_key="to-range",
        marker="Cytokeratin",
        mask_name="microenvironment_Cytokeratin_10_50_0.p",
    ),
}


class ValidationError(RuntimeError):
    """Raised when one or more checks fail."""


class Reporter:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.rows: list[dict[str, object]] = []

    def ok(self, message: str) -> None:
        print(f"[OK] {message}")

    def fail(self, message: str) -> None:
        print(f"[FAIL] {message}")
        self.failures.append(message)

    def require(self, condition: bool, ok_message: str, fail_message: str) -> None:
        if condition:
            self.ok(ok_message)
        else:
            self.fail(fail_message)

    def add_row(self, **row: object) -> None:
        self.rows.append(row)

    def finish(self) -> None:
        if self.failures:
            detail = "\n".join(f"- {failure}" for failure in self.failures)
            raise ValidationError(f"{len(self.failures)} dataset input checks failed:\n{detail}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def graph_paths(graphs_dir: Path) -> list[Path]:
    return sorted(graphs_dir.glob("*.h5py"))


def read_graph_summary(path: Path, normalization_key: str) -> dict[str, object]:
    with h5py.File(path, "r") as handle:
        label = int(handle["graph_label"][:].flat[0])
        vertices = int(handle["vertices"].shape[0])
        edges = int(handle["edges"].shape[0])
        keys = sorted(handle["node_data"].keys())
        if normalization_key not in keys:
            raise KeyError(f"{normalization_key} not present; available keys: {keys}")
        data = handle[f"node_data/{normalization_key}/data"]
        markers = handle[f"node_data/{normalization_key}/markers"]
        return {
            "graph_id": path.stem,
            "label": label,
            "vertices": vertices,
            "edges": edges,
            "feature_dim": int(data.shape[1]),
            "marker_count": int(markers.shape[0]),
            "node_data_keys": ",".join(keys),
        }


def validate_raw_inputs(reporter: Reporter, dataset: str, spec: DatasetSpec, data_root: Path) -> None:
    for required in spec.raw_required:
        path = data_root / required
        reporter.require(path.exists(), f"{spec.name} raw input exists: {path}", f"missing {spec.name} raw input: {path}")
        if path.is_dir():
            csv_count = len(list(path.glob("*.csv")))
            reporter.require(csv_count > 0, f"{spec.name} raw directory has {csv_count} CSV files: {path}", f"{spec.name} raw directory has no CSV files: {path}")
            reporter.add_row(dataset=dataset, scope="raw", path=str(path), kind="raw_dir", count=csv_count, sha256="")
        elif path.is_file():
            reporter.add_row(dataset=dataset, scope="raw", path=str(path), kind="raw_file", count=1, sha256=sha256_file(path))


def validate_graphs(reporter: Reporter, dataset: str, spec: DatasetSpec, graphs_dir: Path, scope: str) -> Dict[str, dict[str, object]]:
    reporter.require(graphs_dir.is_dir(), f"{spec.name} {scope} graph directory exists: {graphs_dir}", f"missing {spec.name} {scope} graph directory: {graphs_dir}")
    paths = graph_paths(graphs_dir) if graphs_dir.is_dir() else []
    reporter.require(
        len(paths) == spec.expected_graphs,
        f"{spec.name} {scope} graph count is {spec.expected_graphs}",
        f"{spec.name} {scope} graph count is {len(paths)}, expected {spec.expected_graphs}",
    )
    summaries: Dict[str, dict[str, object]] = {}
    labels: list[int] = []
    feature_dims: set[int] = set()
    normalization_key = spec.reference_normalization_key if scope == "reference" else spec.normalization_key
    for path in paths:
        try:
            summary = read_graph_summary(path, normalization_key)
        except (OSError, KeyError, IndexError, ValueError) as exc:
            reporter.fail(f"cannot read {spec.name} {scope} graph {path}: {exc}")
            continue
        summaries[path.stem] = summary
        labels.append(int(summary["label"]))
        feature_dims.add(int(summary["feature_dim"]))
        reporter.add_row(
            dataset=dataset,
            scope=scope,
            path=str(path),
            kind="graph_h5py",
            count=int(summary["vertices"]),
            sha256=sha256_file(path),
            label=int(summary["label"]),
            feature_dim=int(summary["feature_dim"]),
            node_data_keys=summary["node_data_keys"],
        )
    reporter.require(
        sum(labels) == spec.expected_positive,
        f"{spec.name} {scope} positive graph count is {spec.expected_positive}",
        f"{spec.name} {scope} positive graph count is {sum(labels)}, expected {spec.expected_positive}",
    )
    reporter.require(
        len(feature_dims) == 1,
        f"{spec.name} {scope} graphs have one feature dimension: {sorted(feature_dims)}",
        f"{spec.name} {scope} graphs have inconsistent feature dimensions: {sorted(feature_dims)}",
    )
    return summaries


def validate_mask(
    reporter: Reporter,
    dataset: str,
    spec: DatasetSpec,
    mask_path: Path,
    graph_summaries: Mapping[str, dict[str, object]],
    scope: str,
) -> None:
    reporter.require(mask_path.is_file(), f"{spec.name} {scope} mask exists: {mask_path}", f"missing {spec.name} {scope} mask: {mask_path}")
    if not mask_path.is_file():
        return
    try:
        with mask_path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.PickleError, EOFError) as exc:
        reporter.fail(f"cannot load {spec.name} {scope} mask {mask_path}: {exc}")
        return
    graphs = payload.get("graphs", {})
    mapping = payload.get("subgraph_mapping", {})
    masks = payload.get("masks", {})
    graph_ids = set(graph_summaries)
    reporter.require(
        set(mapping) == graph_ids,
        f"{spec.name} {scope} mask graph set matches graph directory",
        f"{spec.name} {scope} mask graph set differs from graph directory",
    )
    subgraph_counts = [len(mapping.get(graph_id, [])) for graph_id in graph_ids]
    reporter.require(
        subgraph_counts and min(subgraph_counts) > 0,
        f"{spec.name} {scope} mask has at least one subgraph per graph",
        f"{spec.name} {scope} mask has empty graph mappings",
    )
    bad_lengths: list[str] = []
    for graph_id, subgraph_ids in mapping.items():
        expected_vertices = int(graph_summaries.get(graph_id, {}).get("vertices", -1))
        for subgraph_id in subgraph_ids:
            mask = masks.get(subgraph_id)
            if mask is None or len(mask) != expected_vertices:
                bad_lengths.append(subgraph_id)
                if len(bad_lengths) >= 5:
                    break
        if len(bad_lengths) >= 5:
            break
    reporter.require(
        not bad_lengths,
        f"{spec.name} {scope} mask lengths match graph vertex counts",
        f"{spec.name} {scope} mask has invalid lengths for examples: {bad_lengths}",
    )
    reporter.add_row(
        dataset=dataset,
        scope=scope,
        path=str(mask_path),
        kind="subgraph_mask",
        count=sum(subgraph_counts),
        sha256=sha256_file(mask_path),
        graph_count=len(graphs),
        min_subgraphs=min(subgraph_counts) if subgraph_counts else math.nan,
        max_subgraphs=max(subgraph_counts) if subgraph_counts else math.nan,
    )


def artifact_paths_for_scope(dataset: str, spec: DatasetSpec, scope: str, reference_root: Path, artifact_root: Path) -> tuple[Path, Path]:
    if scope == "reference":
        base = reference_root / spec.name
    elif scope == "regenerated":
        base = artifact_root / spec.name
    else:
        raise ValueError(f"Unsupported artifact scope: {scope}")
    return base / "graphs", base / "subgraph_masks" / spec.mask_name


def validate_scope(args: argparse.Namespace, reporter: Reporter, scope: str) -> None:
    reference_root = Path(args.reference_data_root)
    artifact_root = Path(args.artifact_root)
    for dataset in args.datasets:
        spec = DATASETS[dataset]
        if scope == "raw":
            validate_raw_inputs(reporter, dataset, spec, reference_root)
            continue
        graphs_dir, mask_path = artifact_paths_for_scope(dataset, spec, scope, reference_root, artifact_root)
        graph_summaries = validate_graphs(reporter, dataset, spec, graphs_dir, scope)
        validate_mask(reporter, dataset, spec, mask_path, graph_summaries, scope)


def write_manifest(rows: Sequence[Mapping[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS))
    parser.add_argument("--scope", default="raw", choices=("raw", "reference", "regenerated", "all"))
    parser.add_argument("--artifact-root", default=DEFAULT_ARTIFACT_ROOT, type=Path)
    parser.add_argument("--reference-data-root", default=DEFAULT_REFERENCE_DATA_ROOT, type=Path)
    parser.add_argument("--write-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reporter = Reporter()
    scopes = ("raw", "reference", "regenerated") if args.scope == "all" else (args.scope,)
    try:
        for scope in scopes:
            validate_scope(args, reporter, scope)
        if args.write_manifest:
            write_manifest(reporter.rows, args.write_manifest)
            print(f"Wrote {args.write_manifest}")
        reporter.finish()
    except ValidationError as exc:
        if args.write_manifest and reporter.rows:
            write_manifest(reporter.rows, args.write_manifest)
            print(f"Wrote partial manifest {args.write_manifest}")
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
