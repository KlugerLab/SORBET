#!/usr/bin/env python3
"""Validate cell-typing inputs used by downstream submission analyses.

The large cell-typing matrices stay outside git.  This script records their
checksums and verifies that their cell IDs align with the graph/embedding
artifacts used by downstream analyses such as TCN.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import h5py
import numpy as np


RunFov = Tuple[int, int]


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_values(values: Iterable[object]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def read_h5ad_obs_index(path: Path) -> list[str]:
    with h5py.File(path, "r") as h5:
        if "obs/_index" not in h5:
            raise ValueError(f"{path} is missing obs/_index")
        return decode_values(h5["obs/_index"][:])


def read_h5ad_categorical(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as h5:
        obs_path = f"obs/{key}"
        if obs_path not in h5:
            raise ValueError(f"{path} is missing {obs_path}")
        obj = h5[obs_path]
        if isinstance(obj, h5py.Group):
            categories = decode_values(obj["categories"][:])
            codes = obj["codes"][:]
            return [categories[int(code)] if int(code) >= 0 else "" for code in codes]
        return decode_values(obj[:])


def parse_cosmx_obs_name(obs_name: str) -> Tuple[int, int, int]:
    """Parse '{cell_id}_{fov_id}-{run_id}' into (run_id, fov_id, cell_id)."""
    match = re.fullmatch(r"(?P<cell>\d+)_(?P<fov>\d+)-(?P<run>\d+)", str(obs_name))
    if not match:
        raise ValueError(f"Cannot parse CosMx obs name: {obs_name!r}")
    return int(match.group("run")), int(match.group("fov")), int(match.group("cell"))


def parse_h5ad_arg(raw: str) -> Tuple[str, Optional[int], Path]:
    """
    Parse either PATH or RUN_ID=PATH.

    CosMx h5ad obs names use local run ids (`...-1`) inside each TMA file, while
    graph ids use external run ids (`5612`, `5619`).  RUN_ID=PATH makes that
    mapping explicit in manifests and validators.
    """
    if "=" in raw:
        label, path = raw.split("=", 1)
        return label, int(label), Path(path).resolve()
    path = Path(raw).resolve()
    return path.stem, None, path


def load_cosmx_cell_type_map(h5ads: list[Tuple[str, Optional[int], Path]], cell_type_key: str) -> Dict[RunFov, Dict[int, str]]:
    mapping: Dict[RunFov, Dict[int, str]] = defaultdict(dict)
    for _label, run_override, path in h5ads:
        obs_names = read_h5ad_obs_index(path)
        cell_types = read_h5ad_categorical(path, cell_type_key)
        if len(obs_names) != len(cell_types):
            raise ValueError(f"{path} obs index and {cell_type_key} lengths differ")
        for obs_name, cell_type in zip(obs_names, cell_types):
            run_id, fov_id, cell_id = parse_cosmx_obs_name(obs_name)
            if run_override is not None:
                run_id = int(run_override)
            if cell_type == "?":
                continue
            mapping[(run_id, fov_id)][cell_id] = cell_type
    return dict(mapping)


def graph_ids_from_dir(graphs_dir: Path) -> set[RunFov]:
    out: set[RunFov] = set()
    for path in graphs_dir.glob("run_*_fov_*.h5py"):
        match = re.fullmatch(r"run_(\d+)_fov_(\d+)", path.stem)
        if match:
            out.add((int(match.group(1)), int(match.group(2))))
    return out


def embedding_cells(npz_path: Path) -> set[Tuple[int, int, int]]:
    data = np.load(npz_path, allow_pickle=True)
    required = {"subgraphs", "vertices"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{npz_path} is missing keys: {sorted(missing)}")
    out: set[Tuple[int, int, int]] = set()
    pattern = re.compile(r"run_(\d+)_fov_(\d+)_sg_\d+")
    for subgraph, vertex in zip(data["subgraphs"], data["vertices"]):
        match = pattern.fullmatch(str(subgraph))
        if not match:
            continue
        out.add((int(match.group(1)), int(match.group(2)), int(vertex)))
    return out


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "input_label",
        "path",
        "sha256",
        "size_bytes",
        "n_obs",
        "n_cell_types",
        "cell_types",
        "n_unknown",
        "n_run_fov",
        "missing_graphs",
        "embedding_cells",
        "missing_embedding_cell_types",
        "status",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cosmx", choices=["cosmx"])
    parser.add_argument(
        "--h5ad",
        action="append",
        required=True,
        help="Cell typing .h5ad path. May be repeated. Use RUN_ID=PATH when h5ad obs uses local run ids.",
    )
    parser.add_argument("--cell-type-key", default="predicted_cell_type")
    parser.add_argument("--graphs-dir", required=True)
    parser.add_argument("--cell-embedding-npz", default="")
    parser.add_argument("--write-manifest", default="")
    parser.add_argument("--allow-extra-h5ad-fovs", action="store_true", help="Allow typed FOVs that are absent from graph dir.")
    parser.add_argument(
        "--allow-missing-embedding-cell-types",
        action="store_true",
        help="Record, but do not fail on, promoted embedding cells without non-unknown cell types.",
    )
    args = parser.parse_args()

    h5ads = [parse_h5ad_arg(p) for p in args.h5ad]
    h5ad_paths = [p for _label, _run, p in h5ads]
    graphs_dir = Path(args.graphs_dir).resolve()
    for path in h5ad_paths:
        if not path.is_file():
            raise SystemExit(f"Missing h5ad: {path}")
    if not graphs_dir.is_dir():
        raise SystemExit(f"Missing graphs dir: {graphs_dir}")

    graph_run_fovs = graph_ids_from_dir(graphs_dir)
    cell_type_map = load_cosmx_cell_type_map(h5ads, args.cell_type_key)
    typed_run_fovs = set(cell_type_map)
    extra_typed_fovs = sorted(typed_run_fovs.difference(graph_run_fovs))

    missing_embedding_cells = 0
    n_embedding_cells = 0
    if args.cell_embedding_npz:
        cells = embedding_cells(Path(args.cell_embedding_npz).resolve())
        n_embedding_cells = len(cells)
        missing_embedding_cells = sum(
            1 for run_id, fov_id, cell_id in cells if cell_id not in cell_type_map.get((run_id, fov_id), {})
        )

    rows: list[dict[str, object]] = []
    for ordinal, (input_label, run_override, path) in enumerate(h5ads, start=1):
        obs_names = read_h5ad_obs_index(path)
        cell_types = read_h5ad_categorical(path, args.cell_type_key)
        parsed = []
        for obs in obs_names:
            run_id, fov_id, cell_id = parse_cosmx_obs_name(obs)
            if run_override is not None:
                run_id = int(run_override)
            parsed.append((run_id, fov_id, cell_id))
        counts = Counter(ct for ct in cell_types if ct != "?")
        run_fovs = sorted({(run, fov) for run, fov, _cell in parsed})
        missing_graphs = sorted(set(run_fovs).difference(graph_run_fovs))
        status = "ok"
        if missing_graphs and not args.allow_extra_h5ad_fovs:
            status = "missing_graphs"
        if missing_embedding_cells:
            status = "missing_embedding_cell_types"
        rows.append(
            {
                "dataset": args.dataset,
                "input_label": input_label or f"h5ad_{ordinal}",
                "path": str(path),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
                "n_obs": len(obs_names),
                "n_cell_types": len(counts),
                "cell_types": "|".join(sorted(counts)),
                "n_unknown": sum(1 for ct in cell_types if ct == "?"),
                "n_run_fov": len(run_fovs),
                "missing_graphs": "|".join(f"run_{r}_fov_{f}" for r, f in missing_graphs),
                "embedding_cells": n_embedding_cells,
                "missing_embedding_cell_types": missing_embedding_cells,
                "status": status,
            }
        )

    if args.write_manifest:
        write_manifest(Path(args.write_manifest), rows)

    for row in rows:
        print(
            f"{row['input_label']}: n_obs={row['n_obs']} n_cell_types={row['n_cell_types']} "
            f"n_run_fov={row['n_run_fov']} status={row['status']}"
        )
    if extra_typed_fovs:
        print(f"typed FOVs not present in graph dir: {len(extra_typed_fovs)}")
    if missing_embedding_cells and not args.allow_missing_embedding_cell_types:
        raise SystemExit(f"Missing cell-type labels for {missing_embedding_cells}/{n_embedding_cells} embedding cells")
    if any(row["status"] == "missing_graphs" for row in rows) and not args.allow_extra_h5ad_fovs:
        raise SystemExit("Some typed FOVs are absent from graph dir; rerun with --allow-extra-h5ad-fovs if intentional")


if __name__ == "__main__":
    main()
