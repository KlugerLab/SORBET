#!/usr/bin/env python3
"""Prepare IMC/CODEX normalization variants inspired by source-paper pipelines.

This is an exploratory rescue utility. It does not overwrite the regenerated
submission artifacts. IMC graphs are copied and augmented with an additional
node-data key; CODEX graphs are symlinked because the source-paper-aligned
variant uses the existing ``non_normalized`` key.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import SORBET.data_handling as data_handling


DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_SOURCE_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "regenerated_origin_paper_norm_20260510_001"

DATASETS = {
    "imc": {
        "graphs_rel": Path("IMC/graphs"),
        "masks_rel": Path("IMC/subgraph_masks"),
        "mask_name": "microenvironment_Cell_148Nd_PANCK_10_50_0.p",
    },
    "codex": {
        "graphs_rel": Path("CODEX/graphs"),
        "masks_rel": Path("CODEX/subgraph_masks"),
        "mask_name": "microenvironment_Cytokeratin_10_50_0.p",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel_symlink(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {target}")
    target.symlink_to(os.path.relpath(source.resolve(), target.parent.resolve()))


def nonzero_zscore(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Marker-wise z-score using nonzero entries to estimate mean/std."""
    data = np.asarray(data, dtype=np.float64)
    out = np.zeros_like(data, dtype=np.float64)
    for col in range(data.shape[1]):
        values = data[:, col]
        finite = np.isfinite(values)
        nz = finite & (values != 0)
        ref = values[nz] if np.any(nz) else values[finite]
        if ref.size == 0:
            continue
        mean = float(np.mean(ref))
        std = float(np.std(ref))
        if not np.isfinite(std) or std < eps:
            std = 1.0
        out[:, col] = (values - mean) / std
    return out


def raw_zscore(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Marker-wise z-score using all finite entries."""
    data = np.asarray(data, dtype=np.float64)
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    std[~np.isfinite(std) | (std < eps)] = 1.0
    return (data - mean) / std


def prepare_imc(source_root: Path, output_root: Path) -> list[dict[str, str]]:
    cfg = DATASETS["imc"]
    source_graphs = source_root / cfg["graphs_rel"]
    output_graphs = output_root / cfg["graphs_rel"]
    output_masks = output_root / cfg["masks_rel"]
    rows: list[dict[str, str]] = []
    output_graphs.mkdir(parents=True, exist_ok=True)
    output_masks.mkdir(parents=True, exist_ok=True)
    for source_path in sorted(source_graphs.glob("*.h5py")):
        target_path = output_graphs / source_path.name
        if target_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing graph: {target_path}")
        shutil.copy2(source_path, target_path)
        graph = data_handling.load_omicsgraph(str(target_path))
        markers, raw = graph.get_node_data("non_normalized")
        graph.set_node_data(nonzero_zscore(raw), "origin_nonzero_z", markers)
        graph.set_node_data(raw_zscore(raw), "origin_raw_z", markers)
        data_handling.dump_omicsgraph(graph, str(target_path))
        rows.append(
            {
                "dataset": "imc",
                "graph": source_path.name,
                "source": str(source_path),
                "target": str(target_path),
                "variant_keys": "origin_nonzero_z,origin_raw_z",
                "target_sha256": sha256_file(target_path),
            }
        )
    rel_symlink(source_root / cfg["masks_rel"] / cfg["mask_name"], output_masks / cfg["mask_name"])
    return rows


def prepare_codex(source_root: Path, output_root: Path) -> list[dict[str, str]]:
    cfg = DATASETS["codex"]
    source_graphs = source_root / cfg["graphs_rel"]
    output_graphs = output_root / cfg["graphs_rel"]
    output_masks = output_root / cfg["masks_rel"]
    rows: list[dict[str, str]] = []
    output_graphs.mkdir(parents=True, exist_ok=True)
    output_masks.mkdir(parents=True, exist_ok=True)
    for source_path in sorted(source_graphs.glob("*.h5py")):
        target_path = output_graphs / source_path.name
        rel_symlink(source_path, target_path)
        rows.append(
            {
                "dataset": "codex",
                "graph": source_path.name,
                "source": str(source_path),
                "target": str(target_path),
                "variant_keys": "non_normalized",
                "target_sha256": sha256_file(source_path),
            }
        )
    rel_symlink(source_root / cfg["masks_rel"] / cfg["mask_name"], output_masks / cfg["mask_name"])
    return rows


def write_manifest(rows: Iterable[dict[str, str]], output_root: Path) -> None:
    rows = list(rows)
    manifest = output_root / "origin_paper_norm_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "graph", "source", "target", "variant_keys", "target_sha256"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest: {manifest}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--datasets", nargs="+", default=["imc", "codex"], choices=sorted(DATASETS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output root: {args.output_root}")
    rows: list[dict[str, str]] = []
    if "imc" in args.datasets:
        rows.extend(prepare_imc(args.source_root, args.output_root))
    if "codex" in args.datasets:
        rows.extend(prepare_codex(args.source_root, args.output_root))
    write_manifest(rows, args.output_root)
    print(f"Prepared origin-paper normalization variants in {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
