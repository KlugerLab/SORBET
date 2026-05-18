#!/usr/bin/env python3
"""Summarize subgraph mask coverage and overlap for reviewer ablations."""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import sys
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_MASKS = {
    "cosmx": ROOT / "data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p",
    "imc": Path(
        "/banach1/shay/submission_ready_20260428/regenerated/IMC/subgraph_masks/"
        "microenvironment_Cell_148Nd_PANCK_10_50_0.p"
    ),
    "codex": Path(
        "/banach1/shay/submission_ready_20260428/regenerated/CODEX/subgraph_masks/"
        "microenvironment_Cytokeratin_10_50_0.p"
    ),
}
DEFAULT_PER_GRAPH_OUTPUT = (
    ROOT / "docs/external_top_models_repro/metrics/subgraph_mask_overlap_per_graph_20260518.csv"
)
DEFAULT_SUMMARY_OUTPUT = (
    ROOT / "docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv"
)


def load_mask_record(path: Path) -> dict[str, Any]:
    """Load SubgraphMasking pickle without importing the torch-dependent stack."""
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    required = {"graphs", "subgraph_mapping", "masks"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"{path} is missing mask record keys: {sorted(missing)}")
    return payload


def safe_mean(values: Sequence[float]) -> float:
    return mean(values) if values else float("nan")


def safe_median(values: Sequence[float]) -> float:
    return median(values) if values else float("nan")


def summarize_graph(dataset: str, graph_id: str, subgraph_ids: Sequence[str], masks: dict[str, Any]) -> dict[str, Any]:
    arrays = [np.asarray(masks[sg_id], dtype=bool) for sg_id in subgraph_ids if sg_id in masks]
    if not arrays:
        return {
            "dataset": dataset,
            "graph_id": graph_id,
            "n_subgraphs": 0,
            "n_cells": 0,
            "n_cells_covered": 0,
            "coverage_fraction": float("nan"),
            "mean_subgraph_size": float("nan"),
            "median_subgraph_size": float("nan"),
            "min_subgraph_size": float("nan"),
            "max_subgraph_size": float("nan"),
            "mean_membership_per_cell": float("nan"),
            "median_membership_per_cell": float("nan"),
            "max_membership_per_cell": float("nan"),
            "fraction_cells_in_multiple_subgraphs": float("nan"),
            "n_pairs": 0,
            "n_overlapping_pairs": 0,
            "fraction_overlapping_pairs": float("nan"),
            "mean_jaccard_all_pairs": float("nan"),
            "mean_jaccard_overlapping_pairs": float("nan"),
            "max_jaccard": float("nan"),
            "mean_intersection_overlapping_pairs": float("nan"),
            "max_intersection": float("nan"),
        }
    lengths = {len(mask) for mask in arrays}
    if len(lengths) != 1:
        raise ValueError(f"Mask length mismatch for {dataset}/{graph_id}: {sorted(lengths)}")
    matrix = np.vstack(arrays)
    membership = matrix.sum(axis=0)
    subgraph_sizes = matrix.sum(axis=1).astype(float)
    n_pairs = 0
    n_overlapping_pairs = 0
    jaccards_all: list[float] = []
    jaccards_overlap: list[float] = []
    intersections_overlap: list[float] = []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[0]):
            n_pairs += 1
            intersection = int(np.logical_and(matrix[i], matrix[j]).sum())
            union = int(np.logical_or(matrix[i], matrix[j]).sum())
            jaccard = intersection / union if union else 0.0
            jaccards_all.append(jaccard)
            if intersection > 0:
                n_overlapping_pairs += 1
                jaccards_overlap.append(jaccard)
                intersections_overlap.append(float(intersection))
    n_cells = int(matrix.shape[1])
    return {
        "dataset": dataset,
        "graph_id": graph_id,
        "n_subgraphs": int(matrix.shape[0]),
        "n_cells": n_cells,
        "n_cells_covered": int((membership > 0).sum()),
        "coverage_fraction": float((membership > 0).mean()) if n_cells else float("nan"),
        "mean_subgraph_size": float(subgraph_sizes.mean()),
        "median_subgraph_size": float(np.median(subgraph_sizes)),
        "min_subgraph_size": float(subgraph_sizes.min()),
        "max_subgraph_size": float(subgraph_sizes.max()),
        "mean_membership_per_cell": float(membership.mean()) if n_cells else float("nan"),
        "median_membership_per_cell": float(np.median(membership)) if n_cells else float("nan"),
        "max_membership_per_cell": int(membership.max()) if n_cells else 0,
        "fraction_cells_in_multiple_subgraphs": float((membership > 1).mean()) if n_cells else float("nan"),
        "n_pairs": n_pairs,
        "n_overlapping_pairs": n_overlapping_pairs,
        "fraction_overlapping_pairs": n_overlapping_pairs / n_pairs if n_pairs else float("nan"),
        "mean_jaccard_all_pairs": safe_mean(jaccards_all),
        "mean_jaccard_overlapping_pairs": safe_mean(jaccards_overlap),
        "max_jaccard": max(jaccards_all) if jaccards_all else float("nan"),
        "mean_intersection_overlapping_pairs": safe_mean(intersections_overlap),
        "max_intersection": max(intersections_overlap) if intersections_overlap else 0.0,
    }


def summarize_mask(dataset: str, path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return [
            {
                "dataset": dataset,
                "graph_id": "",
                "mask_path": str(path),
                "status": "missing_mask",
            }
        ]
    record = load_mask_record(path)
    rows = []
    for graph_id, subgraph_ids in sorted(record["subgraph_mapping"].items()):
        row = summarize_graph(dataset, graph_id, subgraph_ids, record["masks"])
        row["mask_path"] = str(path)
        row["status"] = "ok"
        rows.append(row)
    return rows


def summarize_datasets(per_graph_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in per_graph_rows:
        groups.setdefault(str(row["dataset"]), []).append(row)
    summary_rows: list[dict[str, Any]] = []
    metric_names = [
        "n_subgraphs",
        "n_cells",
        "coverage_fraction",
        "mean_subgraph_size",
        "median_subgraph_size",
        "mean_membership_per_cell",
        "fraction_cells_in_multiple_subgraphs",
        "fraction_overlapping_pairs",
        "mean_jaccard_all_pairs",
        "mean_jaccard_overlapping_pairs",
        "max_jaccard",
    ]
    for dataset, rows in sorted(groups.items()):
        ok_rows = [row for row in rows if row.get("status") == "ok"]
        out: dict[str, Any] = {
            "dataset": dataset,
            "status": "ok" if ok_rows else "missing",
            "n_graphs": len(ok_rows),
            "total_subgraphs": sum(int(row.get("n_subgraphs", 0)) for row in ok_rows),
            "total_cells": sum(int(row.get("n_cells", 0)) for row in ok_rows),
            "total_cells_covered": sum(int(row.get("n_cells_covered", 0)) for row in ok_rows),
            "total_pairs": sum(int(row.get("n_pairs", 0)) for row in ok_rows),
            "total_overlapping_pairs": sum(int(row.get("n_overlapping_pairs", 0)) for row in ok_rows),
        }
        out["pooled_coverage_fraction"] = (
            out["total_cells_covered"] / out["total_cells"] if out["total_cells"] else float("nan")
        )
        out["pooled_fraction_overlapping_pairs"] = (
            out["total_overlapping_pairs"] / out["total_pairs"] if out["total_pairs"] else float("nan")
        )
        for metric in metric_names:
            values = [
                float(row[metric])
                for row in ok_rows
                if metric in row and math.isfinite(float(row[metric]))
            ]
            out[f"mean_{metric}"] = safe_mean(values)
            out[f"median_{metric}"] = safe_median(values)
            out[f"std_{metric}"] = stdev(values) if len(values) > 1 else 0.0
        summary_rows.append(out)
    return summary_rows


def write_csv(rows: Sequence[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_masks(items: Sequence[str]) -> dict[str, Path]:
    masks = dict(DEFAULT_MASKS)
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--mask must be DATASET=PATH, got {item!r}")
        dataset, path = item.split("=", 1)
        masks[dataset] = Path(path)
    return masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--per-graph-output", default=str(DEFAULT_PER_GRAPH_OUTPUT))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT))
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    masks = parse_masks(args.mask)
    per_graph_rows: list[dict[str, Any]] = []
    for dataset, path in sorted(masks.items()):
        per_graph_rows.extend(summarize_mask(dataset, path))
    summary_rows = summarize_datasets(per_graph_rows)
    if not args.no_write:
        write_csv(per_graph_rows, Path(args.per_graph_output))
        write_csv(summary_rows, Path(args.summary_output))
    for row in summary_rows:
        print(
            "{dataset},{status},{n_graphs},{total_subgraphs},{pooled_coverage_fraction:.6f},"
            "{pooled_fraction_overlapping_pairs:.6f}".format(**row)
        )
    if not summary_rows:
        print("No subgraph mask rows found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
