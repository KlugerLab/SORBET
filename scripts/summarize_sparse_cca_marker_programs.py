#!/usr/bin/env python3
"""Export sparse CCA marker-program tables from combined model fits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import SORBET.reasoning as reasoning


DATASETS = ("cosmx", "imc", "codex")
HOPS = (0, 1, 2, 3)
SELECTION_POLICIES = ("top-k", "threshold", "nonzero")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_marker_row(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows or not rows[0]:
        raise ValueError(f"Empty marker file: {path}")
    return rows[0]


def load_markers(model_dir: Path, hop: int) -> list[str]:
    hop_path = model_dir / f"markers_hop_{hop}.csv"
    if hop_path.is_file():
        return read_marker_row(hop_path)
    return read_marker_row(model_dir / "markers.csv")


def selection_value(args: argparse.Namespace) -> str:
    if args.selection_policy == "top-k":
        return str(args.selected_top_k)
    if args.selection_policy == "threshold":
        return str(args.selected_threshold)
    return str(args.eps)


def apply_marker_selection(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)

    for dataset_rows in by_dataset.values():
        dataset_rows.sort(key=lambda row: int(row["rank"]))
        if args.selection_policy == "top-k":
            selected = {row["marker"] for row in dataset_rows[: args.selected_top_k]}
            for row in dataset_rows:
                row["selected"] = int(row["marker"] in selected)
        elif args.selection_policy == "threshold":
            threshold = float(args.selected_threshold)
            for row in dataset_rows:
                row["selected"] = int(float(row["weight_norm"]) >= threshold)
        elif args.selection_policy == "nonzero":
            for row in dataset_rows:
                row["selected"] = int(float(row["weight_norm"]) > args.eps)
        else:
            raise ValueError(f"Unknown selection policy: {args.selection_policy}")

        for row in dataset_rows:
            row["selection_policy"] = args.selection_policy
            row["selection_value"] = selection_value(args)


def component_rows_for_dataset(dataset: str, dataset_root: Path, *, eps: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    long_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    model_dir = dataset_root / "models"
    for hop in HOPS:
        model_path = model_dir / f"sparse_cca_model_hop_{hop}.p"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        markers = load_markers(model_dir, hop)
        model = reasoning.load_cca_model(str(model_path))
        if model.canonical_weight_vectors is None:
            raise ValueError(f"{dataset} hop {hop} has no canonical weights")
        weights, embedding_weights = model.canonical_weight_vectors
        weights = np.asarray(weights, dtype=float)
        embedding_weights = np.asarray(embedding_weights, dtype=float)
        if weights.ndim != 2:
            raise ValueError(f"{dataset} hop {hop} marker weights are not 2D: {weights.shape}")
        if weights.shape[1] != len(markers):
            raise ValueError(
                f"{dataset} hop {hop} marker count mismatch: {weights.shape[1]} weights vs {len(markers)} markers"
            )
        if weights.shape[0] != 5:
            raise ValueError(f"{dataset} hop {hop} produced {weights.shape[0]} components; expected 5")
        if np.isnan(weights).any() or np.isnan(embedding_weights).any():
            raise ValueError(f"{dataset} hop {hop} contains NaN canonical weights")
        if not np.count_nonzero(np.abs(weights) > eps):
            raise ValueError(f"{dataset} hop {hop} has no nonzero marker weights")
        for component_idx in range(weights.shape[0]):
            component = f"hop{hop}_C{component_idx + 1}"
            component_abs = np.abs(weights[component_idx])
            order = np.argsort(-component_abs)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            for marker_idx, marker in enumerate(markers):
                weight = float(weights[component_idx, marker_idx])
                long_rows.append(
                    {
                        "dataset": dataset,
                        "hop": hop,
                        "component": component,
                        "component_index": component_idx + 1,
                        "marker": marker,
                        "weight": weight,
                        "abs_weight": abs(weight),
                        "selected": int(abs(weight) > eps),
                        "component_rank": int(ranks[marker_idx]),
                    }
                )
        model_rows.append(
            {
                "dataset": dataset,
                "hop": hop,
                "model_path": str(model_path),
                "sha256": sha256_file(model_path),
                "component_count": int(weights.shape[0]),
                "marker_count": int(weights.shape[1]),
                "nonzero_marker_weights": int(np.count_nonzero(np.abs(weights) > eps)),
            }
        )
    return long_rows, model_rows


def summarize(args: argparse.Namespace) -> int:
    output_root = args.output_root.resolve()
    all_long: list[dict[str, Any]] = []
    all_model_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        rows, model_rows = component_rows_for_dataset(dataset, output_root / dataset, eps=args.eps)
        all_long.extend(rows)
        all_model_rows.extend(model_rows)

    if not all_long:
        raise ValueError("No sparse CCA marker weights were loaded")

    long_fields = [
        "dataset",
        "hop",
        "component",
        "component_index",
        "marker",
        "weight",
        "abs_weight",
        "selected",
        "component_rank",
    ]
    write_csv(output_root / "component_weights_long.csv", all_long, long_fields)

    norm_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        dataset_rows = [row for row in all_long if row["dataset"] == dataset]
        markers = sorted({str(row["marker"]) for row in dataset_rows})
        for marker in markers:
            vals = np.array([float(row["weight"]) for row in dataset_rows if row["marker"] == marker], dtype=float)
            norm = float(np.linalg.norm(vals))
            norm_rows.append(
                {
                    "dataset": dataset,
                    "marker": marker,
                    "weight_norm": norm,
                    "max_abs_weight": float(np.max(np.abs(vals))) if vals.size else 0.0,
                    "nonzero_components": int(np.count_nonzero(np.abs(vals) > args.eps)),
                    "selected": 0,
                }
            )
    norm_rows.sort(key=lambda row: (row["dataset"] != "cosmx", -float(row["weight_norm"]), row["marker"]))

    rank_by_dataset: dict[str, int] = {}
    for row in norm_rows:
        dataset = str(row["dataset"])
        rank_by_dataset[dataset] = rank_by_dataset.get(dataset, 0) + 1
        row["rank"] = rank_by_dataset[dataset]
    apply_marker_selection(norm_rows, args)
    norm_fields = [
        "dataset",
        "marker",
        "weight_norm",
        "max_abs_weight",
        "nonzero_components",
        "selected",
        "rank",
        "selection_policy",
        "selection_value",
    ]
    write_csv(
        output_root / "marker_weight_norms.csv",
        norm_rows,
        norm_fields,
    )

    status_rows = []
    for dataset in args.datasets:
        rows = [row for row in norm_rows if row["dataset"] == dataset]
        write_csv(
            output_root / f"ranked_markers_{dataset}.csv",
            rows,
            norm_fields,
        )
        selected = [row for row in rows if int(row["selected"])]
        excluded = [row for row in rows if not int(row["selected"])]
        status = "complete"
        detail = ""
        if not selected:
            status = "failed_no_selected_markers"
            detail = "No selected sparse CCA markers"
        if dataset == "cosmx" and not excluded:
            status = "marker_subset_blocked_no_excluded_markers"
            detail = f"CosMx has no excluded markers under selection policy {args.selection_policy}={selection_value(args)}"
        status_rows.append(
            {
                "dataset": dataset,
                "selection_policy": args.selection_policy,
                "selection_value": selection_value(args),
                "selected_markers": len(selected),
                "excluded_markers": len(excluded),
                "status": status,
                "detail": detail,
            }
        )
        if args.require_cosmx_excluded and dataset == "cosmx" and not excluded:
            raise ValueError(detail)

    heatmap_rows = []
    top_cosmx = {
        row["marker"]
        for row in [r for r in norm_rows if r["dataset"] == "cosmx"][: args.top_markers]
    }
    for row in all_long:
        if row["dataset"] != "cosmx":
            continue
        if row["marker"] not in top_cosmx:
            continue
        heatmap_rows.append(row)
    write_csv(output_root / "marker_program_heatmap_source.csv", heatmap_rows, long_fields)
    write_csv(
        output_root / "sparse_cca_marker_program_status.csv",
        status_rows,
        ["dataset", "selection_policy", "selection_value", "selected_markers", "excluded_markers", "status", "detail"],
    )

    manifest_rows = []
    for path in sorted(output_root.glob("*.csv")):
        manifest_rows.append(
            {
                "artifact": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    write_csv(output_root / "sparse_cca_artifact_manifest.csv", manifest_rows, ["artifact", "path", "size_bytes", "sha256"])
    with (output_root / "sparse_cca_model_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "models": all_model_rows,
                "eps": args.eps,
                "datasets": args.datasets,
                "selection_policy": args.selection_policy,
                "selection_value": selection_value(args),
            },
            handle,
            indent=2,
        )
    print(f"Wrote sparse CCA marker-program artifacts under {output_root}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--top-markers", type=int, default=30)
    parser.add_argument("--selection-policy", choices=SELECTION_POLICIES, default="top-k")
    parser.add_argument("--selected-top-k", type=int, default=30)
    parser.add_argument("--selected-threshold", type=float, default=0.1)
    parser.add_argument("--require-cosmx-excluded", action="store_true")
    return parser.parse_args()


def main() -> int:
    return summarize(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
