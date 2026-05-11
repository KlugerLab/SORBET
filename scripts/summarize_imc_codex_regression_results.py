#!/usr/bin/env python3
"""Summarize IMC/CODEX regression-ablation perf JSONs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev


def read_perf(path: Path) -> tuple[float, float | None]:
    payload = json.loads(path.read_text())
    graph_auroc = float(payload[0][3])
    subgraph_auroc = None
    if len(payload) > 1:
        try:
            subgraph_auroc = float(payload[1][3])
        except (TypeError, ValueError, IndexError):
            subgraph_auroc = None
    return graph_auroc, subgraph_auroc


def summarize(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir() and path.name not in {"logs"}):
        for variant_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            graph_vals: list[float] = []
            subgraph_vals: list[float] = []
            paths = sorted(variant_dir.glob("repeat_*/perf/default/split_*.json"))
            for path in paths:
                graph_auroc, subgraph_auroc = read_perf(path)
                graph_vals.append(graph_auroc)
                if subgraph_auroc is not None:
                    subgraph_vals.append(subgraph_auroc)
            if not paths:
                continue
            rows.append(
                {
                    "dataset": dataset_dir.name,
                    "variant": variant_dir.name,
                    "n_splits": len(paths),
                    "mean_graph_auroc": mean(graph_vals),
                    "std_graph_auroc": pstdev(graph_vals) if len(graph_vals) > 1 else 0.0,
                    "min_graph_auroc": min(graph_vals),
                    "max_graph_auroc": max(graph_vals),
                    "mean_subgraph_auroc": mean(subgraph_vals) if subgraph_vals else "",
                    "std_subgraph_auroc": pstdev(subgraph_vals) if len(subgraph_vals) > 1 else (0.0 if subgraph_vals else ""),
                    "output_root": str(root),
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "variant",
        "n_splits",
        "mean_graph_auroc",
        "std_graph_auroc",
        "min_graph_auroc",
        "max_graph_auroc",
        "mean_subgraph_auroc",
        "std_subgraph_auroc",
        "output_root",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--write-csv",
        type=Path,
        default=Path("docs/external_top_models_repro/metrics/imc_codex_regression_summary.csv"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = summarize(args.root)
    if not rows:
        raise SystemExit(f"No perf JSONs found under {args.root}")
    write_csv(rows, args.write_csv)
    for row in rows:
        print(
            f"{row['dataset']},{row['variant']}: n={row['n_splits']} "
            f"graph AUROC={float(row['mean_graph_auroc']):.10f} ± {float(row['std_graph_auroc']):.10f}"
        )
    print(f"Wrote {args.write_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
