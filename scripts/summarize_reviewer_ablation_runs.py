#!/usr/bin/env python3
"""Summarize reviewer-ablation SORBET run roots."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable, Sequence

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


DEFAULT_ROOT = Path("/banach1/shay/submission_ready_20260428/reviewer_ablation_runs")
DATASETS = ("imc", "codex", "cosmx")


def ece_score(labels: Sequence[int], scores: Sequence[float], n_bins: int = 10) -> float:
    total = len(labels)
    if total == 0:
        return float("nan")
    ece = 0.0
    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        selected = [
            i for i, score in enumerate(scores)
            if (lo <= score < hi) or (idx == n_bins - 1 and lo <= score <= hi)
        ]
        if selected:
            confidence = mean(scores[i] for i in selected)
            accuracy = mean(labels[i] for i in selected)
            ece += (len(selected) / total) * abs(accuracy - confidence)
    return ece


def metric_or_nan(func, labels: Sequence[int], scores: Sequence[float]) -> float:
    try:
        return float(func(labels, scores))
    except ValueError:
        return float("nan")


def read_split(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text())
    graph_ids, labels, scores, stored_auroc = payload[0]
    labels = [int(x) for x in labels]
    scores = [float(x) for x in scores]
    return {
        "n_graphs": len(graph_ids),
        "n_positive": sum(labels),
        "stored_graph_auroc": float(stored_auroc),
        "graph_auroc": metric_or_nan(roc_auc_score, labels, scores),
        "graph_pr_auc": metric_or_nan(average_precision_score, labels, scores),
        "brier": metric_or_nan(brier_score_loss, labels, scores),
        "ece_10bin": ece_score(labels, scores),
    }


def candidate_roots(root: Path) -> Iterable[Path]:
    if any((root / dataset).is_dir() for dataset in DATASETS):
        yield root
        return
    for child in sorted(root.iterdir() if root.is_dir() else []):
        if child.is_dir() and any((child / dataset).is_dir() for dataset in DATASETS):
            yield child


def summarize_root(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    root_protocol = "smoke" if root.name.endswith("_smoke") else "full_or_partial"
    expected_splits = 1 if root_protocol == "smoke" else 50
    for dataset in DATASETS:
        dataset_root = root / dataset
        if not dataset_root.is_dir():
            continue
        model_names = sorted({p.name for p in dataset_root.glob("repeat_*/perf/*") if p.is_dir()})
        for model_name in model_names:
            split_paths = sorted(dataset_root.glob(f"repeat_*/perf/{model_name}/split_*.json"))
            split_paths = [p for p in split_paths if not p.name.endswith("_best_config.json")]
            metrics = [read_split(path) for path in split_paths]
            if not metrics:
                continue
            aurocs = [m["graph_auroc"] for m in metrics if not math.isnan(m["graph_auroc"])]
            prs = [m["graph_pr_auc"] for m in metrics if not math.isnan(m["graph_pr_auc"])]
            briers = [m["brier"] for m in metrics if not math.isnan(m["brier"])]
            eces = [m["ece_10bin"] for m in metrics if not math.isnan(m["ece_10bin"])]
            missing_splits = max(0, expected_splits - len(metrics))
            protocol = root_protocol
            if root_protocol != "smoke" and missing_splits == 0:
                protocol = "full_10x5"
            rows.append(
                {
                    "ablation_root": str(root),
                    "protocol": protocol,
                    "dataset": dataset,
                    "model": model_name,
                    "n_splits": len(metrics),
                    "expected_splits": expected_splits,
                    "missing_splits": missing_splits,
                    "mean_graph_auroc": mean(aurocs) if aurocs else float("nan"),
                    "std_graph_auroc": stdev(aurocs) if len(aurocs) > 1 else 0.0,
                    "mean_graph_pr_auc": mean(prs) if prs else float("nan"),
                    "mean_brier": mean(briers) if briers else float("nan"),
                    "mean_ece_10bin": mean(eces) if eces else float("nan"),
                    "min_test_graphs": min(int(m["n_graphs"]) for m in metrics),
                    "max_test_graphs": max(int(m["n_graphs"]) for m in metrics),
                }
            )
    return rows


def write_csv(rows: Sequence[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ablation_root",
        "protocol",
        "dataset",
        "model",
        "n_splits",
        "expected_splits",
        "missing_splits",
        "mean_graph_auroc",
        "std_graph_auroc",
        "mean_graph_pr_auc",
        "mean_brier",
        "mean_ece_10bin",
        "min_test_graphs",
        "max_test_graphs",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[], type=Path, help="A run root or directory containing run roots.")
    parser.add_argument("--output", default="docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    roots = args.root or [DEFAULT_ROOT]
    rows: list[dict[str, object]] = []
    for root in roots:
        for candidate in candidate_roots(root):
            rows.extend(summarize_root(candidate))
    write_csv(rows, args.output)
    for row in rows:
        print(
            "{protocol},{dataset},{model},{n_splits},{mean_graph_auroc:.10f},{mean_graph_pr_auc:.10f},{missing_splits}".format(
                **row
            )
        )
    if not rows:
        print("No reviewer ablation rows found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
