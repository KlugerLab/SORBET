#!/usr/bin/env python3
"""Summarize existing IMC/CODEX external-output metric JSONs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Sequence

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


DEFAULT_DATASETS = {
    "imc": Path("outputs/imc_learning_external"),
    "codex": Path("outputs/codex_learning_external"),
}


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
        if not selected:
            continue
        confidence = mean(scores[i] for i in selected)
        accuracy = mean(labels[i] for i in selected)
        ece += (len(selected) / total) * abs(accuracy - confidence)
    return ece


def metric_or_nan(func, labels: Sequence[int], scores: Sequence[float]) -> float:
    try:
        return float(func(labels, scores))
    except ValueError:
        return float("nan")


def read_split_json(path: Path) -> Dict[str, float]:
    with path.open() as handle:
        payload = json.load(handle)
    graph_ids, labels, scores, stored_auroc = payload[0]
    labels = [int(x) for x in labels]
    scores = [float(x) for x in scores]
    return {
        "n_graphs": len(graph_ids),
        "n_positive": sum(labels),
        "graph_auroc": metric_or_nan(roc_auc_score, labels, scores),
        "stored_graph_auroc": float(stored_auroc),
        "graph_pr_auc": metric_or_nan(average_precision_score, labels, scores),
        "brier": metric_or_nan(brier_score_loss, labels, scores),
        "ece_10bin": ece_score(labels, scores),
    }


def model_dirs(root: Path) -> Iterable[Path]:
    seen = set()
    for perf_dir in root.glob("repeat_*/perf/*"):
        if perf_dir.is_dir() and perf_dir.name not in seen:
            seen.add(perf_dir.name)
            yield perf_dir


def summarize_dataset(repo_root: Path, dataset: str, root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    abs_root = root if root.is_absolute() else repo_root / root
    if not abs_root.exists():
        return rows
    for model_template in sorted(model_dirs(abs_root), key=lambda p: p.name):
        model_name = model_template.name
        split_paths = sorted(abs_root.glob(f"repeat_*/perf/{model_name}/split_*.json"))
        split_paths = [p for p in split_paths if not p.name.endswith("_best_config.json")]
        metrics = [read_split_json(path) for path in split_paths]
        if not metrics:
            continue
        aurocs = [m["graph_auroc"] for m in metrics if not math.isnan(m["graph_auroc"])]
        prs = [m["graph_pr_auc"] for m in metrics if not math.isnan(m["graph_pr_auc"])]
        briers = [m["brier"] for m in metrics if not math.isnan(m["brier"])]
        eces = [m["ece_10bin"] for m in metrics if not math.isnan(m["ece_10bin"])]
        rows.append({
            "dataset": dataset,
            "output_root": str(root),
            "model": model_name,
            "n_splits": len(metrics),
            "mean_graph_auroc": mean(aurocs) if aurocs else float("nan"),
            "std_graph_auroc": stdev(aurocs) if len(aurocs) > 1 else 0.0,
            "mean_graph_pr_auc": mean(prs) if prs else float("nan"),
            "mean_brier": mean(briers) if briers else float("nan"),
            "mean_ece_10bin": mean(eces) if eces else float("nan"),
            "min_test_graphs": min(int(m["n_graphs"]) for m in metrics),
            "max_test_graphs": max(int(m["n_graphs"]) for m in metrics),
            "missing_splits": max(0, 50 - len(metrics)),
        })
    return rows


def write_csv(rows: Sequence[Dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "output_root",
        "model",
        "n_splits",
        "mean_graph_auroc",
        "std_graph_auroc",
        "mean_graph_pr_auc",
        "mean_brier",
        "mean_ece_10bin",
        "min_test_graphs",
        "max_test_graphs",
        "missing_splits",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        default="docs/external_top_models_repro/metrics/other_datasets_summary.csv",
    )
    parser.add_argument(
        "--dataset-root",
        action="append",
        default=[],
        metavar="DATASET=PATH",
        help="Additional or replacement dataset result root. DATASET must be imc or codex.",
    )
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    dataset_roots = dict(DEFAULT_DATASETS)
    for item in args.dataset_root:
        if "=" not in item:
            raise SystemExit(f"--dataset-root must be DATASET=PATH, got {item!r}")
        dataset, root = item.split("=", 1)
        if dataset not in DEFAULT_DATASETS:
            raise SystemExit(f"Unsupported dataset {dataset!r}; expected one of {sorted(DEFAULT_DATASETS)}")
        dataset_roots[dataset] = Path(root)
    rows: List[Dict[str, object]] = []
    for dataset, root in dataset_roots.items():
        rows.extend(summarize_dataset(repo_root, dataset, root))
    if not args.no_write:
        write_csv(rows, repo_root / args.output)
    for row in rows:
        print(
            "{dataset},{model},{n_splits},{mean_graph_auroc:.10f},"
            "{mean_graph_pr_auc:.10f},{mean_brier:.10f},{mean_ece_10bin:.10f},"
            "{missing_splits}".format(**row)
        )
    if not rows:
        print("No IMC/CODEX result rows found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
