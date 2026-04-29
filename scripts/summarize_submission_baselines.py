#!/usr/bin/env python3
"""Summarize submission baseline result pickles."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Sequence

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DEFAULT_ROOT = Path("/banach1/shay/submission_ready_20260428/baseline_runs/submission_baselines_same_splits_20260429_001")
DEFAULT_SUMMARY = Path("docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv")
DEFAULT_PER_SPLIT = Path("docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv")
METHOD_LABELS = {
    "augur": "Augur",
    "citrus": "CITRUS",
    "spacegm": "Space-GM",
    "cytocommunity": "CytoCommunity",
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
        confidence = mean(float(scores[i]) for i in selected)
        accuracy = mean(int(labels[i]) for i in selected)
        ece += (len(selected) / total) * abs(accuracy - confidence)
    return ece


def metric_or_nan(func, labels: Sequence[int], scores: Sequence[float]) -> float:
    try:
        return float(func(labels, scores))
    except ValueError:
        return float("nan")


def load_baseline_pickle(path: Path, method: str) -> tuple[list[int], list[float], list[str]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if method == "augur":
        payload = payload["weighted"]
        labels, preds, test_ids, _ = payload
    else:
        labels, preds, test_ids = payload
        if len(test_ids) == 1 and isinstance(test_ids[0], (list, tuple)):
            test_ids = test_ids[0]
    return [int(x) for x in labels], [float(x) for x in preds], [str(x) for x in test_ids]


def infer_expected_splits(dataset_root: Path) -> int:
    total = 0
    for split_path in dataset_root.glob("repeat_*/data_split.json"):
        total += len(json.loads(split_path.read_text()))
    return total


def summarize_dataset(dataset: str, dataset_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baselines_dir = dataset_root / "baselines"
    expected = infer_expected_splits(dataset_root)
    per_split: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    if not baselines_dir.exists():
        return summary, per_split

    method_dirs = sorted({
        path.parent.name
        for path in baselines_dir.glob("repeat_*/*/split_*_results.p")
    })
    for method in method_dirs:
        rows: list[dict[str, Any]] = []
        for result_path in sorted(baselines_dir.glob(f"repeat_*/{method}/split_*_results.p")):
            repeat = result_path.parent.parent.name
            split = result_path.stem.replace("_results", "")
            labels, scores, test_ids = load_baseline_pickle(result_path, method)
            row = {
                "dataset": dataset,
                "method": METHOD_LABELS.get(method, method),
                "method_key": method,
                "output_root": str(dataset_root),
                "repeat": repeat,
                "split": split,
                "n_graphs": len(labels),
                "n_positive": sum(labels),
                "graph_auroc": metric_or_nan(roc_auc_score, labels, scores),
                "graph_pr_auc": metric_or_nan(average_precision_score, labels, scores),
                "brier": metric_or_nan(brier_score_loss, labels, scores),
                "ece_10bin": ece_score(labels, scores),
                "test_ids": ";".join(test_ids),
                "result_path": str(result_path),
            }
            rows.append(row)
            per_split.append(row)

        aurocs = [row["graph_auroc"] for row in rows if not math.isnan(row["graph_auroc"])]
        prs = [row["graph_pr_auc"] for row in rows if not math.isnan(row["graph_pr_auc"])]
        briers = [row["brier"] for row in rows if not math.isnan(row["brier"])]
        eces = [row["ece_10bin"] for row in rows if not math.isnan(row["ece_10bin"])]
        summary.append({
            "dataset": dataset,
            "method": METHOD_LABELS.get(method, method),
            "method_key": method,
            "output_root": str(dataset_root),
            "n_splits": len(rows),
            "expected_splits": expected,
            "missing_splits": max(0, expected - len(rows)),
            "valid_auroc_splits": len(aurocs),
            "mean_graph_auroc": mean(aurocs) if aurocs else float("nan"),
            "std_graph_auroc": stdev(aurocs) if len(aurocs) > 1 else 0.0,
            "mean_graph_pr_auc": mean(prs) if prs else float("nan"),
            "mean_brier": mean(briers) if briers else float("nan"),
            "mean_ece_10bin": mean(eces) if eces else float("nan"),
        })
    return summary, per_split


def write_csv(rows: Sequence[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--per-split-output", default=str(DEFAULT_PER_SPLIT))
    parser.add_argument("--dataset-root", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_roots = {
        path.name: path
        for path in sorted(Path(args.root).glob("*"))
        if path.is_dir() and (path / "baselines").exists()
    }
    for item in args.dataset_root:
        if "=" not in item:
            raise SystemExit(f"--dataset-root must be DATASET=PATH, got {item!r}")
        dataset, root = item.split("=", 1)
        dataset_roots[dataset] = Path(root)

    summaries: list[dict[str, Any]] = []
    per_split: list[dict[str, Any]] = []
    for dataset, root in sorted(dataset_roots.items()):
        summary_rows, split_rows = summarize_dataset(dataset, root)
        summaries.extend(summary_rows)
        per_split.extend(split_rows)

    if not summaries:
        print("No baseline rows found.")
        return 1
    for row in summaries:
        print(
            "{dataset},{method_key},{n_splits}/{expected_splits},"
            "{mean_graph_auroc:.10f},{mean_graph_pr_auc:.10f},"
            "{mean_brier:.10f},{mean_ece_10bin:.10f},{missing_splits}".format(**row)
        )
    if not args.no_write:
        write_csv(summaries, Path(args.summary_output))
        write_csv(per_split, Path(args.per_split_output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
