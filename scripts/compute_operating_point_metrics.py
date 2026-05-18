#!/usr/bin/env python3
"""Compute operating-point metrics from frozen submission predictions.

The AUROC/PR-AUC tables are threshold-free. This script adds descriptive
thresholded metrics for reviewer-response tables without rerunning models. The
``youden_test_descriptive`` threshold is selected on the same held-out split and
must be described as descriptive, not as a deployment-tuned operating point.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COSMX_PER_FOLD = ROOT / "docs/external_top_models_repro/metrics/per_fold_metrics.csv"
DEFAULT_BASELINE_PER_SPLIT = ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv"
DEFAULT_OTHER_DATASETS = {
    "imc": Path(
        "/banach1/shay/submission_ready_20260428/other_dataset_runs/"
        "submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/imc"
    ),
    "codex": Path(
        "/banach1/shay/submission_ready_20260428/other_dataset_runs/"
        "submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/codex"
    ),
}
DEFAULT_PER_SPLIT_OUTPUT = (
    ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_per_split_20260518.csv"
)
DEFAULT_SUMMARY_OUTPUT = (
    ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metric_or_nan(func, labels: Sequence[int], scores: Sequence[float]) -> float:
    try:
        return float(func(labels, scores))
    except ValueError:
        return float("nan")


def ece_score(labels: Sequence[int], scores: Sequence[float], n_bins: int = 10) -> float:
    if not labels:
        return float("nan")
    total = len(labels)
    ece = 0.0
    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        selected = [
            i
            for i, score in enumerate(scores)
            if (lo <= score < hi) or (idx == n_bins - 1 and lo <= score <= hi)
        ]
        if not selected:
            continue
        confidence = mean(float(scores[i]) for i in selected)
        accuracy = mean(int(labels[i]) for i in selected)
        ece += (len(selected) / total) * abs(accuracy - confidence)
    return ece


def load_sorbet_json(path: Path) -> tuple[list[str], list[int], list[float]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    graph_ids, labels, scores, _stored_auroc = payload[0]
    return [str(x) for x in graph_ids], [int(x) for x in labels], [float(x) for x in scores]


def load_baseline_pickle(path: Path, method_key: str) -> tuple[list[str], list[int], list[float]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if method_key == "augur":
        labels, scores, test_ids, _ = payload["weighted"]
    else:
        labels, scores, test_ids = payload
        if len(test_ids) == 1 and isinstance(test_ids[0], (list, tuple)):
            test_ids = test_ids[0]
    return [str(x) for x in test_ids], [int(x) for x in labels], [float(x) for x in scores]


def split_index_from_path(path: Path) -> tuple[str, str]:
    repeat = next((part for part in path.parts if part.startswith("repeat_")), "")
    split = path.stem.replace("_results", "")
    return repeat, split


def iter_sorbet_cosmx_rows(cosmx_per_fold: Path, model: str) -> Iterable[dict[str, Any]]:
    for row in read_csv(cosmx_per_fold):
        if row["output_dirname"] != model:
            continue
        path = ROOT / row["json_path"]
        graph_ids, labels, scores = load_sorbet_json(path)
        yield {
            "dataset": "cosmx",
            "method": "SORBET uncertainty",
            "method_key": "sorbet_uncertainty",
            "model": model,
            "repeat": f"repeat_{row['repeat']}",
            "split": f"split_{row['split']}",
            "prediction_path": str(path),
            "graph_ids": graph_ids,
            "labels": labels,
            "scores": scores,
        }


def iter_sorbet_other_dataset_rows(dataset_roots: dict[str, Path], model: str) -> Iterable[dict[str, Any]]:
    for dataset, root in sorted(dataset_roots.items()):
        for path in sorted(root.glob(f"repeat_*/perf/{model}/split_*.json")):
            if path.name.endswith("_best_config.json"):
                continue
            repeat, split = split_index_from_path(path)
            graph_ids, labels, scores = load_sorbet_json(path)
            yield {
                "dataset": dataset,
                "method": "SORBET uncertainty",
                "method_key": "sorbet_uncertainty",
                "model": model,
                "repeat": repeat,
                "split": split,
                "prediction_path": str(path),
                "graph_ids": graph_ids,
                "labels": labels,
                "scores": scores,
            }


def iter_baseline_rows(baseline_per_split: Path) -> Iterable[dict[str, Any]]:
    if not baseline_per_split.is_file():
        return
    for row in read_csv(baseline_per_split):
        path = Path(row["result_path"])
        method_key = row["method_key"]
        if not path.is_file():
            continue
        graph_ids, labels, scores = load_baseline_pickle(path, method_key)
        yield {
            "dataset": row["dataset"],
            "method": row["method"],
            "method_key": method_key,
            "model": method_key,
            "repeat": row["repeat"],
            "split": row["split"],
            "prediction_path": str(path),
            "graph_ids": graph_ids,
            "labels": labels,
            "scores": scores,
        }


def youden_threshold(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(set(labels)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(labels, scores)
    idx = int(np.nanargmax(tpr - fpr))
    threshold = float(thresholds[idx])
    if not math.isfinite(threshold):
        return 0.5
    return threshold


def confusion_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {
        "threshold": threshold,
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else float("nan"),
        "f1": metric_or_nan(lambda y, p: f1_score(y, p, zero_division=0), y_true, y_pred),
        "sensitivity": metric_or_nan(lambda y, p: recall_score(y, p, zero_division=0), y_true, y_pred),
        "specificity": float(specificity),
        "ppv": metric_or_nan(lambda y, p: precision_score(y, p, zero_division=0), y_true, y_pred),
        "npv": float(npv),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def score_row(input_row: dict[str, Any], threshold_strategy: str) -> dict[str, Any]:
    labels = input_row["labels"]
    scores = input_row["scores"]
    if threshold_strategy == "fixed_0.5":
        threshold = 0.5
    elif threshold_strategy == "youden_test_descriptive":
        threshold = youden_threshold(labels, scores)
    else:
        raise ValueError(f"Unsupported threshold strategy: {threshold_strategy}")
    metrics = confusion_metrics(labels, scores, threshold)
    return {
        "dataset": input_row["dataset"],
        "method": input_row["method"],
        "method_key": input_row["method_key"],
        "model": input_row["model"],
        "repeat": input_row["repeat"],
        "split": input_row["split"],
        "prediction_path": input_row["prediction_path"],
        "threshold_strategy": threshold_strategy,
        "n_graphs": len(labels),
        "n_positive": sum(labels),
        "auroc": metric_or_nan(roc_auc_score, labels, scores),
        "pr_auc": metric_or_nan(average_precision_score, labels, scores),
        "brier": metric_or_nan(brier_score_loss, labels, scores),
        "ece_10bin": ece_score(labels, scores),
        **metrics,
    }


def bootstrap_ci(values: Sequence[float], n_bootstrap: int, seed: int) -> tuple[float, float]:
    valid = np.asarray([float(value) for value in values if math.isfinite(float(value))], dtype=float)
    if len(valid) == 0:
        return float("nan"), float("nan")
    if len(valid) == 1:
        return float(valid[0]), float(valid[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(valid, size=(n_bootstrap, len(valid)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(rows: Sequence[dict[str, Any]], n_bootstrap: int, seed: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["dataset"], row["method"], row["method_key"], row["threshold_strategy"])
        groups.setdefault(key, []).append(row)
    metric_names = [
        "auroc",
        "pr_auc",
        "brier",
        "ece_10bin",
        "accuracy",
        "f1",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
    ]
    out: list[dict[str, Any]] = []
    for (dataset, method, method_key, threshold_strategy), group_rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "method_key": method_key,
            "threshold_strategy": threshold_strategy,
            "n_splits": len(group_rows),
            "mean_threshold": mean(float(row["threshold"]) for row in group_rows),
            "total_graph_evaluations": sum(int(row["n_graphs"]) for row in group_rows),
        }
        for metric in metric_names:
            values = [float(row[metric]) for row in group_rows if math.isfinite(float(row[metric]))]
            ci_low, ci_high = bootstrap_ci(values, n_bootstrap=n_bootstrap, seed=seed)
            summary[f"mean_{metric}"] = mean(values) if values else float("nan")
            summary[f"std_{metric}"] = stdev(values) if len(values) > 1 else 0.0
            summary[f"ci95_low_{metric}"] = ci_low
            summary[f"ci95_high_{metric}"] = ci_high
        out.append(summary)
    return out


def parse_dataset_roots(items: Sequence[str]) -> dict[str, Path]:
    roots = dict(DEFAULT_OTHER_DATASETS)
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--dataset-root must be DATASET=PATH, got {item!r}")
        dataset, path = item.split("=", 1)
        roots[dataset] = Path(path)
    return roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosmx-per-fold", default=str(DEFAULT_COSMX_PER_FOLD))
    parser.add_argument("--baseline-per-split", default=str(DEFAULT_BASELINE_PER_SPLIT))
    parser.add_argument("--dataset-root", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--model", default="uncertainty_heuristic_final")
    parser.add_argument(
        "--threshold-strategy",
        action="append",
        default=["fixed_0.5", "youden_test_descriptive"],
        choices=["fixed_0.5", "youden_test_descriptive"],
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--per-split-output", default=str(DEFAULT_PER_SPLIT_OUTPUT))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT))
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_roots = parse_dataset_roots(args.dataset_root)
    input_rows: list[dict[str, Any]] = []
    input_rows.extend(iter_sorbet_cosmx_rows(Path(args.cosmx_per_fold), args.model))
    input_rows.extend(iter_sorbet_other_dataset_rows(dataset_roots, args.model))
    if not args.no_baselines:
        input_rows.extend(iter_baseline_rows(Path(args.baseline_per_split)))
    per_split_rows = [
        score_row(input_row, strategy)
        for input_row in input_rows
        for strategy in args.threshold_strategy
    ]
    summary_rows = summarize(per_split_rows, n_bootstrap=args.n_bootstrap, seed=args.seed)
    if not args.no_write:
        write_csv(per_split_rows, Path(args.per_split_output))
        write_csv(summary_rows, Path(args.summary_output))
    for row in summary_rows:
        print(
            "{dataset},{method_key},{threshold_strategy},{n_splits},"
            "{mean_auroc:.10f},{mean_f1:.10f},{mean_sensitivity:.10f},"
            "{mean_specificity:.10f},{mean_ppv:.10f},{mean_npv:.10f}".format(**row)
        )
    if not summary_rows:
        print("No operating-point rows found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
