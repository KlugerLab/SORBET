#!/usr/bin/env python3
"""Select an IDWS distance exponent without using downstream TCN significance.

The selector uses an upstream anchor-label task: each subgraph anchor is scored
from all other subgraph anchors by inverse-distance weighting, and the p value is
chosen by held-out anchor AUROC.  Cell-level IDWS distributions are written only
as sensitivity context.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def parse_p_values(raw: Iterable[str]) -> list[float]:
    out: list[float] = []
    for item in raw:
        for part in str(item).split(","):
            if part.strip():
                out.append(float(part))
    if not out:
        raise ValueError("At least one p value is required")
    return out


def p_label(value: float) -> str:
    return f"{float(value):g}"


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = {"embeddings", "labels"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} is missing keys: {sorted(missing)}")
    return {key: data[key] for key in data.files}


def pairwise_distances(x: np.ndarray, distance: str) -> np.ndarray:
    if distance == "euclidean":
        sq = np.sum(x * x, axis=1)
        d2 = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
        np.maximum(d2, 0, out=d2)
        return np.sqrt(d2, out=d2)
    if distance == "manhattan":
        return np.sum(np.abs(x[:, None, :] - x[None, :, :]), axis=-1)
    raise ValueError(f"Unsupported selection distance: {distance}")


def anchor_groups_from_subgraphs(subgraphs: np.ndarray) -> np.ndarray:
    groups: list[str] = []
    for value in subgraphs:
        text = str(value)
        if "_sg_" in text:
            groups.append(text.split("_sg_", 1)[0])
        else:
            groups.append(text)
    return np.asarray(groups)


def loo_anchor_scores(
    anchor_embedding: np.ndarray,
    labels_01: np.ndarray,
    p_values: list[float],
    distance: str,
    groups: np.ndarray | None = None,
) -> dict[float, np.ndarray]:
    labels = labels_01.astype(float).copy()
    labels[labels < 1] = -1.0
    distances = pairwise_distances(anchor_embedding, distance=distance)
    if groups is not None:
        if groups.shape[0] != distances.shape[0]:
            raise ValueError("Anchor groups must match anchor count")
        distances[groups[:, None] == groups[None, :]] = np.inf
    else:
        np.fill_diagonal(distances, np.inf)
    distances = np.maximum(distances, np.finfo(float).tiny)

    scores: dict[float, np.ndarray] = {}
    for p in p_values:
        weights = np.power(1.0 / distances, float(p))
        denominators = np.sum(weights, axis=1)
        numerators = weights @ labels
        score = numerators / denominators
        score[np.isnan(score)] = 0
        scores[p] = score
    return scores


def cell_idw_scores(
    cell_embedding: np.ndarray,
    subgraph_embedding: np.ndarray,
    labels_01: np.ndarray,
    p_values: list[float],
    distance: str,
    chunk_size: int | None,
) -> dict[float, np.ndarray]:
    labels = labels_01.astype(float).copy()
    labels[labels < 1] = -1.0
    label_weights = labels[:, None]
    n_cells = cell_embedding.shape[0]
    scores = {p: np.empty(n_cells, dtype=float) for p in p_values}
    chunk = max(1, int(chunk_size)) if chunk_size else 10000
    eps = np.finfo(float).tiny
    if distance == "euclidean":
        subgraph_sq = np.sum(subgraph_embedding * subgraph_embedding, axis=1)[:, None]

    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        cell_chunk = cell_embedding[start:end]
        if distance == "euclidean":
            cell_sq = np.sum(cell_chunk * cell_chunk, axis=1)[None, :]
            dist_sq = subgraph_sq + cell_sq - 2 * (subgraph_embedding @ cell_chunk.T)
            np.maximum(dist_sq, 0, out=dist_sq)
            distances = np.sqrt(dist_sq, out=dist_sq)
        elif distance == "manhattan":
            distances = np.sum(np.abs(subgraph_embedding[:, None, :] - cell_chunk[None, :, :]), axis=-1)
        else:
            raise ValueError(f"Unsupported cell-score distance: {distance}")
        np.maximum(distances, eps, out=distances)
        for p in p_values:
            weights = np.power(1.0 / distances, float(p))
            denominators = np.sum(weights, axis=0)
            numerators = np.sum(weights * label_weights, axis=0)
            score = numerators / denominators
            score[np.isnan(score)] = 0
            scores[p][start:end] = score
    return scores


def metric_rows(scores: dict[float, np.ndarray], labels_01: np.ndarray, default_p: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    default_key = min(scores, key=lambda p: abs(float(p) - float(default_p)))
    default_scores = scores[default_key]
    for p, score in sorted(scores.items(), key=lambda kv: float(kv[0])):
        prob = np.clip((score + 1.0) / 2.0, 0.0, 1.0)
        pred = (score >= 0).astype(int)
        rows.append(
            {
                "p": p_label(p),
                "anchor_auroc": f"{roc_auc_score(labels_01, score):.10f}",
                "anchor_pr_auc": f"{average_precision_score(labels_01, score):.10f}",
                "anchor_brier": f"{brier_score_loss(labels_01, prob):.10f}",
                "anchor_accuracy_at_zero": f"{float(np.mean(pred == labels_01)):.10f}",
                "anchor_score_min": f"{float(np.min(score)):.10f}",
                "anchor_score_max": f"{float(np.max(score)):.10f}",
                "anchor_score_mean": f"{float(np.mean(score)):.10f}",
                "anchor_score_std": f"{float(np.std(score)):.10f}",
                "spearman_vs_default": f"{spearman(score, default_scores):.10f}",
            }
        )
    return rows


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ar = rankdata(a)
    br = rankdata(b)
    if np.std(ar) == 0 or np.std(br) == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=float)
    ranks[order] = np.arange(1, values.shape[0] + 1, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(sorted_values):
        end = start + 1
        while end < len(sorted_values) and sorted_values[end] == sorted_values[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = np.mean(np.arange(start + 1, end + 1, dtype=float))
        start = end
    return ranks


def distribution_rows(cell_scores: dict[float, np.ndarray], threshold: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for p, score in sorted(cell_scores.items(), key=lambda kv: float(kv[0])):
        rows.append(
            {
                "p": p_label(p),
                "n_cells": int(score.size),
                "min": f"{float(np.min(score)):.10f}",
                "p01": f"{float(np.quantile(score, 0.01)):.10f}",
                "p05": f"{float(np.quantile(score, 0.05)):.10f}",
                "median": f"{float(np.median(score)):.10f}",
                "p95": f"{float(np.quantile(score, 0.95)):.10f}",
                "p99": f"{float(np.quantile(score, 0.99)):.10f}",
                "max": f"{float(np.max(score)):.10f}",
                "mean": f"{float(np.mean(score)):.10f}",
                "std": f"{float(np.std(score)):.10f}",
                "n_positive": int(np.sum(score > 0)),
                "n_negative": int(np.sum(score < 0)),
                "n_ge_threshold": int(np.sum(score >= threshold)),
                "n_le_neg_threshold": int(np.sum(score <= -threshold)),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def select_p(rows: list[dict[str, object]], tie_tolerance: float, default_p: float) -> tuple[float, str]:
    parsed = [(float(row["p"]), float(row["anchor_auroc"])) for row in rows]
    best = max(v for _p, v in parsed)
    candidates = [p for p, value in parsed if best - value <= tie_tolerance]
    selected = min(candidates, key=lambda p: (abs(p - default_p), p))
    reason = (
        f"max anchor AUROC={best:.10f}; selected p={selected:g} from "
        f"{len(candidates)} candidate(s) within tolerance {tie_tolerance:g}, "
        f"preferring closest to default p={default_p:g}"
    )
    return selected, reason


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-embedding-npz", required=True, type=Path)
    parser.add_argument("--subgraph-embedding-npz", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--p-values", nargs="+", default=["0.5", "1", "2", "3", "4", "5", "10"])
    parser.add_argument("--default-p", type=float, default=2.0)
    parser.add_argument("--tie-tolerance", type=float, default=0.005)
    parser.add_argument("--n-pcs", type=int, default=10)
    parser.add_argument("--distance", default="euclidean", choices=["euclidean", "manhattan"])
    parser.add_argument("--idws-threshold", type=float, default=0.0)
    parser.add_argument("--cell-chunk-size", type=int, default=None)
    parser.add_argument(
        "--include-same-graph-anchors",
        action="store_true",
        help="Allow anchors from the same graph/FOV in the upstream p-selection task.",
    )
    parser.add_argument("--write-metrics", type=Path, default=None)
    parser.add_argument("--write-distribution", type=Path, default=None)
    parser.add_argument("--write-summary", type=Path, default=None)
    parser.add_argument("--save-cell-scores", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    p_values = parse_p_values(args.p_values)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cell = load_embeddings(args.cell_embedding_npz.resolve())
    sub = load_embeddings(args.subgraph_embedding_npz.resolve())
    cell_embedding = np.asarray(cell["embeddings"], dtype=float)
    subgraph_embedding = np.asarray(sub["embeddings"], dtype=float)
    labels_01 = np.asarray(sub["labels"], dtype=int).reshape(-1)
    if set(np.unique(labels_01).tolist()).difference({0, 1}):
        raise ValueError(f"Subgraph labels must be 0/1, got {sorted(np.unique(labels_01).tolist())}")

    pca = PCA(n_components=min(int(args.n_pcs), cell_embedding.shape[1], subgraph_embedding.shape[1]))
    cell_pcs = pca.fit_transform(cell_embedding)
    subgraph_pcs = pca.transform(subgraph_embedding)

    groups = None if args.include_same_graph_anchors else anchor_groups_from_subgraphs(sub["subgraphs"])
    anchor_scores = loo_anchor_scores(subgraph_pcs, labels_01, p_values, distance=args.distance, groups=groups)
    metrics = metric_rows(anchor_scores, labels_01, default_p=args.default_p)
    selected_p, selection_reason = select_p(metrics, tie_tolerance=args.tie_tolerance, default_p=args.default_p)

    cell_scores = cell_idw_scores(
        cell_pcs,
        subgraph_pcs,
        labels_01,
        p_values,
        distance=args.distance,
        chunk_size=args.cell_chunk_size,
    )
    distributions = distribution_rows(cell_scores, threshold=float(args.idws_threshold))

    metrics_path = args.write_metrics.resolve() if args.write_metrics else output_dir / "idws_p_selection_metrics.csv"
    dist_path = args.write_distribution.resolve() if args.write_distribution else output_dir / "idws_p_cell_distribution.csv"
    summary_path = args.write_summary.resolve() if args.write_summary else output_dir / "idws_p_selection_summary.json"
    write_csv(metrics_path, metrics)
    write_csv(dist_path, distributions)

    if args.save_cell_scores:
        np.savez_compressed(output_dir / "idws_cell_scores_p_sweep.npz", **{f"p_{p_label(p)}": v for p, v in cell_scores.items()})

    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cell_embedding_npz": str(args.cell_embedding_npz.resolve()),
        "subgraph_embedding_npz": str(args.subgraph_embedding_npz.resolve()),
        "n_cells": int(cell_embedding.shape[0]),
        "n_subgraph_anchors": int(subgraph_embedding.shape[0]),
        "n_positive_anchors": int(np.sum(labels_01 == 1)),
        "n_negative_anchors": int(np.sum(labels_01 == 0)),
        "p_values": [p_label(p) for p in p_values],
        "selected_p": p_label(selected_p),
        "selection_rule": "maximize leave-one-anchor-out AUROC; if tied within tolerance, prefer closest to default p",
        "same_graph_anchors_excluded": not bool(args.include_same_graph_anchors),
        "tie_tolerance": float(args.tie_tolerance),
        "default_p": float(args.default_p),
        "selection_reason": selection_reason,
        "n_pcs": int(pca.n_components_),
        "distance": args.distance,
        "idws_threshold_for_distribution_counts": float(args.idws_threshold),
        "metrics_csv": str(metrics_path),
        "distribution_csv": str(dist_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
