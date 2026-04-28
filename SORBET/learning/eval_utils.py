from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from .predict import predict_graphs_from_subgraphs


def get_graph_combination_strategy(config: Dict[str, Any]) -> str:
    """Return the graph-level combination strategy implied by a config."""
    strategy = "weighted_mean" if config.get("uncertainty_weighting") == "heuristic" else "mean"
    if config.get("aggregation_mode") == "dispersion_shrinkage":
        strategy = "dispersion_shrinkage"
    # Keep eval behavior aligned with run_baseline_export_perf recommendation.
    if config.get("uncertainty_head"):
        strategy = "weighted_mean"
    return strategy


def summarize_graph_predictions(
    config: Dict[str, Any],
    subgraph_ids: List[str],
    labels: List[int],
    predictions: List[float],
    test_aux: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize graph-level predictions from subgraph-level outputs.

    This mirrors the graph-level export logic used by the main perf runner so that
    HPO/search selection and final export evaluate configs the same way.
    """
    labels_arr = np.asarray(labels)
    preds_arr = np.asarray(predictions, dtype=np.float64)
    subgraph_auroc = roc_auc_score(labels_arr, preds_arr) if len(set(labels_arr.tolist())) > 1 else float("nan")

    preds_by_graph: Dict[str, List[float]] = defaultdict(list)
    for sgi, pi in zip(subgraph_ids, preds_arr):
        gi = sgi.split("sg")[0].rstrip("_")
        preds_by_graph[gi].append(float(pi))

    if test_aux and "graph_ids" in test_aux and "graph_preds" in test_aux and "graph_labels" in test_aux:
        order = np.argsort(test_aux["graph_ids"])
        graph_ids = [test_aux["graph_ids"][i] for i in order]
        graph_labels = [int(test_aux["graph_labels"][i]) for i in order]
        graph_preds_mean = [float(test_aux["graph_preds"][i]) for i in order]
    elif test_aux and "preds_var" in test_aux:
        gids, glabs, gpreds = predict_graphs_from_subgraphs(
            subgraph_ids,
            list(map(int, labels_arr.tolist())),
            list(map(float, preds_arr.tolist())),
            combination_strategy="mean",
            subgraph_variances=test_aux["preds_var"].tolist() if hasattr(test_aux["preds_var"], "tolist") else list(test_aux["preds_var"]),
        )
        order = np.argsort(gids)
        graph_ids = [gids[i] for i in order]
        graph_labels = [int(glabs[i]) for i in order]
        graph_preds_mean = [float(gpreds[i]) for i in order]
    elif test_aux and "preds_weights" in test_aux:
        gids, glabs, gpreds = predict_graphs_from_subgraphs(
            subgraph_ids,
            list(map(int, labels_arr.tolist())),
            list(map(float, preds_arr.tolist())),
            combination_strategy="mean",
            subgraph_weights=test_aux["preds_weights"].tolist() if hasattr(test_aux["preds_weights"], "tolist") else list(test_aux["preds_weights"]),
        )
        order = np.argsort(gids)
        graph_ids = [gids[i] for i in order]
        graph_labels = [int(glabs[i]) for i in order]
        graph_preds_mean = [float(gpreds[i]) for i in order]
    else:
        combination_strategy = get_graph_combination_strategy(config)
        gids, glabs, gpreds = predict_graphs_from_subgraphs(
            subgraph_ids,
            list(map(int, labels_arr.tolist())),
            list(map(float, preds_arr.tolist())),
            combination_strategy=combination_strategy,
        )
        order = np.argsort(gids)
        graph_ids = [gids[i] for i in order]
        graph_labels = [int(glabs[i]) for i in order]
        graph_preds_mean = [float(gpreds[i]) for i in order]

    graph_preds_median = []
    graph_preds_max = []
    for gi in graph_ids:
        raw = preds_by_graph.get(str(gi), preds_by_graph.get(gi, []))
        if raw:
            graph_preds_median.append(float(np.median(raw)))
            graph_preds_max.append(float(np.max(raw)))
        else:
            idx = len(graph_preds_median)
            graph_preds_median.append(graph_preds_mean[idx])
            graph_preds_max.append(graph_preds_mean[idx])

    graph_auroc_mean = roc_auc_score(graph_labels, graph_preds_mean) if len(set(graph_labels)) > 1 else float("nan")
    graph_auroc_median = roc_auc_score(graph_labels, graph_preds_median) if len(set(graph_labels)) > 1 else float("nan")
    graph_auroc_max = roc_auc_score(graph_labels, graph_preds_max) if len(set(graph_labels)) > 1 else float("nan")

    return {
        "graph_ids": graph_ids,
        "graph_labels": graph_labels,
        "graph_preds_mean": graph_preds_mean,
        "graph_preds_median": graph_preds_median,
        "graph_preds_max": graph_preds_max,
        "graph_auroc_mean": graph_auroc_mean,
        "graph_auroc_median": graph_auroc_median,
        "graph_auroc_max": graph_auroc_max,
        "subgraph_auroc": subgraph_auroc,
    }
