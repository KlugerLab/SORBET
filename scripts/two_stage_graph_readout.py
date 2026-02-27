#!/usr/bin/env python3
"""
Two-stage graph-level prediction: stage 1 = existing GNN (subgraph predictions);
stage 2 = classic ML on summary statistics of subgraph predictions per graph.

Use when subgraph-level diversity is high (mean is not ideal). Fits well with
limited samples (~40 graphs): shallow, interpretable models.

Usage (from repo root):
  PYTHONPATH=. python scripts/two_stage_graph_readout.py --perf_dir outputs/cosmx_training/repeat_0/perf/base_run
  PYTHONPATH=. python scripts/two_stage_graph_readout.py --perf_dir outputs/cosmx_training/repeat_0/perf/base_run --models lr rf
"""
import os
import sys
import json
import argparse
from collections import defaultdict
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

# Optional: XGBoost if installed
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


FEATURE_NAMES = [
    "mean", "std", "min", "max", "median", "q25", "q75",
    "n_subgraphs", "frac_above_05",
]


def subgraph_preds_to_features(preds: list) -> np.ndarray:
    """One fixed-size vector per graph from list of subgraph predictions."""
    p = np.asarray(preds, dtype=float)
    if len(p) == 0:
        return np.full(len(FEATURE_NAMES), np.nan)
    return np.array([
        np.mean(p),
        np.std(p) if len(p) > 1 else 0.0,
        np.min(p),
        np.max(p),
        np.median(p),
        np.percentile(p, 25),
        np.percentile(p, 75),
        float(len(p)),
        np.mean(p > 0.5),
    ])


def load_perf_and_build_table(perf_dir: str):
    """Load all split_*.json; build (graph_id, split_idx, label, list of subgraph preds)."""
    records = []
    for fname in sorted(os.listdir(perf_dir)):
        if not (fname.startswith("split_") and fname.endswith(".json")) or "_best_config" in fname:
            continue
        with open(os.path.join(perf_dir, fname)) as f:
            data = json.load(f)
        split_idx = int(fname.replace("split_", "").replace(".json", ""))
        graph_ids = data[0][0]
        graph_labels = data[0][1]
        subgraph_ids = data[1][0] if len(data) > 1 else []
        subgraph_preds = data[1][2] if len(data) > 1 else []
        per_graph = defaultdict(list)
        for sg_id, pred in zip(subgraph_ids, subgraph_preds):
            gid = sg_id.split("_sg_")[0]
            per_graph[gid].append(float(pred))
        for gid, label in zip(graph_ids, graph_labels):
            records.append({
                "graph_id": gid,
                "split": split_idx,
                "label": int(label),
                "subgraph_preds": per_graph.get(gid, []),
            })
    return records


def build_X_y(records):
    """Features and labels; replace any nan with 0 (e.g. no subgraphs)."""
    X = np.array([subgraph_preds_to_features(r["subgraph_preds"]) for r in records])
    y = np.array([r["label"] for r in records])
    np.nan_to_num(X, copy=False, nan=0.0)
    return X, y


def _combination_auroc(records, test_idx, combine_fn):
    """Graph-level AUROC using combine_fn (e.g. np.mean, np.median, np.max) over subgraph preds."""
    y_true = np.array([records[i]["label"] for i in test_idx])
    y_score = np.array([
        combine_fn(np.array(records[i]["subgraph_preds"])) if records[i]["subgraph_preds"] else 0.5
        for i in test_idx
    ])
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return roc_auc_score(y_true, y_score)


def baseline_auroc(records, test_idx):
    """Graph-level AUROC using mean of subgraph preds (no stage-2)."""
    return _combination_auroc(records, test_idx, np.mean)


def run_stage2_knn_and_save(perf_dir: str) -> dict:
    """Train KNeighbors per split (leave-one-split-out), save models and summary. Called from pipeline."""
    records = load_perf_and_build_table(perf_dir)
    if not records:
        return {}
    split_to_idx = defaultdict(list)
    for i, r in enumerate(records):
        split_to_idx[r["split"]].append(i)
    splits = sorted(split_to_idx.keys())
    if len(splits) < 2:
        print("Stage-2 KNeighbors skipped: need at least 2 splits for leave-one-split-out.")
        return {}
    X, y = build_X_y(records)
    clf = KNeighborsClassifier(n_neighbors=5, weights="distance")
    aurocs = []
    stage2_models_dir = os.path.join(perf_dir, "stage2_models")
    os.makedirs(stage2_models_dir, exist_ok=True)
    import pickle
    for test_split in splits:
        train_idx = [i for s in splits if s != test_split for i in split_to_idx[s]]
        test_idx = split_to_idx[test_split]
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        if len(np.unique(y_tr)) < 2:
            aurocs.append(float("nan"))
            continue
        clf.fit(X_tr_s, y_tr)
        proba = clf.predict_proba(X_te_s)[:, 1]
        aurocs.append(roc_auc_score(y_te, proba) if len(np.unique(y_te)) >= 2 else float("nan"))
        with open(os.path.join(stage2_models_dir, f"split_{test_split}.pkl"), "wb") as f:
            pickle.dump({"scaler": scaler, "clf": clf}, f)
    aurocs = np.array(aurocs)
    summary = {"per_split_auroc": [float(a) for a in aurocs], "mean_auroc": float(np.nanmean(aurocs)), "std_auroc": float(np.nanstd(aurocs))}
    with open(os.path.join(perf_dir, "stage2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Stage-2 (KNeighbors) AUROC per split: {[round(a, 4) for a in aurocs]}  mean ± std = {summary['mean_auroc']:.4f} ± {summary['std_auroc']:.4f}")
    print(f"Stage-2 models saved to: {stage2_models_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Two-stage graph readout: classic ML on subgraph-pred summaries")
    ap.add_argument("--perf_dir", default=None, help="Perf dir (default: outputs/cosmx_training/repeat_0/perf/base_run)")
    ap.add_argument("--models", default="lr,rf,knn,svc,xgb", help="Comma-separated: lr,rf,knn,svc,xgb (xgb if installed)")
    ap.add_argument("--cv", action="store_true", help="Also run 5-fold CV within train (for stability)")
    opts = ap.parse_args()
    perf_dir = opts.perf_dir or os.path.join(ROOT, "outputs", "cosmx_training", "repeat_0", "perf", "base_run")
    if not os.path.isdir(perf_dir):
        print(f"Perf dir not found: {perf_dir}")
        return

    records = load_perf_and_build_table(perf_dir)
    if not records:
        print("No split_*.json found.")
        return
    n_graphs = len(records)
    # Group by split for leave-one-split-out
    split_to_idx = defaultdict(list)
    for i, r in enumerate(records):
        split_to_idx[r["split"]].append(i)
    splits = sorted(split_to_idx.keys())
    X, y = build_X_y(records)

    # Baselines: mean, median, max of subgraph preds
    for name, fn in [("mean", np.mean), ("median", np.median), ("max", np.max)]:
        aurocs = [_combination_auroc(records, split_to_idx[test_split], fn) for test_split in splits]
        print(f"Baseline ({name} of subgraph preds) AUROC per split: {[round(a, 4) for a in aurocs]}  mean = {np.nanmean(aurocs):.4f}")
    print()

    # Stage-2 models (shallow / low capacity for small n)
    model_names = [m.strip().lower() for m in opts.models.split(",")]
    models = []
    if "lr" in model_names:
        models.append(("LogisticRegression", LogisticRegression(max_iter=500, C=0.5, class_weight="balanced")))
    if "rf" in model_names:
        models.append(("RandomForest", RandomForestClassifier(n_estimators=50, max_depth=3, min_samples_leaf=2, class_weight="balanced")))
    if "knn" in model_names:
        models.append(("KNeighbors", KNeighborsClassifier(n_neighbors=5, weights="distance")))
    if "svc" in model_names:
        models.append(("LinearSVC", SVC(kernel="linear", C=0.1, probability=True, class_weight="balanced")))
    if "xgb" in model_names and _HAS_XGB:
        models.append(("XGBoost", XGBClassifier(max_depth=2, n_estimators=30, reg_alpha=0.5)))
    elif "xgb" in model_names:
        print("Skip XGBoost (not installed).")

    print("Stage-2 (classic ML on subgraph-pred summaries): leave-one-split-out AUROC")
    print("Features: " + ", ".join(FEATURE_NAMES))
    for name, clf in models:
        aurocs = []
        for test_split in splits:
            train_idx = [i for s in splits if s != test_split for i in split_to_idx[s]]
            test_idx = split_to_idx[test_split]
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te, y_te = X[test_idx], y[test_idx]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)
            if len(np.unique(y_tr)) < 2:
                aurocs.append(float("nan"))
                continue
            clf.fit(X_tr_s, y_tr)
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X_te_s)[:, 1]
            else:
                proba = clf.decision_function(X_te_s)
            if len(np.unique(y_te)) < 2:
                aurocs.append(float("nan"))
            else:
                aurocs.append(roc_auc_score(y_te, proba))
        print(f"  {name}: {[round(a, 4) for a in aurocs]}  mean = {np.nanmean(aurocs):.4f}")
    print("\nDone. Compare stage-2 mean AUROC to baseline to see if learned combination helps.")


if __name__ == "__main__":
    main()
