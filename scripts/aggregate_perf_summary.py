#!/usr/bin/env python3
"""
Aggregate graph-level AUROC across methods and runs: mean, median, max, min (aggregation),
and Stage-2: KNN (from stage2_summary.json), LR and XGB (by running two_stage_graph_readout).
Writes a summary table and optionally runs Stage-2 LR/XGB for each perf dir.
"""
from __future__ import annotations

import os
import sys
import json
import re
import subprocess
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _auroc_min_from_split(data: list) -> float | None:
    """Compute graph-level AUROC using min of subgraph preds from split payload."""
    if len(data) < 2:
        return None
    subgraph_ids = data[1][0]
    labels = data[1][1]
    preds = data[1][2]
    per_graph = defaultdict(list)
    for sg_id, pred in zip(subgraph_ids, preds):
        gid = sg_id.split("_sg_")[0]
        per_graph[gid].append(float(pred))
    graph_ids = data[0][0]
    graph_labels = data[0][1]
    graph_preds_min = [np.min(per_graph[gid]) for gid in graph_ids]
    if len(set(graph_labels)) < 2:
        return float("nan")
    return float(roc_auc_score(graph_labels, graph_preds_min))


def aggregate_perf_dir(perf_dir: str) -> dict | None:
    """From a perf dir (split_*.json + stage2_summary.json), return dict with mean/median/max/min and stage2_knn."""
    if not os.path.isdir(perf_dir):
        return None
    aurocs_mean, aurocs_median, aurocs_max, aurocs_min = [], [], [], []
    for fname in sorted(os.listdir(perf_dir)):
        if not (fname.startswith("split_") and fname.endswith(".json")) or "_best_config" in fname:
            continue
        with open(os.path.join(perf_dir, fname)) as f:
            data = json.load(f)
        aurocs_mean.append(data[0][3])
        if len(data) > 2 and isinstance(data[2], dict) and "combination" in data[2]:
            aurocs_median.append(data[2]["combination"]["median"][1])
            aurocs_max.append(data[2]["combination"]["max"][1])
            if "min" in data[2]["combination"]:
                aurocs_min.append(data[2]["combination"]["min"][1])
            else:
                a = _auroc_min_from_split(data)
                if a is not None:
                    aurocs_min.append(a)
    if not aurocs_mean:
        return None
    aurocs_mean = np.array(aurocs_mean)
    aurocs_median = np.array(aurocs_median) if aurocs_median else aurocs_mean
    aurocs_max = np.array(aurocs_max) if aurocs_max else aurocs_mean
    aurocs_min = np.array(aurocs_min) if aurocs_min else aurocs_mean
    out = {
        "n_splits": len(aurocs_mean),
        "mean": float(np.nanmean(aurocs_mean)),
        "mean_std": float(np.nanstd(aurocs_mean)),
        "median": float(np.nanmean(aurocs_median)),
        "median_std": float(np.nanstd(aurocs_median)),
        "max": float(np.nanmean(aurocs_max)),
        "max_std": float(np.nanstd(aurocs_max)),
        "min": float(np.nanmean(aurocs_min)),
        "min_std": float(np.nanstd(aurocs_min)),
        "stage2_knn": None,
        "stage2_lr": None,
        "stage2_xgb": None,
    }
    stage2_path = os.path.join(perf_dir, "stage2_summary.json")
    if os.path.isfile(stage2_path):
        with open(stage2_path) as f:
            s2 = json.load(f)
        out["stage2_knn"] = s2.get("mean_auroc"), s2.get("std_auroc")
    return out


def run_stage2_lr_xgb(perf_dir: str) -> tuple[float | None, float | None]:
    """Run two_stage_graph_readout with lr,knn,xgb and parse mean AUROC for LR and XGB."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "two_stage_graph_readout.py"),
        "--perf_dir", perf_dir,
        "--models", "lr,knn,xgb",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, cwd=ROOT, env=env
        )
        out = result.stdout + result.stderr
    except Exception:
        return None, None
    lr_mean = xgb_mean = None
    for line in out.splitlines():
        if "LogisticRegression" in line or "  LR:" in line:
            m = re.search(r"mean\s*=\s*([\d.]+)", line)
            if m:
                lr_mean = float(m.group(1))
        if "XGBoost" in line or "  XGB" in line:
            m = re.search(r"mean\s*=\s*([\d.]+)", line)
            if m:
                xgb_mean = float(m.group(1))
        # Line format: "  LogisticRegression: [...]  mean = 0.xxxx"
        if line.strip().startswith("LogisticRegression") or (lr_mean is None and "mean =" in line and "Baseline" not in line and "Stage-2" not in line):
            m = re.search(r"mean\s*=\s*([\d.]+)", line)
            if m and lr_mean is None and "KNeighbors" not in line and "RandomForest" not in line and "LinearSVC" not in line:
                # First model in list is LR
                pass
    # Parse "  LogisticRegression: [...]  mean = 0.xx"
    for line in out.splitlines():
        if "  LogisticRegression:" in line:
            m = re.search(r"mean\s*=\s*([\d.]+)", line)
            if m:
                lr_mean = float(m.group(1))
        if "  XGBoost:" in line:
            m = re.search(r"mean\s*=\s*([\d.]+)", line)
            if m:
                xgb_mean = float(m.group(1))
    return lr_mean, xgb_mean


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Aggregate perf and optionally run Stage-2 LR/XGB")
    ap.add_argument("--perf_root", default=None, help="Perf root (default: outputs/cosmx_training/repeat_0/perf)")
    ap.add_argument("--run_stage2_lr_xgb", action="store_true", help="Run two_stage for LR and XGB per method")
    ap.add_argument("--out", default=None, help="Write summary markdown to this file")
    opts = ap.parse_args()
    perf_root = opts.perf_root or os.path.join(ROOT, "outputs", "cosmx_training", "repeat_0", "perf")
    if not os.path.isdir(perf_root):
        print(f"Perf root not found: {perf_root}")
        return

    # Collect (run_label, method, perf_dir)
    tasks = []
    # Master experiment (rerun): one folder per method
    master = os.path.join(perf_root, "master_experiment")
    if os.path.isdir(master):
        for name in sorted(os.listdir(master)):
            path = os.path.join(master, name)
            if os.path.isdir(path) and os.path.exists(os.path.join(path, "split_0.json")):
                tasks.append(("master_experiment (rerun)", name, path))
    # Previous run: graph_loss_experiments, by method and restart
    gle = os.path.join(perf_root, "graph_loss_experiments")
    if os.path.isdir(gle):
        for method in sorted(os.listdir(gle)):
            mpath = os.path.join(gle, method)
            if not os.path.isdir(mpath):
                continue
            restarts = [d for d in os.listdir(mpath) if os.path.isdir(os.path.join(mpath, d)) and d.startswith("restart_")]
            for r in sorted(restarts):
                path = os.path.join(mpath, r)
                if os.path.exists(os.path.join(path, "split_0.json")):
                    tasks.append(("graph_loss_experiments (previous)", f"{method}/{r}", path))

    rows = []
    for run_label, method, perf_dir in tasks:
        agg = aggregate_perf_dir(perf_dir)
        if agg is None:
            continue
        if opts.run_stage2_lr_xgb and agg["stage2_lr"] is None and agg["stage2_xgb"] is None:
            lr_mean, xgb_mean = run_stage2_lr_xgb(perf_dir)
            agg["stage2_lr"] = (lr_mean, None) if lr_mean is not None else None
            agg["stage2_xgb"] = (xgb_mean, None) if xgb_mean is not None else None
        rows.append((run_label, method, perf_dir, agg))

    # Build summary text
    lines = [
        "# Graph-level performance summary (rerun + previous run)",
        "",
        "Second-stage readouts: **mean**, **median**, **max**, **min** = simple aggregation of subgraph predictions per graph; **KNN** / **LR** / **XGB** = Stage-2 classic ML on summary features (from `two_stage_graph_readout.py`).",
        "",
    ]
    # Group by run then method (for previous run, average across restarts)
    by_run = defaultdict(list)
    for run_label, method, _perf_dir, agg in rows:
        by_run[run_label].append((method, agg))

    for run_label in ["master_experiment (rerun)", "graph_loss_experiments (previous)"]:
        if run_label not in by_run:
            continue
        items = by_run[run_label]
        if run_label == "graph_loss_experiments (previous)":
            # Average across restarts per method
            method_aggs = defaultdict(list)
            for method, agg in items:
                base_method = method.split("/")[0]
                method_aggs[base_method].append(agg)
            lines.append(f"## {run_label}")
            lines.append("")
            for method in sorted(method_aggs.keys()):
                aggs = method_aggs[method]
                n_splits = aggs[0]["n_splits"]
                mean_avg = np.nanmean([a["mean"] for a in aggs])
                mean_std = np.nanstd([a["mean"] for a in aggs])
                med_avg = np.nanmean([a["median"] for a in aggs])
                max_avg = np.nanmean([a["max"] for a in aggs])
                min_avg = np.nanmean([a["min"] for a in aggs])
                knn_vals = [a["stage2_knn"][0] for a in aggs if a["stage2_knn"]]
                knn_avg = np.nanmean(knn_vals) if knn_vals else None
                lr_vals = [a["stage2_lr"][0] for a in aggs if a.get("stage2_lr")]
                lr_avg = np.nanmean(lr_vals) if lr_vals else None
                xgb_vals = [a["stage2_xgb"][0] for a in aggs if a.get("stage2_xgb")]
                xgb_avg = np.nanmean(xgb_vals) if xgb_vals else None
                lines.append(f"### {method} (mean over {len(aggs)} restarts, {n_splits} splits each)")
                lines.append("")
                lines.append("| Readout | AUROC (mean ± std over restarts) |")
                lines.append("|---------|----------------------------------|")
                lines.append(f"| mean    | {mean_avg:.4f} ± {np.nanstd([a['mean'] for a in aggs]):.4f} |")
                lines.append(f"| median  | {med_avg:.4f} ± {np.nanstd([a['median'] for a in aggs]):.4f} |")
                lines.append(f"| max     | {max_avg:.4f} ± {np.nanstd([a['max'] for a in aggs]):.4f} |")
                lines.append(f"| min     | {min_avg:.4f} ± {np.nanstd([a['min'] for a in aggs]):.4f} |")
                lines.append(f"| KNN (Stage-2) | {knn_avg:.4f} |" if knn_avg is not None else "| KNN (Stage-2) | — |")
                lines.append(f"| LR (Stage-2)  | {lr_avg:.4f} |" if lr_avg is not None else "| LR (Stage-2)  | — |")
                lines.append(f"| XGB (Stage-2) | {xgb_avg:.4f} |" if xgb_avg is not None else "| XGB (Stage-2) | — |")
                lines.append("")
        else:
            lines.append(f"## {run_label}")
            lines.append("")
            for method, agg in sorted(items, key=lambda x: x[0]):
                lines.append(f"### {method}")
                lines.append("")
                lines.append("| Readout | AUROC (mean ± std over splits) |")
                lines.append("|---------|----------------------------------|")
                lines.append(f"| mean    | {agg['mean']:.4f} ± {agg['mean_std']:.4f} |")
                lines.append(f"| median  | {agg['median']:.4f} ± {agg['median_std']:.4f} |")
                lines.append(f"| max     | {agg['max']:.4f} ± {agg['max_std']:.4f} |")
                lines.append(f"| min     | {agg['min']:.4f} ± {agg['min_std']:.4f} |")
                k = agg["stage2_knn"]
                lines.append(f"| KNN (Stage-2) | {k[0]:.4f} ± {k[1]:.4f} |" if k else "| KNN (Stage-2) | — |")
                lr = agg.get("stage2_lr")
                lines.append(f"| LR (Stage-2)  | {lr[0]:.4f} |" if lr and lr[0] is not None else "| LR (Stage-2)  | — |")
                xgb = agg.get("stage2_xgb")
                lines.append(f"| XGB (Stage-2) | {xgb[0]:.4f} |" if xgb and xgb[0] is not None else "| XGB (Stage-2) | — |")
                lines.append("")

    summary = "\n".join(lines)
    print(summary)
    if opts.out:
        with open(opts.out, "w") as f:
            f.write(summary)
        print(f"Wrote {opts.out}")


if __name__ == "__main__":
    main()
