#!/usr/bin/env python3
"""
Run fail-case analysis on baseline perf JSONs and print diagnostic recommendations.

Covers all testable methods from docs/PERFORMANCE_IMPROVEMENTS_SUMMARY.md:
  Part 1: Label smoothing, Edge features / GAT, Attention pooling
  Part 2: SpotClean, SpaNorm, SVG selection, Graph construction (k-NN/weights)
  Part 3: Denoising, Multi-scale, Batch integration

Usage (from repo root):
  PYTHONPATH=. python scripts/run_fail_case_analysis.py
  PYTHONPATH=. python scripts/run_fail_case_analysis.py --perf_dir outputs/cosmx_training/repeat_0/perf/base_run --graphs_dir data/CosMx/graphs
"""
import os
import sys
import json
import argparse
from collections import defaultdict
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_perf(perf_dir, split_idx=None):
    """Load split_*.json from perf_dir. If split_idx is set, only load that split index."""
    records = []
    for fname in sorted(os.listdir(perf_dir)):
        if not fname.startswith("split_") or not fname.endswith(".json") or "_best_config" in fname:
            continue
        idx = int(fname.replace("split_", "").replace(".json", ""))
        if split_idx is not None and idx != split_idx:
            continue
        with open(os.path.join(perf_dir, fname)) as f:
            data = json.load(f)
        records.append({
            "split": idx,
            "graph_ids": data[0][0],
            "graph_labels": data[0][1],
            "graph_preds": data[0][2],
            "graph_auroc": data[0][3],
            "subgraph_ids": data[1][0] if len(data) > 1 else [],
            "subgraph_preds": data[1][2] if len(data) > 1 else [],
        })
    return records


def subgraph_pred_var_and_count_per_graph(perf_records):
    """Build graph_id -> (variance of subgraph preds, n_subgraphs) from perf."""
    graph_to_preds = defaultdict(list)
    for r in perf_records:
        for sg_id, pred in zip(r.get("subgraph_ids", []), r.get("subgraph_preds", [])):
            gid = sg_id.split("_sg_")[0]
            graph_to_preds[gid].append(pred)
    out = {}
    for gid, preds in graph_to_preds.items():
        if len(preds) > 0:
            out[gid] = (float(np.var(preds)), len(preds))
    return out


def get_fail_cases(record, threshold_low=0.4, threshold_high=0.6):
    labels = np.array(record["graph_labels"])
    preds = np.array(record["graph_preds"])
    pred_class = (preds >= 0.5).astype(int)
    misclassified = pred_class != labels
    low_confidence = (preds >= threshold_low) & (preds <= threshold_high)
    return {
        "graph_ids": record["graph_ids"],
        "labels": labels,
        "preds": preds,
        "misclassified": misclassified,
        "low_confidence": low_confidence,
        "fail": misclassified | low_confidence,
    }


def run_diagnostics(df):
    if df.empty or "fail" not in df.columns:
        return {}
    rec = {}
    # Part 2: Preprocessing
    if "mean_total_count" in df.columns:
        rec["SpotClean"] = {
            "fail_mean_count": df.loc[df["fail"], "mean_total_count"].mean(),
            "ok_mean_count": df.loc[~df["fail"], "mean_total_count"].mean(),
            "recommend": df.loc[df["fail"], "mean_total_count"].mean() < df.loc[~df["fail"], "mean_total_count"].mean(),
        }
    if "frac_zeros" in df.columns:
        rec["Denoising"] = {
            "fail_frac_zeros": df.loc[df["fail"], "frac_zeros"].mean(),
            "ok_frac_zeros": df.loc[~df["fail"], "frac_zeros"].mean(),
            "recommend": df.loc[df["fail"], "frac_zeros"].mean() > df.loc[~df["fail"], "frac_zeros"].mean(),
        }
    if "spatial_like_var" in df.columns:
        rec["SpaNorm"] = {
            "fail_var": df.loc[df["fail"], "spatial_like_var"].mean(),
            "ok_var": df.loc[~df["fail"], "spatial_like_var"].mean(),
            "recommend": df.loc[df["fail"], "spatial_like_var"].mean() > df.loc[~df["fail"], "spatial_like_var"].mean(),
        }
    if "svg_heterogeneity" in df.columns:
        fail_svg = df.loc[df["fail"], "svg_heterogeneity"].mean()
        ok_svg = df.loc[~df["fail"], "svg_heterogeneity"].mean()
        rec["SVG_selection"] = {
            "fail_svg_heterogeneity": fail_svg,
            "ok_svg_heterogeneity": ok_svg,
            "recommend": abs(fail_svg - ok_svg) / (ok_svg + 1e-8) > 0.15,
        }
    # Part 1: GNN & training
    if "label" in df.columns:
        by_label = df.groupby("label")["fail"].agg(["mean", "count"])
        rec["Label_smoothing"] = {"fail_rate_by_class": by_label.to_dict(), "recommend": by_label["mean"].std() > 0.1}
    if "subgraph_pred_var" in df.columns:
        fail_var = df.loc[df["fail"], "subgraph_pred_var"].mean()
        ok_var = df.loc[~df["fail"], "subgraph_pred_var"].mean()
        rec["Attention_pooling"] = {
            "fail_subgraph_pred_var": fail_var,
            "ok_subgraph_pred_var": ok_var,
            "recommend": fail_var > ok_var,
        }
    if "degree_std" in df.columns:
        fail_ds = df.loc[df["fail"], "degree_std"].mean()
        ok_ds = df.loc[~df["fail"], "degree_std"].mean()
        rec["Edge_features_or_GAT"] = {
            "fail_degree_std": fail_ds,
            "ok_degree_std": ok_ds,
            "recommend": fail_ds > ok_ds,
        }
    if "density" in df.columns:
        fail_den = df.loc[df["fail"], "density"].mean()
        ok_den = df.loc[~df["fail"], "density"].mean()
        rec["Graph_construction"] = {
            "fail_density": fail_den,
            "ok_density": ok_den,
            "recommend": abs(fail_den - ok_den) / (ok_den + 1e-8) > 0.1,
        }
    # Part 3: Augmentation / scale
    if "n_subgraphs" in df.columns:
        fail_n = df.loc[df["fail"], "n_subgraphs"].mean()
        ok_n = df.loc[~df["fail"], "n_subgraphs"].mean()
        rec["Multi_scale"] = {
            "fail_n_subgraphs": fail_n,
            "ok_n_subgraphs": ok_n,
            "recommend": abs(fail_n - ok_n) > 1.5,
        }
    if "batch" in df.columns and df["batch"].notna().any():
        by_batch = df.groupby("batch")["fail"].agg(["mean", "count"])
        rec["Batch_integration"] = {
            "fail_rate_by_batch": by_batch["mean"].to_dict(),
            "count_by_batch": by_batch["count"].to_dict(),
            "recommend": by_batch["mean"].std() > 0.15,
        }
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perf_dir", default=None, help="Perf dir (default: outputs/cosmx_training/repeat_0/perf/base_run)")
    parser.add_argument("--graphs_dir", default=None, help="Graphs dir for features (optional)")
    parser.add_argument("--split_idx", type=int, default=None, help="Only analyze this split index (e.g. 3 for split_3.json)")
    opts = parser.parse_args()
    perf_dir = opts.perf_dir or os.path.join(REPO_ROOT, "outputs", "cosmx_training", "repeat_0", "perf", "base_run")
    graphs_dir = opts.graphs_dir or os.path.join(REPO_ROOT, "data", "CosMx", "graphs")

    if not os.path.isdir(perf_dir):
        print(f"Perf dir not found: {perf_dir}")
        return
    perf_records = load_perf(perf_dir, split_idx=opts.split_idx)
    if not perf_records:
        print("No split_*.json found.")
        return

    rows = []
    for r in perf_records:
        fc = get_fail_cases(r)
        for i, gid in enumerate(fc["graph_ids"]):
            rows.append({
                "graph_id": gid,
                "split": r["split"],
                "label": int(fc["labels"][i]),
                "pred": float(fc["preds"][i]),
                "misclassified": bool(fc["misclassified"][i]),
                "low_confidence": bool(fc["low_confidence"][i]),
                "fail": bool(fc["fail"][i]),
            })
    df = pd.DataFrame(rows)

    n_fail = df["fail"].sum()
    n_ok = (~df["fail"]).sum()
    n_mis = df["misclassified"].sum()
    print(f"Test graphs: {len(df)}  (fail: {n_fail}, OK: {n_ok}, misclassified: {n_mis})")
    print(f"Per-split AUROC: {[r['graph_auroc'] for r in perf_records]}")

    # Batch from graph_id (e.g. run_5612_fov_12 -> run_5612)
    df["batch"] = df["graph_id"].str.extract(r"(run_\d+)_", expand=False)

    # Subgraph-level: pred variance and n_subgraphs (from perf)
    sg_stats = subgraph_pred_var_and_count_per_graph(perf_records)
    if sg_stats:
        df["subgraph_pred_var"] = df["graph_id"].map(lambda g: sg_stats.get(g, (np.nan, 0))[0])
        df["n_subgraphs"] = df["graph_id"].map(lambda g: sg_stats.get(g, (np.nan, 0))[1])

    # Optional: load graph features (counts, spatial, topology, SVG)
    if os.path.isdir(graphs_dir):
        import SORBET.data_handling as data_handling
        feature_rows = []
        for _, row in df.iterrows():
            gid = row["graph_id"]
            for ext in [".h5py", ".pt"]:
                fpath = os.path.join(graphs_dir, gid + ext)
                if os.path.isfile(fpath):
                    break
            else:
                continue
            try:
                g = data_handling.load_omicsgraph(fpath)
                keys = g.get_node_data_types()
                key = "mnn" if "mnn" in keys else ("to-range" if "to-range" in keys else (keys[0] if keys else None))
                if key is None:
                    continue
                _, X = g.get_node_data(key)
                total = np.sum(X, axis=1)
                marker_var = np.var(X, axis=0)
                spatial_like_var = float(np.mean(marker_var))
                svg_heterogeneity = float(np.var(marker_var))  # high when some genes very spatial, others not

                n_nodes = g.graph.number_of_nodes()
                n_edges = g.graph.number_of_edges()
                degrees = [g.graph.degree(v) for v in g.graph.nodes()]
                mean_degree = float(np.mean(degrees))
                degree_std = float(np.std(degrees))
                density = float(2 * n_edges / (n_nodes * (n_nodes - 1))) if n_nodes > 1 else 0.0

                feature_rows.append({
                    "graph_id": gid,
                    "split": row["split"],
                    "mean_total_count": float(np.mean(total)),
                    "cv_total_count": float(np.std(total) / (np.mean(total) + 1e-8)),
                    "frac_zeros": float(np.mean(X == 0)),
                    "spatial_like_var": spatial_like_var,
                    "svg_heterogeneity": svg_heterogeneity,
                    "n_nodes": n_nodes,
                    "mean_degree": mean_degree,
                    "degree_std": degree_std,
                    "density": density,
                })
            except Exception:
                continue
        if feature_rows:
            df_feat = pd.DataFrame(feature_rows)
            df = df.merge(df_feat, on=["graph_id", "split"], how="left")

    diagnostics = run_diagnostics(df)
    print("\n--- Diagnostic recommendations (docs/PERFORMANCE_IMPROVEMENTS_SUMMARY.md) ---")
    for name, d in diagnostics.items():
        rec = d.get("recommend", False)
        print(f"  {name}: RECOMMEND={rec}  {d}")
    print("\n--- Not testable with current data (need raw QC or embeddings) ---")
    print("  Stricter CosMx QC: needs negative-probe / count filters from raw pipeline.")
    print("  Contrastive pretraining: would need embeddings + OOD analysis.")
    print("\nNext: open notebooks/explore_fail_cases_and_improvement_tests.ipynb for full analysis and plots.")


if __name__ == "__main__":
    main()
