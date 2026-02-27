#!/usr/bin/env python3
"""
Extra tests on fail cases: failure type, subgraph agreement, graph size, pred distribution.

Uses spanorm (master) perf + graph features. Run from repo root:
  PYTHONPATH=. python scripts/run_fail_case_extra_tests.py
  PYTHONPATH=. python scripts/run_fail_case_extra_tests.py --perf_dir outputs/cosmx_training/repeat_0/perf/master_experiment/spanorm --out docs/FAIL_CASE_EXTRA_TESTS.md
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
SCRIPTS = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from run_fail_case_analysis import get_fail_cases


def load_perf_skip_config(perf_dir: str):
    records = []
    for fname in sorted(os.listdir(perf_dir)):
        if not fname.startswith("split_") or not fname.endswith(".json") or "_best_config" in fname:
            continue
        with open(os.path.join(perf_dir, fname)) as f:
            data = json.load(f)
        records.append({
            "split": int(fname.replace("split_", "").replace(".json", "")),
            "graph_ids": data[0][0],
            "graph_labels": data[0][1],
            "graph_preds": data[0][2],
            "subgraph_ids": data[1][0] if len(data) > 1 else [],
            "subgraph_preds": data[1][2] if len(data) > 1 else [],
        })
    return records


def frac_subgraphs_correct_per_graph(perf_records):
    """For each (graph_id, split) get fraction of subgraphs with pred in correct direction vs label."""
    out = {}
    for r in perf_records:
        labels = np.array(r["graph_labels"])
        gids = r["graph_ids"]
        for i, gid in enumerate(gids):
            label = int(labels[i])
            key = (gid, r["split"])
            preds = []
            for sg_id, pred in zip(r.get("subgraph_ids", []), r.get("subgraph_preds", [])):
                if sg_id.split("_sg_")[0] == gid:
                    preds.append(float(pred))
            if not preds:
                continue
            preds = np.array(preds)
            if label == 1:
                correct = (preds > 0.5).sum()
            else:
                correct = (preds < 0.5).sum()
            out[key] = correct / len(preds)
    return out


def load_graph_features(graphs_dir: str, graph_ids: set) -> pd.DataFrame:
    import SORBET.data_handling as data_handling
    rows = []
    for gid in sorted(graph_ids):
        fpath = os.path.join(graphs_dir, gid + ".h5py")
        if not os.path.isfile(fpath):
            continue
        try:
            g = data_handling.load_omicsgraph(fpath)
            n_nodes = g.graph.number_of_nodes()
            n_edges = g.graph.number_of_edges()
            rows.append({"graph_id": gid, "n_nodes": n_nodes, "n_edges": n_edges})
        except Exception:
            continue
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perf_dir", default="outputs/cosmx_training/repeat_0/perf/master_experiment/spanorm")
    parser.add_argument("--graphs_dir", default="data/CosMx/graphs")
    parser.add_argument("--out", default=None)
    opts = parser.parse_args()
    perf_dir = os.path.join(REPO_ROOT, opts.perf_dir)
    graphs_dir = os.path.join(REPO_ROOT, opts.graphs_dir)

    if not os.path.isdir(perf_dir):
        print(f"Perf dir not found: {perf_dir}")
        return
    perf_records = load_perf_skip_config(perf_dir)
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

    # Subgraph agreement
    sg_correct = frac_subgraphs_correct_per_graph(perf_records)
    df["sg_frac_correct"] = df.apply(lambda r: sg_correct.get((r["graph_id"], r["split"]), np.nan), axis=1)

    # Graph size
    graph_ids = set(df["graph_id"])
    if os.path.isdir(graphs_dir):
        gf = load_graph_features(graphs_dir, graph_ids)
        if not gf.empty:
            df = df.merge(gf, on="graph_id", how="left")

    fail_df = df[df["fail"]]
    ok_df = df[~df["fail"]]

    lines = [
        "# Extra tests on fail cases (spanorm master run)",
        "",
        "---",
        "## 1. Failure type (among failers)",
        "",
    ]
    n_fail = len(fail_df)
    n_mis = fail_df["misclassified"].sum()
    n_low = fail_df["low_confidence"].sum()
    n_both = ((fail_df["misclassified"]) & (fail_df["low_confidence"])).sum()
    lines.append(f"- **Misclassified** (pred wrong side of 0.5): {n_mis} / {n_fail}")
    lines.append(f"- **Low confidence** (0.4 ≤ pred ≤ 0.6): {n_low} / {n_fail}")
    lines.append(f"- **Both**: {n_both}")
    lines.append(f"- **Mean pred among failers**: {fail_df['pred'].mean():.4f} (std {fail_df['pred'].std():.4f})")
    lines.append(f"- **Mean pred among OK**: {ok_df['pred'].mean():.4f}")
    lines.extend(["", "---", "## 2. Subgraph agreement", ""])
    lines.append("Fraction of subgraphs per graph with prediction in the correct direction (pred > 0.5 for label 1, pred < 0.5 for label 0).")
    lines.append("")
    if df["sg_frac_correct"].notna().any():
        fail_sg = fail_df["sg_frac_correct"].dropna()
        ok_sg = ok_df["sg_frac_correct"].dropna()
        lines.append(f"- **Failers**: mean frac_correct = {fail_sg.mean():.4f} (n={len(fail_sg)})")
        lines.append(f"- **OK**: mean frac_correct = {ok_sg.mean():.4f} (n={len(ok_sg)})")
        lines.append(f"- **Interpretation**: Lower frac_correct for failers → subgraphs disagree more; supports attention or learned aggregation.")
    else:
        lines.append("(No subgraph-level preds in perf.)")
    lines.extend(["", "---", "## 3. Graph size (n_nodes, n_edges)", ""])
    if "n_nodes" in df.columns and df["n_nodes"].notna().any():
        lines.append(f"- **Failers**: mean n_nodes = {fail_df['n_nodes'].mean():1.0f}, mean n_edges = {fail_df['n_edges'].mean():1.0f}")
        lines.append(f"- **OK**: mean n_nodes = {ok_df['n_nodes'].mean():1.0f}, mean n_edges = {ok_df['n_edges'].mean():1.0f}")
        lines.append("")
        if fail_df["n_nodes"].mean() < ok_df["n_nodes"].mean() * 0.9:
            lines.append("→ Failers tend to have **smaller** graphs; consider minimum cell-count filter or different pooling.")
        elif fail_df["n_nodes"].mean() > ok_df["n_nodes"].mean() * 1.1:
            lines.append("→ Failers tend to have **larger** graphs; may be noisier or more heterogeneous.")
        else:
            lines.append("→ No strong size difference between fail and OK.")
    else:
        lines.append("(Graph features not loaded.)")
    lines.extend(["", "---", "## 4. Prediction distribution (failers)", ""])
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    hist, _ = np.histogram(fail_df["pred"], bins=bins)
    lines.append("| pred bin | count |")
    lines.append("|----------|-------|")
    for i in range(len(bins) - 1):
        lines.append(f"| [{bins[i]:.1f}, {bins[i+1]:.1f}) | {hist[i]} |")
    lines.append("")
    in_mid = ((fail_df["pred"] >= 0.4) & (fail_df["pred"] <= 0.6)).sum()
    lines.append(f"- Failers in [0.4, 0.6] (uncertain): {in_mid} / {n_fail} → {'Mostly uncertain' if in_mid > n_fail / 2 else 'Many confidently wrong'}.")
    lines.extend([
        "",
        "---",
        "## 5. Other worthwhile tests (not run here)",
        "",
        "- **Marker-level**: Graph-level mean expression per marker → Wilcoxon/t-test fail vs OK; top markers that differ could guide feature selection or QC.",
        "- **Clinical**: Link graph_id → patient (CPID) → BEST_RESPONSE; check if failers are borderline (e.g. SD) or mislabeled.",
        "- **Embeddings**: Extract GNN graph embeddings; plot fail vs OK in 2D; check if failers sit on class boundary or in OOD region.",
        "- **Leave-one-FOV-out**: Retrain excluding one failing FOV; see if that FOV’s test AUROC improves (suggests outlier or label issue).",
        "- **Aggregation readout**: Compare mean vs max vs median pred for failers; if max is correct but mean wrong → attention over subgraphs may help.",
    ])

    report = "\n".join(lines)
    print(report)
    if opts.out:
        out_path = os.path.join(REPO_ROOT, opts.out) if not os.path.isabs(opts.out) else opts.out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(report)
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
