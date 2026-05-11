#!/usr/bin/env python3
"""Report mean AUC for baselines + SORBET top2 (and optionally plot ROC).

Usage (from repo root, after run_sorbet_top2_on_baselines_splits.py has finished):
  python scripts/report_baselines_and_sorbet_auc.py outputs/baselines_vs_sorbet
  python scripts/report_baselines_and_sorbet_auc.py outputs/baselines_vs_sorbet --plot_file outputs/baselines_vs_sorbet/roc_with_top2.png
"""
import os
import sys
import argparse

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import pickle
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from run_baselines_combine_plots import load_generic_baselines, average_curves
from plot_baselines_vs_sorbet_roc import load_sorbet_curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dir", help="Experiment dir (contains baselines/, repeat_*/perf/)")
    ap.add_argument("--plot_file", default=None, help="If set, save mean ROC plot here")
    ap.add_argument("--top2_only", action="store_true", help="Only include SORBET top2 (uncertainty_heuristic_fixed, soft_labels_fixed) in SORBET series")
    ap.add_argument("--cytocommunity_baselines_dir", default=None, help="If set, load CytoCommunity from this baselines dir (e.g. one-hot cell_types run) instead of output_dir/baselines")
    opts = ap.parse_args()

    SORBET_TOP2_DIRS = {"pdcd1_variant_uncertainty_heuristic_fixed", "pdcd1_variant_soft_labels_fixed"}

    output_dir = os.path.abspath(opts.output_dir)
    baselines_dir = os.path.join(output_dir, "baselines")
    cytocommunity_dir = os.path.abspath(opts.cytocommunity_baselines_dir) if opts.cytocommunity_baselines_dir else baselines_dir

    rows = []

    # Baselines
    for name, load_weighted, method in [
        ("Augur", True, "augur"),
        ("CITRUS", False, "citrus"),
        ("CytoCommunity", False, "cytocommunity"),
        ("Space-GM", False, "spacegm"),
    ]:
        try:
            bdir = cytocommunity_dir if method == "cytocommunity" else baselines_dir
            fpr, tpr, mean_auroc = load_generic_baselines(bdir, method, load_weighted=load_weighted)
            if not np.isnan(mean_auroc):
                rows.append((name, mean_auroc, "baseline"))
        except Exception as e:
            rows.append((name, float("nan"), f"error: {e}"))

    # SORBET (all perf dirs, or only top2 if --top2_only)
    sorbet_series = load_sorbet_curves(
        output_dir,
        include_only_dirs=SORBET_TOP2_DIRS if opts.top2_only else None,
    )
    for name, fpr, tpr, mean_auroc in sorbet_series:
        rows.append((name, mean_auroc, "SORBET"))

    # Print table
    print("Method                          | Mean AUC")
    print("-" * 45)
    for name, auc, _ in rows:
        if np.isnan(auc):
            print(f"{name:32} | (no data)")
        else:
            print(f"{name:32} | {auc:.4f}")

    if opts.plot_file:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        for name, auc, kind in rows:
            if np.isnan(auc):
                continue
            if kind == "baseline":
                load_weighted = name == "Augur"
                method = {"Augur": "augur", "CITRUS": "citrus", "CytoCommunity": "cytocommunity", "Space-GM": "spacegm"}[name]
                bdir = cytocommunity_dir if method == "cytocommunity" else baselines_dir
                fpr, tpr, _ = load_generic_baselines(bdir, method, load_weighted=load_weighted)
            else:
                match = [s for s in sorbet_series if s[0] == name]
                if not match:
                    continue
                _, fpr, tpr, _ = match[0]
            if fpr is not None and tpr is not None:
                ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})", linewidth=1.5)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("Mean ROC curves (same splits: baselines + SORBET top2)")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        fig.savefig(opts.plot_file, bbox_inches="tight", dpi=150)
        print(f"Saved {opts.plot_file}")


if __name__ == "__main__":
    main()
