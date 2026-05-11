#!/usr/bin/env python3
"""Plot mean ROC curves for all methods (baselines + SORBET) on one panel.
Uses experiment output dir: baselines/ for baseline pickles, repeat_*/perf/*/split_*.json for SORBET."""
from __future__ import annotations

import json
import os
import sys

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir and _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import pickle
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# Reuse averaging from combine_plots
from run_baselines_combine_plots import (
    average_curves,
    load_generic_baselines,
    load_augur_best_celltype,
)


def load_sorbet_curves(
    output_dirpath: str,
    display_names: dict[str, str] | None = None,
    include_only_dirs: set[str] | None = None,
) -> list[tuple[str, list, list, float]]:
    """Load SORBET perf JSONs and return list of (display_name, fpr, tpr, mean_auroc).
    If include_only_dirs is set, only load those perf subdir names (e.g. top2 fixed configs)."""
    curves_by_name = defaultdict(list)
    display = display_names or {}
    default_names = {
        "sorbet_set2set_baseline": "SORBET Set2Set",
        "sorbet_heuristic": "SORBET Heuristic",
        "sorbet_soft_labels": "SORBET Soft labels",
        "sorbet_uncertainty_head_heuristic_eval": "SORBET Rec1 (uncertainty+heuristic)",
        "sorbet_soft_labels_dispersion_eval": "SORBET Rec2 (soft+dispersion)",
        "pdcd1_variant_uncertainty_heuristic_fixed": "SORBET Uncertainty heuristic",
        "pdcd1_variant_soft_labels_fixed": "SORBET Soft labels",
    }
    for repeat in range(10):
        repeat_dir = os.path.join(output_dirpath, f"repeat_{repeat}", "perf")
        if not os.path.isdir(repeat_dir):
            continue
        for output_dirname in os.listdir(repeat_dir):
            if include_only_dirs is not None and output_dirname not in include_only_dirs:
                continue
            perf_dir = os.path.join(repeat_dir, output_dirname)
            if not os.path.isdir(perf_dir):
                continue
            for fname in sorted(os.listdir(perf_dir)):
                if not fname.startswith("split_") or not fname.endswith(".json"):
                    continue
                fpath = os.path.join(perf_dir, fname)
                try:
                    with open(fpath) as f:
                        data = json.load(f)
                except Exception:
                    continue
                if not isinstance(data, (list, tuple)) or len(data) < 1:
                    continue
                row = data[0]
                if not isinstance(row, (list, tuple)) or len(row) < 4:
                    continue
                _ids, graph_labels, graph_preds_mean, _auroc = row
                labels = list(graph_labels)
                preds = list(graph_preds_mean)
                if len(labels) and len(preds):
                    fpr, tpr, _ = roc_curve(labels, preds)
                    curves_by_name[output_dirname].append((fpr, tpr, roc_auc_score(labels, preds)))

    results = []
    for output_dirname, curve_list in curves_by_name.items():
        if not curve_list:
            continue
        curves_only = [(f, t) for f, t, _ in curve_list]
        aurocs = [a for _, _, a in curve_list]
        fpr, tpr = average_curves(curves_only)
        if fpr is not None and tpr is not None:
            name = display.get(output_dirname) or default_names.get(output_dirname, output_dirname)
            results.append((name, fpr, tpr, float(np.mean(aurocs))))
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Plot mean ROC curves for baselines + SORBET")
    parser.add_argument("output_dir", help="Experiment output dir (contains baselines/, repeat_*/perf/)")
    parser.add_argument("--plot_file", default=None, help="Output plot path (default: output_dir/roc_curves_all_methods.png)")
    parser.add_argument("--skip_sorbet", action="store_true", help="Only plot baselines")
    parser.add_argument("--cytocommunity_baselines_dir", default=None, help="If set, load CytoCommunity from this baselines dir (e.g. one-hot cell_types run) instead of output_dir/baselines")
    opts = parser.parse_args()

    output_dir = os.path.abspath(opts.output_dir)
    baselines_dir = os.path.join(output_dir, "baselines")
    cytocommunity_dir = os.path.abspath(opts.cytocommunity_baselines_dir) if opts.cytocommunity_baselines_dir else baselines_dir
    plot_path = opts.plot_file or os.path.join(output_dir, "roc_curves_all_methods.png")

    series = []

    # Baselines
    if os.path.isdir(baselines_dir):
        for name, load_weighted, method in [
            ("CITRUS", False, "citrus"),
            ("CytoCommunity", False, "cytocommunity"),
            ("Space-GM", False, "spacegm"),
            ("Augur", True, "augur"),
        ]:
            try:
                # Use separate dir for CytoCommunity when one-hot run is requested
                bdir = cytocommunity_dir if method == "cytocommunity" else baselines_dir
                fpr, tpr, mean_auroc = load_generic_baselines(bdir, method, load_weighted=load_weighted)
                if fpr is not None and tpr is not None and not np.isnan(mean_auroc):
                    series.append((name, fpr, tpr, mean_auroc))
                    print(f"{name}: {mean_auroc:.3f}")
            except Exception as e:
                print(f"Skip {name}: {e}")
    else:
        print("No baselines dir found")

    # SORBET
    if not opts.skip_sorbet:
        sorbet_series = load_sorbet_curves(output_dir)
        for name, fpr, tpr, mean_auroc in sorbet_series:
            series.append((name, fpr, tpr, mean_auroc))
            print(f"{name}: {mean_auroc:.3f}")

    if not series:
        print("No curves to plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, fpr, tpr, mean_auroc in series:
        ax.plot(fpr, tpr, label=f"{name} ({mean_auroc:.3f})", linewidth=1.5)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Mean ROC curves (averaged over splits)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight", dpi=150)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
