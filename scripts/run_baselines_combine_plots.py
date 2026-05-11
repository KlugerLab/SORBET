#!/usr/bin/env python3
"""Load baseline results and optionally plot averaged ROC curves for comparison."""
import argparse
import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def revert_to_roc_curves(fpr, tpr):
    dup_fpr, dup_tpr = list(), list()
    dup_fpr.append(0.0)
    dup_tpr.append(0.0)
    for fi, ti in zip(fpr, tpr):
        dup_fpr.append(fi)
        dup_tpr.append(dup_tpr[-1])
        dup_fpr.append(fi)
        dup_tpr.append(ti)
    return dup_fpr, dup_tpr


def average_curves(roc_curves, n_interp_points: int = 1001):
    """Average among multiple ROC curves. Returns (fpr, tpr) or (None, None) if no curves."""
    if not roc_curves:
        return None, None
    xs_ref = list(sorted(set.union(*(set(fpr) for fpr, _ in roc_curves))))
    interpolated_tprs = list()
    for fpr, tpr in roc_curves:
        vals_per_fpr = defaultdict(float)
        for fi, ti in zip(fpr, tpr):
            vals_per_fpr[fi] = max(vals_per_fpr[fi], ti)
        fpr_subset = sorted(vals_per_fpr)
        tpr_subset = [vals_per_fpr[fi] for fi in fpr_subset]
        tpr_interp = np.interp(xs_ref, fpr_subset, tpr_subset)
        interpolated_tprs.append(tpr_interp)
    interpolated_tprs = np.mean(np.vstack(interpolated_tprs), axis=0)
    fpr_ref, tpr_ref = revert_to_roc_curves(xs_ref, interpolated_tprs)
    return fpr_ref, tpr_ref


def load_generic_baselines(input_dir: str, model_name: str, load_weighted: bool = False):
    """Load performance data from saved results. Works for CITRUS, CytoCommunity, Space-GM, and Augur (weighted)."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Baselines directory not found: {input_dir}")
    aurocs = list()
    curves = list()
    for result_dir in filter(lambda d: "repeat" in d, os.listdir(input_dir)):
        repeat_dirpath = os.path.join(input_dir, result_dir, model_name)
        if not os.path.isdir(repeat_dirpath):
            continue
        for result_file in filter(lambda f: "results.p" in f, os.listdir(repeat_dirpath)):
            result_fpath = os.path.join(repeat_dirpath, result_file)
            try:
                with open(result_fpath, "rb") as f:
                    data = pickle.load(f)
            except Exception as e:
                print(f"Warning: could not load {result_fpath}: {e}")
                continue
            try:
                if load_weighted:
                    if not isinstance(data, dict) or "weighted" not in data:
                        print(f"Warning: {result_fpath} has no 'weighted' key, skipping")
                        continue
                    labels, preds, _, _ = data["weighted"]
                else:
                    labels, preds, _ = data
            except (TypeError, ValueError, KeyError) as e:
                print(f"Warning: unexpected format in {result_fpath}: {e}")
                continue
            aurocs.append(roc_auc_score(labels, preds))
            _fpr, _tpr, _ = roc_curve(labels, preds)
            curves.append((_fpr, _tpr))
    fpr, tpr = average_curves(curves)
    mean_auroc = float(np.mean(aurocs)) if aurocs else float("nan")
    return fpr, tpr, mean_auroc


def load_augur_best_celltype(input_dir: str, model_name: str = "augur"):
    """Load the best cell-type model (by cross-validation) for Augur."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Baselines directory not found: {input_dir}")
    aurocs = list()
    curves = list()
    for result_dir in filter(lambda d: "repeat" in d, os.listdir(input_dir)):
        repeat_dirpath = os.path.join(input_dir, result_dir, model_name)
        if not os.path.isdir(repeat_dirpath):
            continue
        for result_file in filter(lambda f: "results" in f, os.listdir(repeat_dirpath)):
            result_fpath = os.path.join(repeat_dirpath, result_file)
            try:
                with open(result_fpath, "rb") as f:
                    results = pickle.load(f)
            except Exception as e:
                print(f"Warning: could not load {result_fpath}: {e}")
                continue
            if not isinstance(results, dict) or "weighted" not in results:
                continue
            n_test = len(results["weighted"][2])
            candidates = [
                k for k in results.keys()
                if k != "weighted" and len(results[k][2]) == n_test
            ]
            if not candidates:
                continue
            best_cell_type = max(candidates, key=lambda x: results[x][-1])
            preds, labels, _, _ = results[best_cell_type]
            aurocs.append(roc_auc_score(labels, preds))
            _fpr, _tpr, _ = roc_curve(labels, preds)
            curves.append((_fpr, _tpr))
    fpr, tpr = average_curves(curves)
    mean_auroc = float(np.mean(aurocs)) if aurocs else float("nan")
    return fpr, tpr, mean_auroc


def main():
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("baselines_directory", type=str)
    parser.add_argument("--skip_augur", action="store_true", default=False)
    parser.add_argument("--skip_citrus", action="store_true", default=False)
    parser.add_argument("--skip_cytocommunity", action="store_true", default=False)
    parser.add_argument("--skip_spacegm", action="store_true", default=False)
    parser.add_argument("--plot_file", type=str, default=None)
    opts = parser.parse_args()

    if not os.path.isdir(opts.baselines_directory):
        print(f"Error: baselines directory not found: {opts.baselines_directory}", file=sys.stderr)
        sys.exit(1)

    results = list()

    try:
        if not opts.skip_citrus:
            fpr, tpr, mean_auroc = load_generic_baselines(opts.baselines_directory, "citrus")
            if fpr is not None and tpr is not None:
                results.append(("CITRUS", fpr, tpr, mean_auroc))
            print(f"CITRUS: {mean_auroc:.3f}")

        if not opts.skip_cytocommunity:
            fpr, tpr, mean_auroc = load_generic_baselines(
                opts.baselines_directory, "cytocommunity"
            )
            if fpr is not None and tpr is not None:
                results.append(("CytoCommunity", fpr, tpr, mean_auroc))
            print(f"CytoCommunity: {mean_auroc:.3f}")

        if not opts.skip_spacegm:
            fpr, tpr, mean_auroc = load_generic_baselines(
                opts.baselines_directory, "spacegm"
            )
            if fpr is not None and tpr is not None:
                results.append(("SPACE-GM", fpr, tpr, mean_auroc))
            print(f"Space-GM: {mean_auroc:.3f}")

        if not opts.skip_augur:
            fpr, tpr, mean_auroc = load_generic_baselines(
                opts.baselines_directory, "augur", load_weighted=True
            )
            if fpr is not None and tpr is not None:
                results.append(("Augur (Combined)", fpr, tpr, mean_auroc))
            print(f"Augur (Combined): {mean_auroc:.3f}")

            fpr, tpr, mean_auroc = load_augur_best_celltype(opts.baselines_directory)
            if fpr is not None and tpr is not None:
                results.append(("Augur (Cell-Type)", fpr, tpr, mean_auroc))
            print(f"Augur (Cell-Type): {mean_auroc:.3f}")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if opts.plot_file is not None and results:
        fig, ax = plt.subplots(figsize=(5, 5))
        for k, fpr, tpr, mauroc in results:
            ax.plot(fpr, tpr, label=f"{k}: {mauroc:.3f}")
        ax.plot([0, 1], [0, 1], "k--")
        ax.legend(loc="lower right")
        ax.grid()
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.set_yticks(np.linspace(0, 1, 11))
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        fig.savefig(
            opts.plot_file, bbox_inches="tight", transparent=False, dpi=360
        )
        print(f"Saved plot to {opts.plot_file}")


if __name__ == "__main__":
    main()
