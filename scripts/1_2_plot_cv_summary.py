#!/usr/bin/env python3
"""Plot 5-fold CV summary and save summary JSON from cv_results.json written by 1_1_fit_model.py.
Usage:
  python scripts/1_2_plot_cv_summary.py
  python scripts/1_2_plot_cv_summary.py --folds_dir data/cosmx_processed/folds --out_dir outputs/cosmx_training
  python scripts/1_2_plot_cv_summary.py --log outputs/cosmx_training/training_*.log  # fallback when cv_results.json missing
"""
import os
import re
import json
import argparse
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_cv_results_from_log(log_path: str, n_folds: int = 5, n_repeats: int = 2, n_trials_per_fold: int = 5):
    """Parse training log for auroc lines. Builds synthetic cv_results (validation AUROC)."""
    with open(log_path) as f:
        text = f.read()
    repeat_blocks = re.split(r"--- Repeat \d+ ---", text)
    if len(repeat_blocks) < n_repeats + 1:
        aurocs = re.findall(r"\|\s*auroc\s+([0-9.]+)\s*\|", text)
        if not aurocs:
            aurocs = re.findall(r"auroc\s+([0-9.]+)", text)
        aurocs = [float(x) for x in aurocs]
        n_per_repeat = n_folds * n_trials_per_fold
        results_by_repeat = {}
        for r in range(n_repeats):
            start = r * n_per_repeat
            chunk = aurocs[start: start + n_per_repeat]
            if len(chunk) < n_per_repeat:
                chunk = aurocs[start: start + min(n_per_repeat, len(aurocs) - start)]
            fold_maxs = [max(chunk[i * n_trials_per_fold:(i + 1) * n_trials_per_fold]) for i in range(min(n_folds, len(chunk) // n_trials_per_fold))] if chunk else []
            results_by_repeat[f"repeat_{r}"] = [{"fold": i, "best_val_auroc": v, "test_auroc": v} for i, v in enumerate(fold_maxs)]
        return results_by_repeat
    results_by_repeat = {}
    for r in range(n_repeats):
        block = repeat_blocks[r + 1]
        fold_blocks = re.split(r"Number of trials\s+\d+", block)
        fold_maxs = []
        for fb in fold_blocks[1:n_folds + 1]:
            aurocs = re.findall(r"\|\s*auroc\s+([0-9.]+)\s*\|", fb)
            if not aurocs:
                aurocs = re.findall(r"auroc\s+([0-9.]+)", fb)
            vals = [float(x) for x in aurocs]
            if vals:
                fold_maxs.append(max(vals))
        if len(fold_maxs) < n_folds:
            all_auroc = re.findall(r"\|\s*auroc\s+([0-9.]+)\s*\|", block)
            if not all_auroc:
                all_auroc = re.findall(r"auroc\s+([0-9.]+)", block)
            all_auroc = [float(x) for x in all_auroc]
            fold_maxs = [max(all_auroc[i * n_trials_per_fold:(i + 1) * n_trials_per_fold]) for i in range(min(n_folds, len(all_auroc) // n_trials_per_fold))]
        results_by_repeat[f"repeat_{r}"] = [{"fold": i, "best_val_auroc": v, "test_auroc": v} for i, v in enumerate(fold_maxs)]
    return results_by_repeat


def load_cv_results(folds_dir: str):
    """Load cv_results.json from each repeat_* under folds_dir."""
    results_by_repeat = {}
    for path in sorted(glob.glob(os.path.join(folds_dir, "repeat_*"))):
        if not os.path.isdir(path):
            continue
        name = os.path.basename(path)
        fpath = os.path.join(path, "cv_results.json")
        if not os.path.isfile(fpath):
            continue
        with open(fpath) as f:
            results_by_repeat[name] = json.load(f)
    return results_by_repeat


def plot_cv_summary(results_by_repeat: dict, out_dir: str, from_log: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    repeats = sorted(results_by_repeat.keys())
    if not repeats:
        raise FileNotFoundError("No repeat data found.")

    all_test_aurocs = [f["test_auroc"] for rep in repeats for f in results_by_repeat[rep] if f["test_auroc"] >= 0]
    fig, ax = plt.subplots(figsize=(max(6, 2 * len(repeats)), 5))
    x_labels, x_pos, pos = [], [], 0
    for rep in repeats:
        folds = results_by_repeat[rep]
        for i, f in enumerate(folds):
            if f["test_auroc"] < 0:
                continue
            ax.bar(pos, f["test_auroc"], color="steelblue", edgecolor="black", linewidth=0.5)
            x_labels.append(f"R{rep.replace('repeat_', '')} F{i}")
            x_pos.append(pos)
            pos += 1
        pos += 0.5

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_ylabel("Test AUROC" if not from_log else "Best validation AUROC (from log)")
    ax.set_xlabel("Repeat (R) and Fold (F)")
    ax.set_ylim(0, 1.05)
    mean_auroc = np.mean(all_test_aurocs)
    ax.axhline(y=mean_auroc, color="red", linestyle="--", linewidth=1.5, label=f"Mean = {mean_auroc:.3f}")
    ax.legend()
    std_auroc = float(np.std(all_test_aurocs)) if len(all_test_aurocs) > 1 else 0.0
    title = f"5-fold CV test AUROC (mean ± std = {mean_auroc:.3f} ± {std_auroc:.3f}, n={len(all_test_aurocs)} folds)"
    if from_log:
        title = f"5-fold CV best validation AUROC from log (mean ± std = {mean_auroc:.3f} ± {std_auroc:.3f})"
    ax.set_title(title)
    fig.tight_layout()
    png_path = os.path.join(out_dir, "cv_summary.png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")
    return mean_auroc, std_auroc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds_dir", default="data/cosmx_processed/folds")
    parser.add_argument("--out_dir", default="outputs/cosmx_training")
    parser.add_argument("--log", default=None, help="Parse this log when cv_results.json missing")
    opts = parser.parse_args()
    opts.folds_dir = os.path.abspath(opts.folds_dir) if os.path.isabs(opts.folds_dir) else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", opts.folds_dir))
    opts.out_dir = os.path.abspath(opts.out_dir) if os.path.isabs(opts.out_dir) else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", opts.out_dir))

    results_by_repeat = load_cv_results(opts.folds_dir)
    from_log = False
    if not results_by_repeat and opts.log:
        log_paths = sorted(glob.glob(opts.log))
        if not log_paths:
            log_paths = [opts.log] if os.path.isfile(opts.log) else []
        if log_paths:
            log_path = log_paths[-1]
            print("No cv_results.json found; parsing training log:", log_path)
            results_by_repeat = load_cv_results_from_log(log_path)
            from_log = True
    if not results_by_repeat:
        print("No cv_results.json found under", opts.folds_dir)
        print("Run 1_1_fit_model.py for both repeats (all folds), then run this script again.")
        return 1

    mean_auroc, std_auroc = plot_cv_summary(results_by_repeat, opts.out_dir, from_log=from_log)
    all_test = [f["test_auroc"] for rep, folds in results_by_repeat.items() for f in folds if f["test_auroc"] >= 0]
    summary = {
        "mean_test_auroc": mean_auroc,
        "std_test_auroc": std_auroc,
        "n_folds": len(all_test),
        "per_repeat": {rep: [f["test_auroc"] for f in folds if f["test_auroc"] >= 0] for rep, folds in results_by_repeat.items()},
    }
    summary_path = os.path.join(opts.out_dir, "cv_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {summary_path}")
    return 0


if __name__ == "__main__":
    exit(main())
