#!/usr/bin/env python3
"""Aggregate AUROC from outputs/diff_hpo_vs_fixed: per (config, mode) over 10 repeats × 5 splits."""
import os
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT, "outputs", "diff_hpo_vs_fixed")
N_REPEATS = 10
N_SPLITS = 5


def graph_auroc_from_split_json(data):
    """Extract graph-level test AUROC from a split JSON. Format: [ [ids, labels, preds, auroc], ... ]."""
    if isinstance(data, list) and len(data) >= 1 and isinstance(data[0], (list, tuple)) and len(data[0]) >= 4:
        return float(data[0][3])
    return np.nan


def _perf_dir_for_config_mode(output_dir: str, config: str, mode: str, repeat: int) -> str:
    """Return path to repeat_R/perf/CONFIG_MODE; try both diff_* and differential_* naming."""
    base = os.path.join(output_dir, f"repeat_{repeat}", "perf", f"{config}_{mode}")
    if os.path.isdir(base):
        return base
    # Map to alternate naming for backward compatibility (differential_* on disk vs diff_* from script)
    alt = {
        "diff_subgraph_gnn_add": "differential_subgraph_gnn_add",
        "diff_set2set": "differential_set2set",
        "preprocessing_spanorm_differential": "differential_preprocessing_spanorm",
    }
    alt_base = os.path.join(output_dir, f"repeat_{repeat}", "perf", f"{alt.get(config, config)}_{mode}")
    return alt_base if os.path.isdir(alt_base) else base


def main():
    # config dirnames under perf/ (match run_diff_hpo_vs_fixed_experiment.py; analyzer also finds differential_*)
    configs = [
        "diff_subgraph_gnn_add",
        "diff_set2set",
        "preprocessing_spanorm_differential",
    ]
    modes = ["hpo", "fixed"]

    results = {}  # (config, mode) -> list of AUROCs (one per repeat, each repeat = mean over 5 splits)
    for config in configs:
        for mode in modes:
            key = (config, mode)
            results[key] = []
            for r in range(N_REPEATS):
                repeat_dir = _perf_dir_for_config_mode(OUTPUT_DIR, config, mode, r)
                if not os.path.isdir(repeat_dir):
                    results[key].append(np.nan)
                    continue
                aurocs = []
                for s in range(N_SPLITS):
                    path = os.path.join(repeat_dir, f"split_{s}.json")
                    if not os.path.isfile(path):
                        continue
                    try:
                        with open(path) as f:
                            data = json.load(f)
                        a = graph_auroc_from_split_json(data)
                        if not np.isnan(a):
                            aurocs.append(a)
                    except Exception:
                        pass
                if aurocs:
                    results[key].append(np.mean(aurocs))
                else:
                    results[key].append(np.nan)

    # Report
    print("Differential HPO vs fixed — graph-level test AUROC (mean over 5 splits per repeat, then over 10 repeats)\n")
    print(f"{'Config':<40} {'Mode':<6} {'Mean':<8} {'Std':<8} {'Min':<8} {'Max':<8}")
    print("-" * 80)
    for config in configs:
        for mode in modes:
            vals = results[(config, mode)]
            vals = [v for v in vals if not np.isnan(v)]
            if not vals:
                print(f"{config:<40} {mode:<6} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8}")
                continue
            mean, std = np.mean(vals), np.std(vals)
            print(f"{config:<40} {mode:<6} {mean:.4f}   {std:.4f}   {min(vals):.4f}   {max(vals):.4f}")

    print("\n--- HPO vs fixed (same config) ---")
    for config in configs:
        hpo_vals = [v for v in results.get((config, "hpo"), []) if not np.isnan(v)]
        fixed_vals = [v for v in results.get((config, "fixed"), []) if not np.isnan(v)]
        if hpo_vals and fixed_vals:
            hpo_m, fixed_m = np.mean(hpo_vals), np.mean(fixed_vals)
            diff = hpo_m - fixed_m
            print(f"  {config}: HPO {hpo_m:.4f} vs Fixed {fixed_m:.4f} (Δ = {diff:+.4f})")
        elif hpo_vals:
            print(f"  {config}: HPO {np.mean(hpo_vals):.4f} (no fixed)")
    return results


if __name__ == "__main__":
    main()
