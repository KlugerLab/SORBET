#!/usr/bin/env python3
"""Aggregate SCVI embedding experiment: AUROC over repeats for fixed and HPO baselines."""
import os
import sys
import json
import argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def auroc_from_split_file(path: str) -> float | None:
    with open(path) as f:
        data = json.load(f)
    if not data or not isinstance(data[0], (list, tuple)) or len(data[0]) < 4:
        return None
    return float(data[0][3])


def aggregate_perf_dir(perf_dir: str) -> dict | None:
    """Per-split mean AUROCs and stage2 KNN if present."""
    if not os.path.isdir(perf_dir):
        return None
    aurocs = []
    for fname in sorted(os.listdir(perf_dir)):
        if not (fname.startswith("split_") and fname.endswith(".json")) or "_best_config" in fname:
            continue
        a = auroc_from_split_file(os.path.join(perf_dir, fname))
        if a is not None:
            aurocs.append(a)
    if not aurocs:
        return None
    aurocs = np.array(aurocs)
    out = {
        "n_splits": len(aurocs),
        "mean": float(np.nanmean(aurocs)),
        "std": float(np.nanstd(aurocs)),
        "per_split": aurocs.tolist(),
        "stage2_knn": None,
    }
    stage2_path = os.path.join(perf_dir, "stage2_summary.json")
    if os.path.isfile(stage2_path):
        with open(stage2_path) as f:
            s2 = json.load(f)
        out["stage2_knn"] = (s2.get("mean_auroc"), s2.get("std_auroc"))
    return out


def main():
    ap = argparse.ArgumentParser(description="Analyze SCVI embedding experiment results")
    ap.add_argument("--output_dir", default="outputs/scvi_embedding_experiment", help="Experiment output dir")
    ap.add_argument("--out", default=None, help="Write summary markdown to this file")
    args = ap.parse_args()
    output_dir = os.path.join(ROOT, args.output_dir)
    if not os.path.isdir(output_dir):
        print(f"Not found: {output_dir}")
        sys.exit(1)

    methods = ["scvi_set2set_fixed", "scvi_set2set_hpo"]
    # repeat_0 .. repeat_9
    repeat_dirs = sorted(
        [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d)) and d.startswith("repeat_")],
        key=lambda x: int(x.replace("repeat_", "")),
    )

    # Collect per-repeat, per-method stats
    by_method = {m: [] for m in methods}
    for repeat_dir in repeat_dirs:
        perf_root = os.path.join(output_dir, repeat_dir, "perf")
        if not os.path.isdir(perf_root):
            continue
        for method in methods:
            perf_dir = os.path.join(perf_root, method)
            agg = aggregate_perf_dir(perf_dir)
            if agg is not None:
                by_method[method].append((repeat_dir, agg))

    lines = [
        "# SCVI embedding experiment – analysis",
        "",
        f"**Output dir:** `{output_dir}`",
        f"**Repeats:** {len(repeat_dirs)} ({', '.join(repeat_dirs)})",
        "",
    ]

    for method in methods:
        items = by_method[method]
        if not items:
            lines.append(f"## {method}\n\nNo data.\n")
            continue
        # Per-repeat mean AUROC (mean over 5 splits)
        means = np.array([a["mean"] for _, a in items])
        stds = np.array([a["std"] for _, a in items])
        n_splits = items[0][1]["n_splits"]
        lines.append(f"## {method}")
        lines.append("")
        lines.append(f"**Graph-level AUROC** (per repeat = mean over {n_splits} splits; then mean ± std over repeats):")
        lines.append("")
        lines.append(f"- **Mean AUROC:** {float(np.nanmean(means)):.4f} ± {float(np.nanstd(means)):.4f}")
        lines.append(f"- **Across repeats:** min = {float(np.min(means)):.4f}, max = {float(np.max(means)):.4f}")
        lines.append("")
        # Per-repeat table
        lines.append("| Repeat | Mean AUROC | Std (over splits) | Stage-2 KNN |")
        lines.append("|--------|------------|--------------------|-------------|")
        for repeat_dir, agg in items:
            knn = agg["stage2_knn"]
            knn_str = f"{knn[0]:.4f} ± {knn[1]:.4f}" if knn and knn[0] is not None else "—"
            lines.append(f"| {repeat_dir} | {agg['mean']:.4f} | {agg['std']:.4f} | {knn_str} |")
        # Stage-2 KNN over repeats if present
        knn_means = [a["stage2_knn"][0] for _, a in items if a["stage2_knn"] and a["stage2_knn"][0] is not None]
        if knn_means:
            lines.append("")
            lines.append(f"**Stage-2 KNN** (mean AUROC over repeats): {np.mean(knn_means):.4f} ± {np.std(knn_means):.4f}")
        lines.append("")

    # Fixed vs HPO comparison
    if by_method["scvi_set2set_fixed"] and by_method["scvi_set2set_hpo"]:
        fixed_means = np.array([a["mean"] for _, a in by_method["scvi_set2set_fixed"]])
        hpo_means = np.array([a["mean"] for _, a in by_method["scvi_set2set_hpo"]])
        lines.append("## Fixed vs HPO (graph-level mean AUROC)")
        lines.append("")
        lines.append(f"| Config | Mean ± std over repeats |")
        lines.append("|--------|-------------------------|")
        lines.append(f"| Fixed  | {np.mean(fixed_means):.4f} ± {np.std(fixed_means):.4f} |")
        lines.append(f"| HPO    | {np.mean(hpo_means):.4f} ± {np.std(hpo_means):.4f} |")
        diff = np.mean(hpo_means) - np.mean(fixed_means)
        lines.append("")
        lines.append(f"**Difference (HPO − Fixed):** {diff:+.4f}")
        lines.append("")

    summary = "\n".join(lines)
    print(summary)
    if args.out:
        out_path = os.path.join(ROOT, args.out)
        with open(out_path, "w") as f:
            f.write(summary)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
