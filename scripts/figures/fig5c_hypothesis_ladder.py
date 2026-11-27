"""What separates the labels of a cohort: the split-mean AUROC of models that each keep one kind of information.

Every value is an existing result of the evaluation (no model is fit here). The rows are grouped by what the model
keeps of the tissue:
    Clinical biomarkers        single-score biomarkers (1_4; performance.csv, role clinical)
    Cell types                 cell-type composition and cellular neighborhoods (generic baselines, 1_2), SORBET with the
                               cell types in place of the marker profiles (ablation row feat_types, 1_3)
    Average marker state       the tissue's mean profile (pseudobulk, 1_2), SORBET with one subgraph per tissue piece
                               (ablation row patch_whole)
    Local marker state, arrangement removed   SORBET refit with the cells shuffled within each tissue, or on a rewired
                               graph (controls, 1_3; performance.csv, role control)
    Local marker state         SORBET (default settings)
Filled points: split-mean AUROC +- SE over repeats (performance.csv). Hollow points: rows of the sensitivity analysis
(ablation_forest.csv), which stores the SE of the paired difference from SORBET, not of the AUROC; their label gives that
difference's corrected resampled t-test p. The two controls give the same test on their paired per-split differences
(performance.csv, p_auroc). With --geometry
the row "Cell positions only" (feat_geometry) is added.

Outputs (--out_dir, default outputs/report/figure5/): ladder_<dataset>.{svg,png} and ladder_<dataset>.csv (the plotted
rows: group, row, source, AUROC, SE, p and its test).

Usage (from the repository root):
    python3 scripts/figures/fig5c_hypothesis_ladder.py --dataset imc [--geometry] [--report_dir outputs/report/]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # scripts/ (this file is in scripts/figures/)
sys.path.insert(0, HERE)
from _style import GDV, DARK_GREY, DATASET_LABELS, frame, refline, savefig, fmt_p

plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})

DATASETS = {"imc": "IMC (NSCLC)", "cosmx": "CosMx (melanoma)", "codex": "CODEX (CRC)"}
# per dataset: the clinical biomarkers shown (performance.csv method, display name)
CLINICAL = {
    "imc": [("pdl1 frac", "PD-L1 (positive fraction)"), ("cd8 frac", "CD8 T-cell density"), ("cd3 frac", "CD3 T-cell density")],
    "codex": [("pdl1 frac", "PD-L1 (positive fraction)"), ("cd8 frac", "CD8 T-cell density"), ("cd3 frac", "CD3 T-cell density")],
    "cosmx": [("cd274", "PD-L1 (CD274) expression"), ("cd8a", "CD8 (CD8A) expression"), ("ifng6", "IFN-γ signature (6 genes)"),
              ("gep18", "T-cell-inflamed profile (18 genes)")],
}
GROUPS = [ # (group, color, rows); row = (source, key, display name)
    ("Clinical biomarkers", DARK_GREY, None),
    ("Cell types", GDV["blue"], [("performance", "composition", "Cell-type composition"),
                                 ("performance", "cellular neighborhoods", "Cellular neighborhoods"),
                                 ("ablation", "feat_types", "SORBET on cell types only")]),
    ("Cell positions only", GDV["yellow"], [("ablation", "feat_geometry", "SORBET on positions, no markers")]),
    ("Average marker state", GDV["green"], [("performance", "pseudobulk mean", "Pseudobulk (tissue mean profile)"),
                                            ("ablation", "patch_whole", "One subgraph per tissue")]),
    ("Local marker state,\narrangement removed", GDV["purple"], [("control", "Shuffled cells", "Cells shuffled within tissue"),
                                                                ("control", "Rewired graph", "Graph rewired")]),
    ("Local marker state", GDV["red"], [("performance", "SORBET", "SORBET (default settings)")]),
]


def collect(report_dir, ds, geometry):
    perf = pd.read_csv(os.path.join(report_dir, "performance.csv"))
    perf = perf[perf.dataset == DATASETS[ds]].drop_duplicates("method").set_index("method")
    abl = pd.read_csv(os.path.join(report_dir, "ablation_forest.csv"))
    abl = abl[abl.dataset == ds].drop_duplicates("row").set_index("row")
    rows = []
    for group, color, items in GROUPS:
        if items is None:
            items = [("performance", k, n) for k, n in CLINICAL[ds]]
        if group == "Cell positions only" and not geometry:
            continue
        for source, key, name in items:
            r = {"group": group.replace("\n", " "), "row": name, "source": source, "key": key, "color": color,
                 "auroc": np.nan, "se": np.nan, "p": np.nan, "test": ""}
            if source in ("performance", "control"):
                if key not in perf.index:
                    print(f"skipped (not in performance.csv): {key}"); continue
                r["auroc"], r["se"] = perf.loc[key, "auroc"], perf.loc[key, "auroc_se"]
                if source == "control":
                    r["p"], r["test"] = perf.loc[key, "p_auroc"], "corrected resampled t vs SORBET"
            else:
                if key not in abl.index:
                    print(f"skipped (not in ablation_forest.csv): {key}"); continue
                r["auroc"], r["p"], r["test"] = abl.loc[key, "auroc"], abl.loc[key, "p"], "corrected resampled t vs SORBET"
            rows.append(r)
    return pd.DataFrame(rows)


def plot(T, ds, fpath):
    fig, ax = plt.subplots(figsize=(6.4, 0.36 * len(T) + 1.6))
    y, ticks, prev = 0.0, [], None
    for _, r in T.iterrows():
        if prev is not None and r.group != prev:
            y += 0.6
        if r.group != prev:
            n = (T.group == r.group).sum()
            ax.text(1.02, y + (n - 1) / 2, r.group, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5,
                    color=r.color, fontweight="bold")
        if np.isnan(r.se):
            ax.plot(r.auroc, y, "o", mfc="white", mec=r.color, mew=1.5, ms=6, zorder=3)
        else:
            ax.errorbar(r.auroc, y, xerr=r.se, fmt="o", color=r.color, ms=6, capsize=2, zorder=3)
        txt = f"{r.auroc:.2f}" + (f"  (p {fmt_p(r.p)})" if not np.isnan(r.p) else "")
        ax.text(max(r.auroc + (0 if np.isnan(r.se) else r.se), r.auroc) + 0.02, y, txt, va="center", fontsize=7, color=r.color)
        ticks.append(y); prev = r.group; y += 1
    refline(ax, x=0.5)
    ax.set_yticks(ticks); ax.set_yticklabels(T.row, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(min(0.25, T.auroc.min() - 0.05), 1.0)
    l0, l1 = DATASET_LABELS[ds]
    ax.set_xlabel(f"Split-mean AUROC, {l1} vs {l0}")
    frame(ax)
    savefig(fig, fpath)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="imc", choices=sorted(DATASETS))
    p.add_argument("--report_dir", default="outputs/report/")
    p.add_argument("--out_dir", default="outputs/report/figure5/")
    p.add_argument("--geometry", action="store_true", help="Add the row 'Cell positions only' (feat_geometry)")
    a = p.parse_args()
    T = collect(a.report_dir, a.dataset, a.geometry)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, f"ladder_{a.dataset}")
    T.drop(columns=["color"]).to_csv(base + ".csv", index=False, float_format="%.4g")
    plot(T, a.dataset, base)
    print(T.drop(columns=["color", "key"]).round(3).to_string(index=False))
    print(f"-> {base}.svg, .png, .csv")


if __name__ == "__main__":
    main()
