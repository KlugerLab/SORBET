"""What separates the labels of a cohort: the split-mean AUROC of models that each keep one kind of information.

Every value is an existing result of the evaluation (no model is fit here). The rows are grouped by what the model
keeps of the tissue:
    Clinical biomarkers        single-score biomarkers (1_4; performance.csv, role clinical)
    Cell types                 cell-type composition and cellular neighborhoods (generic baselines, 1_2), SORBET with the
                               cell types in place of the marker profiles (ablation row feat_types, 1_3)
    Tissue                     the tissue's mean profile (tissue mean, 1_2), SORBET with one subgraph per tissue piece
                               (ablation row patch_whole)
    Local marker state, arrangement removed   SORBET refit with the cells shuffled within each tissue, or on a rewired
                               graph (controls, 1_3; performance.csv, role control)
    Local marker state         SORBET
Points: split-mean AUROC +- SE over repeats. For performance.csv rows the SE is its auroc_se. The rows of the
sensitivity analysis (ablation_forest.csv) store the SE of the paired difference from SORBET, not of the AUROC: their SE
is recomputed here from the runs (abl_<dataset>_<row>_f_s{seed}_C*, paired with the reference abl_<dataset>_ref as 1_10
pairs them; the seed mean per repeat, then SD over repeats / sqrt(repeats), as 1_6's auroc_se), and the recomputed mean
must match ablation_forest.csv's AUROC. Their label gives the paired difference's corrected resampled t-test p, as do
the two controls (performance.csv, p_auroc). A row whose runs are not found keeps its AUROC and is drawn hollow (no SE).
With --geometry the row "Cell positions only" (feat_geometry) is added.

Outputs (--out_dir, default outputs/report/figure5/): ladder_<dataset>.{svg,png} and ladder_<dataset>.csv (the plotted
rows: group, row, source, AUROC, SE, se_source, p and its test).

Usage (from the repository root; the ablation runs in the learning directory of 1_6's DATASETS):
    python3 scripts/figures/fig5c_hypothesis_ladder.py --dataset imc [--geometry] [--report_dir outputs/report/]
        [--learning_dir PATH] [--threshold 0.5]
"""
import argparse
import os, re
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
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     # the italic gene symbols and superscripts of the labels ($\it{CD274}$, CD3$^{+}$) in the label font
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.default': 'regular'})

DATASETS = {"imc": "IMC (NSCLC)", "cosmx": "CosMx (melanoma)", "codex": "CODEX (CRC)"}
# per dataset: the clinical biomarkers shown (performance.csv method, display name; names as in Methods 4.5 and Supp. Tables 5 and 11, 2026-12-20)
CLINICAL = {
    "imc": [("pdl1 frac", "PD-L1+ proportion"), ("cd8 frac", "CD8+ proportion"), ("cd3 frac", "CD3+ proportion")],
    "codex": [("pdl1 frac", "PD-L1+ proportion"), ("cd8 frac", "CD8+ proportion"), ("cd3 frac", "CD3+ proportion")],
    "cosmx": [("cd274", "CD274 expression"), ("cd8a", "CD8A expression"), ("ifng6", "IFN-γ 6-gene score"),
              ("gep18", "T-cell-inflamed 18-gene score")],
}
def _display(name):
    """The plotted label: gene symbols in italics, protein positivity as a superscript plus (the CSV keeps the plain name)."""
    for g in ("CD274", "CD8A"): name = name.replace(f"{g} expression", f"$\\it{{{g}}}$ expression")
    return re.sub(r"^(CD3|CD8|PD-L1)\+ ", r"\1$^{+}$ ", name)

GROUPS = [ # (group, color, rows); row = (source, key, display name)
    ("Clinical biomarkers", DARK_GREY, None),
    ("Cell types", GDV["blue"], [("performance", "composition", "Cell-type composition"),
                                 ("performance", "cellular neighborhoods", "Cellular neighborhoods"),
                                 ("ablation", "feat_types", "SORBET on cell types only")]),
    ("Cell positions only", GDV["yellow"], [("ablation", "feat_geometry", "SORBET on positions, no markers")]),
    ("Tissue", GDV["green"], [("performance", "tissue mean", "Tissue mean"),
                                            ("ablation", "patch_whole", "One subgraph per tissue")]),
    ("Local marker state,\narrangement removed", GDV["purple"], [("control", "Shuffled cells", "Cells shuffled within tissue"),
                                                                ("control", "Rewired graph", "Graph rewired")]),
    ("Local marker state", GDV["red"], [("performance", "SORBET", "SORBET")]),
]


def load_report_module():
    """1_6_report_performance.py as a module (its DATASETS; S: 1_3_summarize_ablation.py's collect, pair, per_repeat)
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("report_performance", os.path.join(HERE, "1_6_report_performance.py"))
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    return R


def repeat_se(R, learning_dir, ds, key, threshold):
    """(mean AUROC, SE over repeats, repeats) of ablation row key, paired with the reference as in 1_10 (row_stats);
    None without runs
    """
    S = R.S
    ref = S.collect(learning_dir, f"abl_{ds}_ref_f_s{{seed}}_C*", None, threshold)
    data = S.collect(learning_dir, f"abl_{ds}_{key}_f_s{{seed}}_C*", None, threshold)
    if not ref or not data:
        return None
    a, b, _ = S.pair(data, ref, threshold)
    if not a:
        return None
    shared = {r for _, r in a} & {r for _, r in b} # the repeats summarize averages over (its AUROC)
    pr = [v for r, v in S.per_repeat(a, "auroc").items() if r in shared]
    if len(pr) < 2:
        return None
    return float(np.mean(pr)), float(np.std(pr, ddof=1) / np.sqrt(len(pr))), len(pr)


def collect(report_dir, ds, geometry, learning_dir=None, threshold=0.5):
    perf = pd.read_csv(os.path.join(report_dir, "performance.csv"))
    perf = perf[perf.dataset == DATASETS[ds]].drop_duplicates("method").set_index("method")
    abl = pd.read_csv(os.path.join(report_dir, "ablation_forest.csv"))
    abl = abl[abl.dataset == ds].drop_duplicates("row").set_index("row")
    R, rows = None, []
    for group, color, items in GROUPS:
        if items is None:
            items = [("performance", k, n) for k, n in CLINICAL[ds]]
        if group == "Cell positions only" and not geometry:
            continue
        for source, key, name in items:
            r = {"group": group.replace("\n", " "), "row": name, "source": source, "key": key, "color": color,
                 "auroc": np.nan, "se": np.nan, "se_source": "", "p": np.nan, "test": ""}
            if source in ("performance", "control"):
                if key not in perf.index:
                    print(f"skipped (not in performance.csv): {key}"); continue
                r["auroc"], r["se"], r["se_source"] = perf.loc[key, "auroc"], perf.loc[key, "auroc_se"], "performance.csv"
                if source == "control":
                    r["p"], r["test"] = perf.loc[key, "p_auroc"], "corrected resampled t vs SORBET"
            else:
                if key not in abl.index:
                    print(f"skipped (not in ablation_forest.csv): {key}"); continue
                r["auroc"], r["p"], r["test"] = abl.loc[key, "auroc"], abl.loc[key, "p"], "corrected resampled t vs SORBET"
                if R is None:
                    try: R = load_report_module()
                    except ImportError as e: R = e # e.g. no SORBET environment: no run is read
                if isinstance(R, ImportError):
                    print(f"{key}: cannot load 1_6_report_performance.py ({R}): no SE (hollow point)"); rows.append(r); continue
                L = learning_dir or R.DATASETS[ds][1]
                v = repeat_se(R, L, ds, key, threshold) if os.path.isdir(L) else None
                if v is None:
                    print(f"{key}: no paired runs abl_{ds}_{key} / abl_{ds}_ref in {L}: no SE (hollow point)")
                else:
                    m, se, n = v
                    # ablation_forest.csv keeps 4 significant digits
                    assert abs(m - r["auroc"]) < 5e-4, f"{key}: recomputed AUROC {m:.4f} != ablation_forest.csv {r['auroc']:.4f}"
                    r["se"], r["se_source"] = se, f"recomputed from the runs ({n} repeats)"
                    print(f"{key}: AUROC {m:.4f} +- {se:.4f} (SE over {n} repeats)")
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
    ax.set_yticks(ticks); ax.set_yticklabels([_display(n) for n in T.row], fontsize=8); ax.invert_yaxis()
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
    p.add_argument("--learning_dir", default=None, help="Learning directory of the ablation runs (default: 1_6's DATASETS)")
    p.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args()
    T = collect(a.report_dir, a.dataset, a.geometry, a.learning_dir, a.threshold)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, f"ladder_{a.dataset}")
    T.drop(columns=["color"]).to_csv(base + ".csv", index=False, float_format="%.4g")
    plot(T, a.dataset, base)
    print(T.drop(columns=["color", "key"]).round(3).to_string(index=False))
    print(f"-> {base}.svg, .png, .csv")


if __name__ == "__main__":
    main()
