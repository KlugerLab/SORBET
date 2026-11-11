"""How spatially clustered the model's evidence is, across the cohorts, from 1_8_tissue_heterogeneity.py (no fitting): per
tissue, Moran's I of the out-of-fold patch logits over adjacent patches (0: neighbouring patches disagree as much as distant
ones, scattered evidence; high: contiguous regions of like evidence).

Only the clustering is compared. The share of the tissue the readout uses (1_8's neff_cells, neff_patches) is not: the readout
weights patches by anchor mass, so it describes how the anchor marker is distributed in each cohort, not the evidence.

Per tissue (1_8's heterogeneity_units.csv; units: graphs or 1_8's --groups): points coloured by label (label 1 red, label 0 blue;
each cohort's label names under its axis), the cohort's median as a bar. Tests: across the cohorts Kruskal-Wallis; within a
cohort by label, 1_8's heterogeneity_tests.csv (Cliff's delta, q over 1_8's metrics).

Outputs (--out_dir, default outputs/report/):
    signal_location.{pdf,svg,png}   the strip plot
    signal_location.csv             per cohort and label: tissues, median Moran's I; per cohort the label test (delta, q); the
                                    Kruskal-Wallis test across the cohorts

Usage (from the repository root):
    python3 scripts/1_12_signal_location.py [--datasets cosmx imc codex] [--out_dir outputs/report/]
"""
import os, sys, argparse

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _style import COLOR, DARK_GREY, DATASET_LABELS, frame, refline, savefig

COHORTS = {"cosmx": ("CosMx", "outputs/CosMx/heterogeneity/"), "imc": ("IMC", "outputs/IMC/heterogeneity/"), "codex": ("CODEX", "outputs/CODEX/heterogeneity/")}
M = "moran_i"

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=["cosmx", "imc", "codex"], choices=list(COHORTS))
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    rng = np.random.default_rng(0); rows, values, ticks = [], [], []
    for i, ds in enumerate(a.datasets):
        name, hdir = COHORTS[ds]
        U = pd.read_csv(os.path.join(hdir, 'heterogeneity_units.csv')); T = pd.read_csv(os.path.join(hdir, 'heterogeneity_tests.csv')).set_index('metric')
        names = DATASET_LABELS[ds]; values.append(U[M].values)
        for lab, off in ((0, -0.17), (1, 0.17)):
            u = U[U.label == lab]
            ax.scatter(i + off + rng.uniform(-0.11, 0.11, len(u)), u[M], s=14, color=COLOR[lab], alpha=0.8, linewidths=0, zorder=2)
            ax.plot([i + off - 0.14, i + off + 0.14], [u[M].median()] * 2, color=DARK_GREY, lw=1.6, zorder=3)
            rows.append({"cohort": name, "label": lab, "label_name": names[lab], "tissues": len(u), f"median_{M}": u[M].median()})
        rows.append({"cohort": name, "label": "all", "label_name": f'{names[1]} vs {names[0]}', "tissues": len(U), f"median_{M}": U[M].median(),
                     "delta": T.loc[M, "delta_label"], "q": T.loc[M, "q_label"]})
        ticks.append(f'{name}\n{names[0]} / {names[1]}\nby label: q {T.loc[M, "q_label"]:.2g}')
    kw = stats.kruskal(*values)
    rows.append({"cohort": "across cohorts", "label": "Kruskal-Wallis", "statistic": kw.statistic, "p": kw.pvalue})
    refline(ax, y=0, color=DARK_GREY, lw=0.6)
    ax.set_xticks(range(len(a.datasets))); ax.set_xticklabels(ticks, fontsize=6.5); ax.tick_params(axis='y', labelsize=7)
    ax.set_ylabel("Clustering of the evidence\n(Moran's I of the patch logits)", fontsize=8)
    ax.set_title(f'Across cohorts: Kruskal-Wallis p {kw.pvalue:.2g}  (blue: label 0, red: label 1)', fontsize=8); frame(ax)
    savefig(fig, os.path.join(a.out_dir, 'signal_location'), exts=('pdf', 'svg', 'png'))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(a.out_dir, 'signal_location.csv'), index=False, float_format='%.4g')
    print(d.round(4).to_string(index=False))
