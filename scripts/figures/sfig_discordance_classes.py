"""The heterogeneity panel of the Supplementary discordance figure (panel a), a three-metric subset of 1_7's heterogeneity_by_label for the
main text. Per tissue (1_7's heterogeneity_units.csv), by clinical category (best response, ordered PD, SD, PR, CR) with
points coloured by label:
    prob        the out-of-fold probability (mean over the CV runs)
    sd_logit    spread of the patch evidence within the tissue (readout-weighted SD of the patch logits)
    moran_i     its spatial clustering (Moran's I of the patch logits over adjacent patches)
(1_7's effective number of cells is left out: the readout weights patches by anchor mass, so it describes the anchor marker.)
Each panel's title carries the label test ("by label": 1_7's Cliff's delta, label 1 vs 0, BH q over 1_7's metrics; for
the probability the label AUROC of the same units) and the Kruskal-Wallis test across the categories ("across
response"), BH-adjusted here over the three metrics.

Outputs (--out_dir, default outputs/report/figure1/): heterogeneity_panel.{pdf,svg,png}

Usage (from the repository root):
    python3 scripts/figures/sfig_discordance_classes.py [--heterogeneity_dir outputs/CosMx/heterogeneity/] [--order PD SD PR CR]
        [--label_names Non-responder Responder]
"""
import os, sys, argparse

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # scripts/ (this file is in scripts/figures/)
sys.path.insert(0, HERE)
from _style import COLOR, DARK_GREY, frame, savefig

METRICS = [("prob", "Probability\n(out of fold)"), ("sd_logit", "Spread of the evidence\n(s.d. of subgraph logits)"),
           ("moran_i", "Clustering of the evidence\n(Moran's I)")]

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--heterogeneity_dir", default="outputs/CosMx/heterogeneity/")
    p.add_argument("--order", nargs='+', default=["PD", "SD", "PR", "CR"])
    p.add_argument("--label_names", nargs=2, default=["Non-responder", "Responder"])
    p.add_argument("--out_dir", default="outputs/report/figure1/")
    a = p.parse_args()
    U = pd.read_csv(os.path.join(a.heterogeneity_dir, 'heterogeneity_units.csv'))
    T = pd.read_csv(os.path.join(a.heterogeneity_dir, 'heterogeneity_tests.csv')).set_index('metric')
    cats = [c for c in a.order if c in set(U.category)]
    kw = [stats.kruskal(*[U[U.category == c][m] for c in cats]).pvalue for m, _ in METRICS]
    kq = bh(kw)
    fig, axes = plt.subplots(1, len(METRICS), figsize=(2.3 * len(METRICS), 2.8))
    rng = np.random.default_rng(0)
    for ax, (m, title), q_kw in zip(axes, METRICS, kq):
        for i, c in enumerate(cats):
            u = U[U.category == c]
            ax.boxplot([u[m]], positions=[i], widths=0.55, showfliers=False, medianprops=dict(color='k'), whiskerprops=dict(lw=0.8),
                       capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(u)), u[m], s=9, color=[COLOR[int(l)] for l in u.label], alpha=0.85, linewidths=0, zorder=3)
        if m == "prob":
            y1, y0 = U[U.label == 1][m], U[U.label == 0][m]
            lab = f'AUROC {stats.mannwhitneyu(y1, y0).statistic / (len(y1) * len(y0)):.2f}'
            ax.axhline(0.5, color=DARK_GREY, lw=0.6, ls='--')
        else:
            lab = f'δ {T.loc[m, "delta_label"]:+.2f}, q {T.loc[m, "q_label"]:.2g}'
        ax.set_title(f'{title}\nby label: {lab}\nKruskal–Wallis test q {q_kw:.2g}', fontsize=6.5)
        ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=7); ax.tick_params(axis='y', labelsize=6.5); frame(ax)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=COLOR[l], markersize=4, label=a.label_names[l]) for l in (0, 1)],
               fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    os.makedirs(a.out_dir, exist_ok=True)
    savefig(fig, os.path.join(a.out_dir, 'heterogeneity_panel'), exts=('pdf', 'svg', 'png'))
    print(f'-> {os.path.join(a.out_dir, "heterogeneity_panel")}; Kruskal-Wallis q: ' + ', '.join(f'{m} {q:.2g}' for (m, _), q in zip(METRICS, kq)))
