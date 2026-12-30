"""The CPS (IDWS in the code) permutation null (Fig. 2a inset) against the observed scores, for one tissue. No fitting: the
null is recomputed exactly from 3_1's saved weights (embeddings/idw_scores.npz: share_p_<p>, each cell's share of its
weight on each anchor graph; anchor_values, the anchors' labels), as SORBET.reasoning.cell_niche_significance does it
with the own graph excluded: the cell's shares stay fixed, its own graph's label stays fixed (its share is 0), and the
other graphs' labels are permuted; null score = shares . permuted labels (+1 / -1).

Panels:
    a   one cell (default: the tissue's cell with the median z; --cell_rank to pick another rank of z): its null
        distribution (grey histogram), the null mean +- 1 SD, the observed score (vertical line), and its z
    b   the whole tissue: the observed scores of its cells against the pooled null scores of the same cells (both as
        densities); the shift between them is the tissue-wide signal
    c   the tissue's cells' z (score against each cell's own null), with +-2 marked
Check printed: the recomputed null mean / SD against the saved null_mean / null_sd (3_1 used its own permutations, so they
agree to Monte-Carlo error, not exactly).

Outputs (--out_dir, default outputs/report/idws_null_example/): <graph>_p<p>.{png,svg,pdf} (text as text in the SVG / PDF)

Usage (from the repository root):
    python3 scripts/figures/fig2a_cps_null.py [--reasoning_dir outputs/CosMx/reasoning/] [--graph run_5612_fov_23] [--p 10]
        [--n_perm 1000] [--cell_rank 0.5] [--seed 0] [--label_names Non-responder Responder]
"""
import os, sys, argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # scripts/ (this file is in scripts/figures/)
sys.path.insert(0, HERE)
from _style import COLOR, DARK_GREY, LIGHT_GREY, frame, label_names

plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42})

def null_scores(share: np.ndarray, u: np.ndarray, own: int, n_perm: int, rng) -> np.ndarray:
    """cells x n_perm null scores: the other anchors' labels permuted, the own anchor's label fixed (its share is 0)"""
    others = np.array([g for g in range(len(u)) if g != own])
    U = np.repeat(u[:, None], n_perm, axis=1).astype(float)
    for b in range(n_perm): U[others, b] = u[others][rng.permutation(len(others))]
    return share @ U

def main(a):
    I = np.load(os.path.join(a.reasoning_dir, 'embeddings', 'idw_scores.npz'), allow_pickle=True)
    key = f'{a.p:g}'
    graphs, anchors = I['graphs'].astype(str), [str(g) for g in I['anchor_graphs']]
    assert a.graph in anchors, f'{a.graph} not among the anchor graphs'
    u = 2 * np.asarray(I['anchor_values'], dtype=float) - 1
    m = graphs == a.graph
    share, score, z = I[f'share_p_{key}'][m], I[f'p_{key}'][m], I[f'z_p_{key}'][m]
    own = anchors.index(a.graph)
    assert np.allclose(share[:, own], 0), 'the own graph has weight: was 3_1 run with --include_own_graph?'
    assert np.allclose(share @ u, score, atol=1e-6), 'shares . labels do not reproduce the saved scores'
    N = null_scores(share, u, own, a.n_perm, np.random.default_rng(a.seed))
    mu, sd = N.mean(1), N.std(1)
    print(f'{a.graph} ({int(m.sum())} cells, p = {a.p:g}): null mean vs saved, max |diff| {np.abs(mu - I[f"null_mean_p_{key}"][m]).max():.4f}; '
          f'null SD vs saved, median ratio {np.median(sd / I[f"null_sd_p_{key}"][m]):.3f}')
    names = label_names(a.label_names, a.reasoning_dir)
    lab = int(round(np.asarray(I['anchor_values'])[own]))
    i = int(np.argsort(z)[min(len(z) - 1, int(a.cell_rank * (len(z) - 1)))])

    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.9], "wspace": 0.38})
    # a: one cell
    lo, hi = min(N[i].min(), score[i]), max(N[i].max(), score[i]); pad = 0.08 * (hi - lo)
    ax[0].hist(N[i], bins=40, range=(lo - pad, hi + pad), color=LIGHT_GREY, edgecolor='white', linewidth=0.3)
    yt = ax[0].get_ylim()[1]
    ax[0].axvline(mu[i], color=DARK_GREY, lw=0.8, ls='--')
    ax[0].annotate('', xy=(mu[i] - sd[i], 0.9 * yt), xytext=(mu[i] + sd[i], 0.9 * yt), arrowprops=dict(arrowstyle='<->', color=DARK_GREY, lw=0.8))
    ax[0].text(mu[i], 0.94 * yt, 'null mean ± s.d.', ha='center', va='bottom', fontsize=6.5, color=DARK_GREY)
    c = COLOR[1] if z[i] > 0 else COLOR[0]
    ax[0].axvline(score[i], color=c, lw=1.8)
    ax[0].text(score[i], 0.55 * yt, f'  observed\n  z = {z[i]:+.1f}', color=c, fontsize=7, ha='left' if score[i] < hi else 'right', va='center')
    ax[0].set_xlabel('CPS', fontsize=7.5); ax[0].set_ylabel('Permutations', fontsize=7.5)
    ax[0].set_title('One cell: its score vs its null', fontsize=8)
    # b: the tissue
    allN = N.ravel()
    lo, hi = min(allN.min(), score.min()), max(allN.max(), score.max())
    bins = np.linspace(lo, hi, 50)
    ax[1].hist(allN, bins=bins, density=True, color=LIGHT_GREY, label='null (labels permuted)')
    ax[1].hist(score, bins=bins, density=True, histtype='step', color=COLOR[lab], lw=1.6, label='observed')
    ax[1].legend(fontsize=6.5, frameon=False, loc='upper left')
    ax[1].set_xlabel('CPS', fontsize=7.5); ax[1].set_ylabel('Density', fontsize=7.5)
    ax[1].set_title(f'All {int(m.sum())} cells of the tissue', fontsize=8)
    # c: z
    zc = np.clip(z, -6, 6)
    ax[2].hist(zc, bins=np.linspace(-6, 6, 49), color=COLOR[lab], alpha=0.85)
    for v in (-2, 2): ax[2].axvline(v, color=DARK_GREY, lw=0.8, ls=':')
    ax[2].axvline(0, color=DARK_GREY, lw=0.6)
    ax[2].set_xlabel('CPS z (clipped at ±6)', fontsize=7.5); ax[2].set_ylabel('Cells', fontsize=7.5)
    ax[2].set_title(f'z = (score − null mean) / null s.d.', fontsize=8)
    for x in ax: frame(x); x.tick_params(labelsize=6.5)
    fig.suptitle(f'{a.graph} ({names[lab]}), α = {a.p:g}, {a.n_perm} permutations', fontsize=8.5, y=1.04)
    os.makedirs(a.out_dir, exist_ok=True)
    for ext in ('png', 'svg', 'pdf'): fig.savefig(os.path.join(a.out_dir, f'{a.graph}_p{a.p:g}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'cell {i}: score {score[i]:+.3f}, null mean {mu[i]:+.3f}, SD {sd[i]:.3f}, z {z[i]:+.2f}; tissue median z {np.median(z):+.2f}'
          f'\n-> {os.path.join(a.out_dir, f"{a.graph}_p{a.p:g}")}.{{png,svg,pdf}}')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reasoning_dir", default="outputs/CosMx/reasoning/")
    p.add_argument("--graph", default="run_5612_fov_23")
    p.add_argument("--p", type=float, default=10)
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--cell_rank", type=float, default=0.5, help="Which cell in panel a: its quantile of z within the tissue (0.5: the median)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label_names", nargs=2, default=None)
    p.add_argument("--out_dir", default="outputs/report/idws_null_example/")
    main(p.parse_args())
