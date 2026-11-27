"""Sparse CCA, step 8: the spatial character of each kept component (5_2) in the tissue, from the cell side (u: each cell's
own variate; 5_3's scca_variates.npz). No fitting. The patch side is left out: neighbouring cells share patches, so it
is smooth by construction.

Spatial weights: each tissue's k-nearest-neighbour cell graph (--k, default 6 as the model's), symmetrized and
row-standardized. Positions: 2_2's cell file (um).

1. Global Moran's I (does the component form domains?), per tissue and pooled over tissues (each centred on its own
   mean: sum_g z_g' W_g z_g / sum_g z_g' z_g), against two nulls: the variate permuted within the tissue (random; z, p;
   per tissue q, BH over the tissues of each component, and the character clustered / random /
   dispersive at q < --alpha; the pooled row's character at p < --alpha) and within each cell type (4_0 states, --states; layout: what the
   cell-type layout alone gives; excess = I - I_layout). Note: across tissues the global I tracks 5_3's coupling rho
   closely (a smooth variate makes its patch mean follow it), so its label association is not separate evidence.
   Cohort heterogeneity (do tissues differ in how much the component forms domains?): the per-tissue I with each
   tissue's SE from its random null: the inverse-variance (fixed-effect) weighted mean, Cochran's Q, I2 (the share of the
   spread beyond the tissues' own uncertainty), the between-tissue SD (DerSimonian-Laird tau), and per tissue its
   deviation from the weighted mean in its own SEs (tissues beyond +-2). The permutation SE ignores the variate's own
   autocorrelation and so understates the uncertainty: I2 is an upper bound, the between-tissue SD against the within SE
   is the readout. When the between-tissue SD is far above the SEs (as here), nearly every tissue lies beyond +-2: the
   counts above / below are not informative then.
2. Local Moran's I (LISA; which pole forms domains, and where), per cell: I_i = z_i (W z)_i with z the variate
   standardized within the tissue, against conditional permutations (the cell's value fixed, its neighbours drawn at
   random, with replacement, from the tissue's other cells; --n_perm_local; p two-sided: twice the tail on the observed
   I_i's side, at most 1, since that side is chosen from the data), BH over the tissue's cells (q <
   --alpha). Categories: + hotspot (z > 0 among high neighbours: the + pole forms a domain), - hotspot (low among low),
   outlier (high among low or low among high: the dispersive pattern), none. Per tissue: the fraction of cells in each.
3. Correlogram (how large the domains are): Moran's I at graph lag h = 1..--max_hop (the cells exactly h steps away on
   the k-NN graph, row-standardized), with the mean distance (um) of each lag; domain size: the distance at which I falls
   to half its lag-1 value (linear interpolation). inf (right-censored) when it does not within --max_hop or before the
   tissue runs out of cells at a lag; NaN when lag-1 I is not positive (no domains to measure).

Label tests (units: tissues; Mann-Whitney, Cliff's delta label 1 vs 0):
    primary     the hotspot fraction of each pole of every non-technical component (named from 5_7's
                scca_component_summary.csv, poles named "Unclear" included; technical components left out), BH over the
                poles
    secondary   the outlier fraction, the domain size and the global I and its excess per component (BH within each).
                Right-censored domain sizes stay in the test, ranked above every observed size and tied with each other

Outputs (the reasoning directory):
    statistics/scca_moran.csv          global Moran's I: per scope (overall / graph) and component: graph, label, cells, I,
                                       expected, z, p, q (tissues: BH over the tissues per component), character, se,
                                       deviation, I_layout, excess, z_layout, p_layout, q_layout; the
                                       overall rows with the heterogeneity (weighted_mean_I, Q, Q_df, I2, between_tissue_sd,
                                       median_within_se, tissues_above, tissues_below)
    statistics/scca_lisa.csv           per graph and component: label, cells, fraction of + hotspots, - hotspots, outliers
    statistics/scca_lisa.npz           per cell: graphs, vertices, local I (cells x components), q, category (0 none, 1 +
                                       hotspot, 2 - hotspot, 3 outlier)
    statistics/scca_correlogram.csv    per graph (and overall), component and lag: I, mean distance (um); per graph the
                                       domain size
    statistics/scca_spatial_tests.csv  the label tests (family primary / secondary); means over finite values,
                                       censored_label0 / 1 the right-censored tissues
    plots/scca_moran            per component: global I per tissue (by label), pooled (black diamond), layout expectation (bar)
    plots/scca_hotspots         per pole: % of cells in hotspots per tissue (by label), q of the primary test; per
                                component: % outliers
    plots/scca_correlogram      per component: I against distance, one line per tissue (by label), the label medians bold;
                                domain sizes per tissue below (right-censored tissues not drawn)
    plots/scca_hotspot_maps     (--maps graphs) each graph x component: + hotspots (purple), - hotspots (green), outliers
                                (dark grey), others (light grey)

Usage (from the repository root):
    python3 scripts/5_8_scca_spatial_character.py REASONING_DIR [--k 6] [--n_perm 199] [--n_perm_local 10000] [--max_hop 10]
        [--states types] [--maps run_5612_fov_25 run_5612_fov_6 ...] [--polygons auto|on|off] [--label_names Non-responder Responder]
"""
import os, argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

import json
from pathlib import Path
from SORBET.reasoning import kept_components
from SORBET.data_handling import file_digest
from SORBET.reasoning.enrichment import bh
from SORBET.reasoning.niches import ring_matrices
from _style import COLOR, POS, NEG, DARK_GREY, LIGHT_GREY, frame, refline, add_label_args, label_names, add_tissue_args, \
    outlines_for, tissue_map, natural_key, savefig, write_csv

CATEGORIES = ["none", "+ hotspot", "- hotspot", "outlier"]

# ---------------------------------------------------------------------------------------------------------------- weights
def knn_adjacency(xy: np.ndarray, k: int) -> sp.csr_matrix:
    """Symmetrized binary k-nearest-neighbour adjacency (no self-loops)
    """
    n = len(xy); k = min(k, n - 1)
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    idx = idx.reshape(n, -1)
    own = idx == np.arange(n)[:, None] # the cell among its k + 1 nearest: first unless another cell shares its coordinates
    own[~own.any(1), -1] = True # not among them (more than k cells at its coordinates): drop the farthest
    nb = idx[~own].reshape(n, k)
    A = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), nb.ravel())), shape=(n, n))
    return ((A + A.T) > 0).astype(float).tocsr()

def row_standardize(A: sp.csr_matrix) -> sp.csr_matrix:
    return (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()

# ---------------------------------------------------------------------------------------------------------------- global
def permutations(n: int, groups, P: int, rng) -> np.ndarray:
    """P permutations of range(n) (n x P), within groups when given
    """
    out = np.empty((n, P), dtype=np.int64)
    for b in range(P):
        if groups is None: out[:, b] = rng.permutation(n); continue
        perm = np.arange(n)
        for idx in groups: perm[idx] = idx[rng.permutation(len(idx))]
        out[:, b] = perm
    return out

def summarize(I, null, alpha):
    """Null mean, z, two-sided p and character of an observed I against null draws
    """
    m, s = null.mean(), null.std(ddof=1)
    p = (1 + np.sum(np.abs(null - m) >= abs(I - m) - 1e-15)) / (1 + len(null))
    return m, (I - m) / s if s > 0 else np.nan, p, ("clustered" if I > m else "dispersive") if p < alpha else "random"

# ---------------------------------------------------------------------------------------------------------------- local
def lisa(z: np.ndarray, A: sp.csr_matrix, P: int, rng, batch: int = 100):
    """Local Moran's I of the standardized z with two-sided conditional permutation p-values (twice the add-one tail on
    the side of the observed I_i, at most 1: the side is chosen from the data, so the one-sided tail alone would halve
    p): per cell, its neighbours replaced by deg random other cells of the tissue
    """
    n = len(z); deg = np.asarray(A.sum(1)).ravel().astype(int); D = max(int(deg.max()), 1)
    lag = (A @ z) / np.maximum(deg, 1)
    Ii = z * lag
    mask = (np.arange(D)[None, :] < deg[:, None]) / np.maximum(deg, 1)[:, None] # n x D: 1/deg for the cell's deg draws
    count = np.zeros(n)
    for b0 in range(0, P, batch):
        B = min(batch, P - b0)
        idx = rng.integers(0, n - 1, size=(B, n, D)); idx += idx >= np.arange(n)[None, :, None] # other cells only
        lp = (z[idx] * mask[None]).sum(2) # B x n
        Ip = z[None] * lp
        count += np.where(Ii >= 0, (Ip >= Ii[None]).sum(0), (Ip <= Ii[None]).sum(0))
    p = np.minimum(1.0, 2 * (1 + count) / (1 + P))
    return Ii, lag, p

def categories(z, lag, q, alpha) -> np.ndarray:
    """0 none, 1 + hotspot (high among high), 2 - hotspot (low among low), 3 outlier (opposite signs)
    """
    c = np.zeros(len(z), dtype=np.int8); s = q < alpha
    c[s & (z > 0) & (lag > 0)] = 1; c[s & (z < 0) & (lag < 0)] = 2; c[s & ((z > 0) != (lag > 0))] = 3
    return c

# ---------------------------------------------------------------------------------------------------------------- correlogram
def domain_size(I: np.ndarray, dist: np.ndarray) -> float:
    """The distance at which the correlogram falls to half its lag-1 value (linear interpolation); inf (right-censored)
    if it does not within the lags that have cells; NaN if lag-1 I is not positive
    """
    if not np.isfinite(I[0]) or I[0] <= 0: return np.nan
    half = I[0] / 2
    for h in range(1, len(I)):
        if not np.isfinite(dist[h]): break # no cells this many steps away
        if I[h] <= half: return float(dist[h - 1] + (I[h - 1] - half) / (I[h - 1] - I[h]) * (dist[h] - dist[h - 1]))
    return np.inf

# ---------------------------------------------------------------------------------------------------------------- names
def component_names(rd: str, Cn: int, no_summary: bool = False, model_sha256=None):
    """Per component: row label, pole names {+: , -: }, technical, from 5_7's scca_component_summary.csv. The technical
    flag decides which poles enter the primary test family, so the summary must be that of the fitted components: stops
    when it is missing or lists other components than the Cn kept ones (run 5_7 first, after any refit of 5_2).
    no_summary: without it, the poles named by sign and every component in the primary family
    """
    fp = os.path.join(rd, 'statistics', 'scca_component_summary.csv')
    if no_summary: S = None
    else:
        if not os.path.exists(fp):
            raise SystemExit(f'no {fp}: 5_7_scca_component_summary.py names the components and flags the technical ones, which are '
                             f'left out of the primary family; run it first (--no_summary: every component in the family, poles by sign)')
        S = pd.read_csv(fp).fillna('')
        have, want = sorted(set(S.component)), [f'C{c + 1}' for c in range(Cn)]
        if have != sorted(want):
            raise SystemExit(f'{fp} lists components {", ".join(have)}, the fit kept {", ".join(want) or "none"}: the summary is from another '
                             f'fit; rerun 5_7_scca_component_summary.py (--no_summary: ignore it)')
    out = []
    for c in range(Cn):
        if S is None: # no 5_7 summary: the poles by sign
            out.append({"label": f'C{c + 1}', "poles": {"+": "+ pole", "-": "- pole"}, "technical": False}); continue
        s = S[S.component == f'C{c + 1}']
        if sorted(s.pole.tolist()) != ['+', '-'] or not s.technical.isin([0, 1]).all() or s.technical.nunique() != 1:
            raise SystemExit(f'{fp}: C{c + 1} needs one row per pole and a consistent binary technical flag')
        tech = bool(s.technical.iloc[0])
        poles = {p: (s[s.pole == p].name.iloc[0] if len(s[s.pole == p]) else f'{p} pole') for p in ("+", "-")}
        label = f'C{c + 1} (technical)' if tech else (f'C{c + 1}\n+ {poles["+"]}\n− {poles["-"]}' if S is not None else f'C{c + 1}')
        out.append({"label": label, "poles": poles, "technical": tech})
    if S is not None:
        signature = model_sha256 or file_digest(Path(rd) / 'models' / 'scca_model.p')
        provenance = Path(fp).with_name('scca_component_summary_provenance.json')
        expected = {"model_sha256": signature, "summary_sha256": file_digest(fp)}
        if not provenance.exists() or json.loads(provenance.read_text()) != expected:
            raise SystemExit(f'{fp}: run 5_7 again for the current fitted model (missing or different summary/model fingerprint)')
    tech = [f'C{c + 1}' for c, o in enumerate(out) if o["technical"]]
    print(f'components: {Cn} kept; technical (left out of the primary family): {", ".join(tech) if tech else "none"}'
          + (' [--no_summary: no 5_7 summary read]' if S is None else f' [{fp}]'))
    return out

# ---------------------------------------------------------------------------------------------------------------- tests
def label_test(x1, x0) -> dict:
    """Mann-Whitney and Cliff's delta, label 1 vs 0. NaN is left out; inf (a right-censored domain size) stays in the
    ranks, above every observed value and tied with other infs. Means over the finite values
    """
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float); x1, x0 = x1[~np.isnan(x1)], x0[~np.isnan(x0)]
    cens = {"censored_label0": int(np.isinf(x0).sum()), "censored_label1": int(np.isinf(x1).sum())}
    finite_mean = lambda x: float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan
    if len(x1) < 2 or len(x0) < 2: return {"n_1": len(x1), "n_0": len(x0), "mean_label0": np.nan, "mean_label1": np.nan, "delta": np.nan, "p": np.nan, **cens}
    dl = float(((x1[:, None] > x0[None]).sum() - (x1[:, None] < x0[None]).sum()) / (len(x1) * len(x0)))
    p = stats.mannwhitneyu(x1, x0).pvalue if len(np.unique(np.r_[x1, x0])) > 1 else 1.0
    return {"n_1": len(x1), "n_0": len(x0), "mean_label0": finite_mean(x0), "mean_label1": finite_mean(x1), "delta": dl, "p": p, **cens}

def tests(G, L, Cg, names, has_layout):
    """Primary: hotspot fraction per named pole; secondary: outlier fraction, domain size, global I (and excess)
    """
    out = []
    prim = []
    for c, nm in enumerate(names):
        if nm["technical"]: continue
        for pole, col in (("+", "frac_pos_hotspot"), ("-", "frac_neg_hotspot")):
            d = L[L.component == f'C{c + 1}']
            prim.append({"family": "primary", "component": f'C{c + 1}', "pole": pole, "name": nm["poles"][pole], "quantity": "hotspot fraction",
                         **label_test(d[d.label == 1][col], d[d.label == 0][col])})
    for r, q in zip(prim, bh([r["p"] for r in prim])): r["q"] = q
    out += prim
    sec_sets = [("outlier fraction", L, "frac_outlier"), ("domain size (um)", Cg, "domain_size_um"), ("global I", G, "I")] + \
               ([("global I excess over layout", G, "excess")] if has_layout else [])
    for qn, df, col in sec_sets:
        part = []
        for c, nm in enumerate(names):
            if nm["technical"]: continue
            d = df[df.component == f'C{c + 1}']
            part.append({"family": "secondary", "component": f'C{c + 1}', "pole": "", "name": "", "quantity": qn,
                         **label_test(d[d.label == 1][col], d[d.label == 0][col])})
        for r, q in zip(part, bh([r["p"] for r in part])): r["q"] = q
        out += part
    return out

# ---------------------------------------------------------------------------------------------------------------- plots
def jitter_rows(ax, values_by_row, labels_by_row, alpha_rows, rng, s=12):
    for i, (v, l) in enumerate(zip(values_by_row, labels_by_row)):
        for lab in (0, 1):
            m = l == lab
            ax.scatter(v[m], i + rng.uniform(-0.22, 0.22, m.sum()), s=s, color=COLOR[lab], alpha=alpha_rows[i], linewidths=0, zorder=3)

def legend(fig, names, extra=()):
    h = [Line2D([], [], marker='o', ls='', color=COLOR[0], markersize=4, label=names[0]),
         Line2D([], [], marker='o', ls='', color=COLOR[1], markersize=4, label=names[1])] + list(extra)
    fig.legend(handles=h, fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(h))

def plot_moran(G, comp, names, fpath):
    Cn = len(comp); rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.2, 0.62 * Cn + 1.2))
    g = G[G.scope == "graph"]
    vals = [g[g.component == f'C{c + 1}'].I.values for c in range(Cn)]
    labs = [g[g.component == f'C{c + 1}'].label.astype(int).values for c in range(Cn)]
    jitter_rows(ax, vals, labs, [0.35 if x["technical"] else 0.85 for x in comp], rng)
    for c in range(Cn):
        o = G[(G.scope == "overall") & (G.component == f'C{c + 1}')].iloc[0]
        if "I_layout" in o and np.isfinite(o.I_layout):
            ax.plot([o.I_layout] * 2, [c - 0.32, c + 0.32], color=DARK_GREY, lw=2.2, alpha=0.6, solid_capstyle='butt', zorder=2)
        ax.scatter([o.I], [c], marker='D', s=36, color='k', zorder=4)
        cnt = g[g.component == f'C{c + 1}'].character.value_counts()
        ax.text(1.01, c, f'{cnt.get("clustered", 0)}/{cnt.get("random", 0)}/{cnt.get("dispersive", 0)}', transform=ax.get_yaxis_transform(),
                fontsize=6, va='center', color=DARK_GREY)
        if c: ax.axhline(c - 0.5, color=LIGHT_GREY, lw=0.6)
    refline(ax, x=0, color=DARK_GREY, lw=0.6)
    ax.set_yticks(range(Cn)); ax.set_yticklabels([x["label"] for x in comp], fontsize=6.5); ax.set_ylim(Cn - 0.5, -0.5)
    for t, x in zip(ax.get_yticklabels(), comp): t.set_color('#9AA5AB' if x["technical"] else 'k')
    ax.set_xlabel("Global Moran's I of the cell variate (k-NN, within tissue)", fontsize=8); ax.tick_params(labelsize=7); frame(ax); ax.grid(False)
    legend(fig, names, [Line2D([], [], marker='D', ls='', color='k', markersize=5, label='All tissues (pooled)'),
                        Line2D([], [], color=DARK_GREY, lw=2.2, alpha=0.6, label='Expected from cell-type layout')])
    fig.text(0.99, 0.005, 'Tissues clustered / random / dispersive', fontsize=6, ha='right', color=DARK_GREY)
    fig.tight_layout(); savefig(fig, fpath)

def plot_hotspots(L, T, comp, names, fpath):
    rows = [(c, p) for c, x in enumerate(comp) if not x["technical"] for p in ("+", "-")]
    rng = np.random.default_rng(0)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 0.36 * len(rows) + 1.4), gridspec_kw={"width_ratios": [3, 1.3]})
    vals, labs = [], []
    for c, p in rows:
        d = L[L.component == f'C{c + 1}']; vals.append(100 * d["frac_pos_hotspot" if p == "+" else "frac_neg_hotspot"].values); labs.append(d.label.astype(int).values)
    jitter_rows(ax, vals, labs, [0.85] * len(rows), rng)
    for i, (c, p) in enumerate(rows):
        for lab in (0, 1):
            v = vals[i][labs[i] == lab]
            ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=COLOR[lab], lw=1.6, zorder=4)
        t = T[(T.family == "primary") & (T.component == f'C{c + 1}') & (T.pole == p)]
        if len(t): ax.text(1.01, i, f'δ {t.delta.iloc[0]:+.2f}, q {t.q.iloc[0]:.2g}', transform=ax.get_yaxis_transform(), fontsize=6, va='center',
                           color='k' if t.q.iloc[0] < 0.05 else DARK_GREY, fontweight='bold' if t.q.iloc[0] < 0.05 else 'normal')
        if i and i % 2 == 0: ax.axhline(i - 0.5, color=LIGHT_GREY, lw=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f'C{c + 1} {"+" if p == "+" else "−"}  {comp[c]["poles"][p]}' for c, p in rows], fontsize=6.5)
    for t, (c, p) in zip(ax.get_yticklabels(), rows): t.set_color(POS if p == "+" else NEG)
    ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlabel('Cells in hotspots of the pole (%)', fontsize=8); ax.tick_params(labelsize=7); frame(ax); ax.grid(False)
    named = [c for c, x in enumerate(comp) if not x["technical"]]
    vals2 = [100 * L[L.component == f'C{c + 1}'].frac_outlier.values for c in named]
    labs2 = [L[L.component == f'C{c + 1}'].label.astype(int).values for c in named]
    jitter_rows(ax2, vals2, labs2, [0.85] * len(named), rng)
    ax2.set_yticks(range(len(named))); ax2.set_yticklabels([f'C{c + 1}' for c in named], fontsize=6.5); ax2.set_ylim(len(named) - 0.5, -0.5)
    ax2.set_xlabel('Outlier cells (%; dispersive)', fontsize=8); ax2.tick_params(labelsize=7); frame(ax2); ax2.grid(False)
    legend(fig, names, [Line2D([], [], color='k', lw=1.6, label='label median')])
    fig.tight_layout(); savefig(fig, fpath)

def plot_correlogram(Cg, comp, names, fpath):
    named = [c for c, x in enumerate(comp) if not x["technical"]]
    fig, axes = plt.subplots(2, len(named), figsize=(2.1 * len(named), 4.2), gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    rng = np.random.default_rng(0)
    for j, c in enumerate(named):
        ax, axb = axes[0, j], axes[1, j]
        d = Cg[(Cg.component == f'C{c + 1}') & (Cg.scope == "graph")]
        for (g, lab), s in d.groupby(["graph", "label"]):
            ax.plot(s.distance_um, s.I, color=COLOR[int(lab)], lw=0.5, alpha=0.35)
        for lab in (0, 1):
            s = d[d.label == lab].groupby("lag")[["distance_um", "I"]].median()
            ax.plot(s.distance_um, s.I, color=COLOR[lab], lw=2.0)
        refline(ax, y=0, color=DARK_GREY, lw=0.6)
        ax.set_title(f'C{c + 1}', fontsize=8); ax.tick_params(labelsize=6); frame(ax)
        if j == 0: ax.set_ylabel("Moran's I at distance", fontsize=7)
        ds = d.drop_duplicates("graph")
        for lab in (0, 1):
            v = ds[ds.label == lab].domain_size_um; v = v[np.isfinite(v)]
            axb.scatter(v, lab + rng.uniform(-0.2, 0.2, len(v)), s=8, color=COLOR[lab], linewidths=0)
        axb.set_yticks([0, 1]); axb.set_yticklabels([names[0], names[1]] if j == 0 else ['', ''], fontsize=6); axb.set_ylim(1.6, -0.6)
        axb.set_xlim(ax.get_xlim()); axb.tick_params(labelsize=6); frame(axb)
        axb.set_xlabel('Distance (µm)' if j else 'Distance (µm); below: domain size', fontsize=6.5)
    legend(fig, names, [Line2D([], [], color='k', lw=2.0, label='label median')])
    fig.tight_layout(); savefig(fig, fpath)

def plot_maps(graphs_sel, cells, comp, outlines, fpath):
    named = [c for c, x in enumerate(comp) if not x["technical"]]
    cmap = ListedColormap([LIGHT_GREY, POS, NEG, DARK_GREY])
    fig, axes = plt.subplots(len(graphs_sel), len(named), figsize=(2.0 * len(named), 2.1 * len(graphs_sel) + 0.4), squeeze=False)
    for i, g in enumerate(graphs_sel):
        m = cells["graphs"] == g
        polys = outlines.get(g, list(cells["vertices"][m])) if outlines is not None else None
        for j, c in enumerate(named):
            tissue_map(axes[i, j], cells["category"][m, c].astype(float), cmap, -0.5, 3.5, xy=None if polys is not None else cells["xy"][m], polys=polys,
                       title=(f'C{c + 1}' if i == 0 else None))
        axes[i, 0].set_ylabel(g, fontsize=6.5); axes[i, 0].yaxis.set_visible(True); axes[i, 0].set_yticks([])
    h = [Line2D([], [], marker='s', ls='', color=col, markersize=6, label=lab) for col, lab in
         ((POS, '+ pole hotspot'), (NEG, '− pole hotspot'), (DARK_GREY, 'outlier (dispersive)'), (LIGHT_GREY, 'neither'))]
    fig.legend(handles=h, fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout(); savefig(fig, fpath)

TEST_COLUMNS = 'family component pole name quantity n_1 n_0 mean_label0 mean_label1 delta p censored_label0 censored_label1 q'.split()


def remove_spatial_plots(rd, names):
    for name in names:
        for ext in ('png', 'svg', 'pdf'):
            (Path(rd) / 'plots' / f'{name}.{ext}').unlink(missing_ok=True)


def empty_spatial_outputs(rd):
    """Publish empty tables and cell arrays for a completed zero-component selection."""
    stats_dir = Path(rd) / 'statistics'
    stats_dir.mkdir(exist_ok=True)
    columns = {
        'scca_moran': 'scope component graph label cells I expected z p character se I_layout excess z_layout p_layout q q_layout deviation weighted_mean_I Q Q_df I2 between_tissue_sd median_within_se tissues_above tissues_below',
        'scca_lisa': 'component graph label cells frac_pos_hotspot frac_neg_hotspot frac_outlier',
        'scca_correlogram': 'scope component graph label lag distance_um I domain_size_um',
        'scca_spatial_tests': ' '.join(TEST_COLUMNS),
    }
    for name, fields in columns.items():
        pd.DataFrame(columns=fields.split()).to_csv(stats_dir / f'{name}.csv', index=False)
    empty = np.empty((0, 0))
    np.savez_compressed(stats_dir / 'scca_lisa.npz', graphs=np.array([], dtype=str), vertices=np.array([], dtype=str),
                        local_I=empty, q=empty, category=empty.astype(np.int8))
    remove_spatial_plots(rd, ('scca_moran', 'scca_hotspots', 'scca_correlogram', 'scca_hotspot_maps'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir")
    p.add_argument("--k", type=int, default=6, help="Neighbours of the spatial weights (the model's graph: 6)")
    p.add_argument("--n_perm", type=int, default=199, help="Permutations of the global Moran's I")
    p.add_argument("--n_perm_local", type=int, default=10000, help="Conditional permutations of the local Moran's I (with BH over a tissue's cells, a tissue needs about "
                   "0.4%% of its cells at the two-sided p floor, 2 / (1 + n), before any cell can be called at 10000, 4%% at 999)")
    p.add_argument("--max_hop", type=int, default=10, help="Lags of the correlogram (graph steps)")
    p.add_argument("--states", default="types", help="4_0 cell states (statistics/cell_states_<NAME>.csv) for the layout null; 'none': no layout null")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--maps", nargs='*', default=[], help="Graphs for the hotspot maps (e.g. the 4_4 exemplars)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_summary", action="store_true", help="Do not read 5_7's scca_component_summary.csv: poles named by sign, and every "
                   "component in the primary family (default: stop when the summary is missing or from another fit)")
    add_label_args(p); add_tissue_args(p)
    a = p.parse_args()
    rd = a.reasoning_dir; S = os.path.join(rd, 'statistics')
    names = label_names(a.label_names, rd)
    models = os.path.join(rd, 'models')
    # A zero selection can finish before 5_3 has produced any variates.
    V = None if kept_components(models, 1) == 0 else np.load(os.path.join(S, 'scca_variates.npz'), allow_pickle=True)
    Cn = kept_components(models, V['u'].shape[1]) if V is not None else 0
    if Cn == 0:
        empty_spatial_outputs(rd)
        print('No retained sCCA components. Wrote empty spatial results.')
        raise SystemExit(0)
    signature = str(V['model_sha256']) if 'model_sha256' in V else None
    model_file = Path(models) / 'scca_model.p'
    if model_file.is_file() and (signature is not None or not a.no_summary):
        current = file_digest(model_file)
        if signature is not None and signature != current:
            raise SystemExit('The saved variates belong to a different model. Rerun 5_3 for this fit.')
        signature = current
    if signature is None and not a.no_summary:
        raise SystemExit('Validating this legacy variate file requires the fitted scca_model.p or new variates from 5_3.')
    comp = component_names(rd, Cn, a.no_summary, signature)
    with np.load(os.path.join(rd, 'embeddings', 'cell_embeddings.npz'), allow_pickle=True) as Ce:
        pos = {(str(g), str(v)): xy for g, v, xy in zip(Ce["graphs"], Ce["vertices"], Ce["positions"])}
    lab = pd.read_csv(os.path.join(S, 'scca_graphs.csv')).set_index('graph')['label'].astype(int).to_dict()
    states = None
    if a.states != 'none':
        st = pd.read_csv(os.path.join(S, f'cell_states_{a.states}.csv'), dtype=str)
        states = {(g, v): s for g, v, s in zip(st.graph, st.vertex, st.state)}
    rng = np.random.default_rng(a.seed)
    graphs = np.asarray(V['graphs']).astype(str); verts = np.asarray(V['vertices']).astype(str)
    U = np.asarray(V['u'], dtype=float)[:, :Cn]
    acc = {c: {"num": 0.0, "den": 0.0, "random": 0.0, "layout": 0.0} for c in range(Cn)}
    acc_cg = {c: {"num": np.zeros(a.max_hop), "den": 0.0, "dist": np.zeros(a.max_hop), "nd": np.zeros(a.max_hop)} for c in range(Cn)}
    G_rows, L_rows, C_rows = [], [], []
    loc_I = np.zeros_like(U); loc_q = np.ones_like(U); cat = np.zeros(U.shape, dtype=np.int8); xy_all = np.zeros((len(U), 2))
    for g in sorted(set(graphs), key=natural_key):
        m = np.flatnonzero(graphs == g); n = len(m)
        xy = np.array([pos[(g, v)] for v in verts[m]], dtype=float); xy_all[m] = xy
        A = knn_adjacency(xy, a.k); W = row_standardize(A)
        rings = ring_matrices(A, a.max_hop)
        Rw = [row_standardize(R) for R in rings]
        rdist = [] # mean distance of each lag (um)
        for R in rings:
            i, j = R.nonzero(); rdist.append(float(np.linalg.norm(xy[i] - xy[j], axis=1).mean()) if len(i) else np.nan)
        perms = {"random": permutations(n, None, a.n_perm, rng)}
        if states is not None:
            t = np.array([states.get((g, v), 'unassigned') for v in verts[m]])
            perms["layout"] = permutations(n, [np.flatnonzero(t == k) for k in np.unique(t)], a.n_perm, rng)
        for c in range(Cn):
            z = U[m, c] - U[m, c].mean(); den = float(z @ z)
            if den <= 0: continue
            # 1. global
            num = float(z @ (W @ z)); I = num / den
            nulls = {k: np.asarray((z[P_] * (W @ z[P_])).sum(0)).ravel() for k, P_ in perms.items()}
            e, zz, pr, ch = summarize(I, nulls["random"] / den, a.alpha)
            r = {"scope": "graph", "component": f'C{c + 1}', "graph": g, "label": lab.get(g, -1), "cells": n, "I": I,
                 "expected": -1 / (n - 1), "z": zz, "p": pr, "character": ch, "se": float(np.std(nulls["random"] / den, ddof=1))}
            if "layout" in nulls:
                el, zl, pl, _ = summarize(I, nulls["layout"] / den, a.alpha)
                r.update({"I_layout": el, "excess": I - el, "z_layout": zl, "p_layout": pl})
            G_rows.append(r)
            k_ = acc[c]; k_["num"] += num; k_["den"] += den; k_["random"] = k_["random"] + nulls["random"]
            if "layout" in nulls: k_["layout"] = k_["layout"] + nulls["layout"]
            # 2. local
            zs = z / z.std()
            Ii, lag_, pl_ = lisa(zs, A, a.n_perm_local, rng)
            qv = bh(pl_); cc = categories(zs, lag_, qv, a.alpha)
            loc_I[m, c], loc_q[m, c], cat[m, c] = Ii, qv, cc
            L_rows.append({"component": f'C{c + 1}', "graph": g, "label": lab.get(g, -1), "cells": n,
                           "frac_pos_hotspot": float(np.mean(cc == 1)), "frac_neg_hotspot": float(np.mean(cc == 2)), "frac_outlier": float(np.mean(cc == 3))})
            # 3. correlogram
            Ih = np.array([float(z @ (R @ z)) / den for R in Rw])
            ds = domain_size(Ih, np.array(rdist))
            for h in range(a.max_hop):
                C_rows.append({"scope": "graph", "component": f'C{c + 1}', "graph": g, "label": lab.get(g, -1), "lag": h + 1,
                               "distance_um": rdist[h], "I": Ih[h], "domain_size_um": ds})
            kc = acc_cg[c]; kc["num"] += np.array([float(z @ (R @ z)) for R in Rw]); kc["den"] += den; kc["dist"] += np.nan_to_num(rdist); kc["nd"] += np.isfinite(rdist)
    for c in range(Cn):
        k_ = acc[c]; I = k_["num"] / k_["den"]
        e, zz, pr, ch = summarize(I, k_["random"] / k_["den"], a.alpha)
        r = {"scope": "overall", "component": f'C{c + 1}', "graph": "", "label": "", "cells": int(len(graphs)), "I": I, "expected": 0.0,
             "z": zz, "p": pr, "character": ch}
        if states is not None:
            el, zl, pl, _ = summarize(I, k_["layout"] / k_["den"], a.alpha)
            r.update({"I_layout": el, "excess": I - el, "z_layout": zl, "p_layout": pl})
        G_rows.append(r)
        kc = acc_cg[c]; Ih = kc["num"] / kc["den"]; dist = np.where(kc["nd"] > 0, kc["dist"] / np.maximum(kc["nd"], 1), np.nan); ds = domain_size(Ih, dist)
        for h in range(a.max_hop):
            C_rows.append({"scope": "overall", "component": f'C{c + 1}', "graph": "", "label": "", "lag": h + 1, "distance_um": dist[h],
                           "I": Ih[h], "domain_size_um": ds})
    G = pd.DataFrame(G_rows)
    for c in range(Cn): # per component, BH over the tissues of the global I's p (and of the layout p); the character from q
        d = (G.scope == "graph") & (G.component == f'C{c + 1}')
        G.loc[d, "q"] = bh(G.loc[d, "p"].values)
        if "p_layout" in G: G.loc[d, "q_layout"] = bh(G.loc[d, "p_layout"].values)
        G.loc[d, "character"] = [("clustered" if I > e else "dispersive") if q < a.alpha else "random"
                                 for I, e, q in zip(G.loc[d, "I"], G.loc[d, "expected"], G.loc[d, "q"])]
    for c in range(Cn): # cohort heterogeneity of the per-tissue I (random-effects meta-analysis; the SE from each tissue's random null)
        d = G[(G.scope == "graph") & (G.component == f'C{c + 1}') & (G.se > 0)]
        w = 1 / d.se ** 2; Ib = float((w * d.I).sum() / w.sum()); Q = float((w * (d.I - Ib) ** 2).sum()); df = len(d) - 1
        tau = float(np.sqrt(max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum()))))
        dev = (d.I - Ib) / d.se
        G.loc[d.index, "deviation"] = dev
        o = (G.scope == "overall") & (G.component == f'C{c + 1}')
        G.loc[o, ["weighted_mean_I", "Q", "Q_df", "I2", "between_tissue_sd", "median_within_se", "tissues_above", "tissues_below"]] = \
            [Ib, Q, df, max(0.0, (Q - df) / Q) if Q > 0 else 0.0, tau, float(d.se.median()), int((dev > 2).sum()), int((dev < -2).sum())]
    G = G.sort_values(["scope", "component"], key=lambda x: x.map({"overall": 0, "graph": 1}) if x.name == "scope" else x)
    L = pd.DataFrame(L_rows); Cg = pd.DataFrame(C_rows)
    T = pd.DataFrame(tests(G[G.scope == "graph"], L, Cg[Cg.scope == "graph"].drop_duplicates(["graph", "component"]), comp, states is not None))
    write_csv(os.path.join(S, 'scca_moran.csv'), G, digits=5); write_csv(os.path.join(S, 'scca_lisa.csv'), L, digits=5)
    write_csv(os.path.join(S, 'scca_correlogram.csv'), Cg, digits=5)
    if T.empty:
        pd.DataFrame(columns=TEST_COLUMNS).to_csv(os.path.join(S, 'scca_spatial_tests.csv'), index=False)
    else:
        write_csv(os.path.join(S, 'scca_spatial_tests.csv'), T, digits=5)
    np.savez_compressed(os.path.join(S, 'scca_lisa.npz'), graphs=graphs, vertices=np.asarray(V['vertices']), local_I=loc_I, q=loc_q, category=cat)

    plot_moran(G, comp, names, os.path.join(rd, 'plots', 'scca_moran'))
    if any(not component["technical"] for component in comp):
        plot_hotspots(L, T, comp, names, os.path.join(rd, 'plots', 'scca_hotspots'))
        plot_correlogram(Cg, comp, names, os.path.join(rd, 'plots', 'scca_correlogram'))
        if a.maps:
            miss = [g for g in a.maps if g not in set(graphs)]; assert not miss, f'--maps: unknown graphs {miss}'
            outlines = outlines_for(rd, a) if a.polygons != "off" else None
            plot_maps(a.maps, {"graphs": graphs, "vertices": np.asarray(V['vertices']), "xy": xy_all, "category": cat}, comp, outlines,
                      os.path.join(rd, 'plots', 'scca_hotspot_maps'))

    else:
        remove_spatial_plots(rd, ('scca_hotspots', 'scca_correlogram', 'scca_hotspot_maps'))

    for c in range(Cn):
        o = G[(G.scope == "overall") & (G.component == f'C{c + 1}')].iloc[0]; g = G[(G.scope == "graph") & (G.component == f'C{c + 1}')]
        l = L[L.component == f'C{c + 1}']; ds = Cg[(Cg.scope == "graph") & (Cg.component == f'C{c + 1}')].drop_duplicates("graph").domain_size_um
        cnt = g.character.value_counts(); dm = ds.median()
        print(f'C{c + 1}{" (technical)" if comp[c]["technical"] else ""}: global I {o.I:.3f}' + (f' (layout {o.I_layout:.3f})' if "I_layout" in o else '')
              + f'; tissues clustered {cnt.get("clustered", 0)} / random {cnt.get("random", 0)} / dispersive {cnt.get("dispersive", 0)}; '
              f'hotspots + {100 * l.frac_pos_hotspot.median():.1f}% / - {100 * l.frac_neg_hotspot.median():.1f}%, outliers {100 * l.frac_outlier.median():.1f}% (medians); '
              f'domain size {"beyond the lags" if np.isinf(dm) else f"{dm:.0f} um"} (median; {int(np.isinf(ds).sum())} beyond the lags); heterogeneity I2 {100 * o.I2:.1f}%, '
              f'between-tissue SD {o.between_tissue_sd:.3f} vs within SE {o.median_within_se:.3f}, tissues above / below the mean (2 SE) '
              f'{int(o.tissues_above)} / {int(o.tissues_below)}')
    print(T.round(3).to_string(index=False))
