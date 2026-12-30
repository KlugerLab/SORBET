"""Sparse CCA, step 4: gene-set enrichment of the components (5_2), against the panel.

Per component and side (X: the cell's profile; Y_<block>: the patch columns of one block, e.g. Y_own, Y_hop1, Y_hop2),
the genes are ranked by their structure correlation (5_2 statistics/scca_structure.npz: each gene's within-graph
correlation with its side's variate; dense and stable where the sparse weights pick one of several correlated genes).

Tests (every set restricted to the panel; the background is the panel, never the genome; set and panel symbols both mapped to
the current HGNC symbol, resources/gene_sets/hgnc_symbol_map.tsv, so symbol generations do not matter):
    ranked      the GSEA running-sum enrichment score (weighted Kolmogorov-Smirnov, weight 1) of the set in the ranking:
                p_gene from random gene sets of the same size (the usual competitive null; ignores gene correlation)
                and, with 5_2's null, the same set's ES on the structure correlations of the components fitted to
                spatially permuted data (keeps the genes' correlation and the method's tendencies: is the set more
                enriched, in either direction, than in a component of scrambled tissue?): p_scca_emp, the permutation
                p of |ES| (at least 1 / (B + 1), B the null's permutations: 5_2 --n_null), and q_scca its
                Benjamini-Hochberg q; z_scca (the z of log |ES| against the null's log |ES|) is descriptive only (the
                null's spread is narrow, so its normal tail gives extreme values). A set the null always enriches (a
                property of the method or the panel) gets a high p, not a significant depletion.
                NES = ES / the mean |ES| of the gene null of that sign
    ora_pos / ora_neg   (X only) over-representation of the set among the genes with positive / negative weights in
                the sparse fit (hypergeometric, the panel's genes as the population); with each overlapping gene's
                selection frequency over the CV fold fits
q values: Benjamini-Hochberg within each collection and test, over the kept components and the sides (one family per
collection); the curated
collection counts as two,
curated_primary (the sets listed in --primary, resources/gene_sets/curated/primary.txt) and curated_secondary (the
rest; --primary "" keeps it whole). Figures and the set selection use
q_scca when 5_2's null exists (else the gene-null q), shown down to its floor (fmt_p).

Protein panels (IMC, CODEX): too few markers for set statistics; with --annotation (CSV: marker and one or more category
columns, e.g. resources/marker_categories/imc.csv: lineage, function) the structure correlations are plotted by
category instead, one plot per column (no tests). CosMx: the same plots from resources/marker_categories/cosmx.csv
(lineage and program of each gene by rule from the Human Protein Atlas single-cell data, cosmx_lineage.py), next to the
gene-set tests (--annotation_only: the plots alone).

X: the markers of 5_2's structure correlations (5_1's X, technical channels possibly dropped). Y: the marker columns of
the patch blocks; the learned units of sgcproj (proj<k>|<u>) belong to no gene and are left out.

Colours: positive structure correlations, weights and NES purple, negative green (every figure).

Outputs: statistics/scca_enrichment.csv; plots/scca_enrichment/ (scripts/_enrichment_plots.py for the first two):
    summary_dotplot     sets x (component, side: X, own, 1 hop, 2 hops), rows grouped by collection: the primary
                        sets (curated_primary) always, then per collection the sets with q < --q anywhere (at most 25,
                        lowest q first); colour NES, size -log10 q, outline q < --q
    leading_edge_X_C<c> the component's top sets (q < --q, at most 12; else the 6 of lowest q) x their leading-edge genes
                        (X), with the leading edges' Jaccard index: sets carried by the same genes are one signal
    per component (X)   bars_X_C<c> (top sets by q, NES), genes_X_C<c> (structure correlation vs fold selection
                        frequency), x_vs_y_C<c> (X vs Y gene scatter), running_X_C<c> (running sums of the top sets)
scca_categories_<column>_C<c> (plots/) for --annotation.

Gene sets: resources/gene_sets/ (MSigDB 2024.1.Hs files and the curated sets; their sources are listed there).

Usage (from the repository root):
    python3 scripts/5_4_scca_gene_set_enrichment.py REASONING_DIR [--optional reactome gobp celltypes] [--min_size 4]
        [--primary curated/primary.txt] [--all_components] [--annotation markers.csv [--annotation_only]]
Components: those 5_2 kept (models/scca_selection.json); --all_components: every fitted one, where the components past
the null's (5_2 fits the null on the stable ones) have no q_scca and so no dot in the dot plots (their gene-null q is
in the CSV).
"""
import os, io, csv, json
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import hypergeom

import SORBET.reasoning as reasoning
from SORBET.reasoning.marker_agreement import split_column
from _style import POS, NEG, GDV, DARK_GREY, block_name, SIGNED_CMAP, frame, refline, marker_name, fmt_p, savefig
import _enrichment_plots as EP # summary dot plot, leading-edge overlap (shared with 4_3)

HERE = os.path.dirname(os.path.abspath(__file__))
from SORBET.reasoning.enrichment import COLLECTIONS, PRIMARY, NON_GENES, load_symbol_map, load_collections, read_primary, harmonize, bh, enrichment_scores, running_sum, leading_edge, gene_null

def sign_color(v) -> str:
    return POS if v > 0 else NEG

def swarm_offsets(x: np.ndarray, rows: np.ndarray, min_dx: float, step: float = 0.13, max_off: float = 0.39) -> np.ndarray:
    """Vertical offsets that keep the points of each row (a category) from overlapping: in order of x, each point takes
    the first free slot of 0, +step, -step, +2 step, ... (free: no point of the row within min_dx in x); beyond
    max_off the least crowded slot (a beeswarm, deterministic)
    """
    slots = [0.0] + [s * k * step for k in range(1, int(max_off / step) + 1) for s in (1, -1)]
    off = np.zeros(len(x))
    for r in np.unique(rows):
        idx = np.flatnonzero(rows == r); idx = idx[np.argsort(x[idx], kind='stable')]
        taken = {o: [] for o in slots}
        for i in idx:
            free = [o for o in slots if all(abs(x[i] - xj) >= min_dx for xj in taken[o])]
            o = free[0] if free else min(slots, key=lambda o_: sum(abs(x[i] - xj) < min_dx for xj in taken[o_]))
            taken[o].append(x[i]); off[i] = o
    return off

def repel_labels(ax, x, y, labels, fontsize: float = 6, color: str = DARK_GREY, iters: int = 400, avoid=None):
    """Labels the points (x, y), each offset from its point and pushed apart from the other labels and the labelled
    points (and avoid: further (x, y) points; in display space, from the text sizes measured once) until none overlap,
    kept inside the axes; a thin leader line when a label moved away from its point
    """
    if not len(labels): return []
    fig = ax.figure
    T = [ax.annotate(l, (xi, yi), xytext=(3, 3), textcoords='offset points', fontsize=fontsize, color=color, zorder=5,
                     arrowprops=dict(arrowstyle='-', lw=0.4, color='0.55', shrinkA=0, shrinkB=2)) for l, xi, yi in zip(labels, x, y)]
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    pts = ax.transData.transform(np.c_[x, y]); ab = ax.get_window_extent(r)
    av = np.vstack([pts] + ([ax.transData.transform(np.c_[avoid[0], avoid[1]])] if avoid is not None else []))
    ext = [t.get_window_extent(r) for t in T]
    wh = np.array([[e.width, e.height] for e in ext]); d0 = np.array([[e.x0, e.y0] for e in ext]) - pts - 3 * px # box corner - (point + offset)
    off = np.full((len(T), 2), 3 * px)
    for _ in range(iters):
        lo = pts + off + d0; hi = lo + wh; c = (lo + hi) / 2
        ov = (lo[:, None, 0] < hi[None, :, 0]) & (lo[None, :, 0] < hi[:, None, 0]) & (lo[:, None, 1] < hi[None, :, 1]) & (lo[None, :, 1] < hi[:, None, 1])
        np.fill_diagonal(ov, False)
        d = c[:, None] - c[None]; d[np.abs(d).sum(2) < 0.5] = [0.0, 1.0]
        push = (ov[:, :, None] * d / (np.linalg.norm(d, axis=2, keepdims=True) + 1e-9)).sum(1) * 1.5
        hit = (av[None, :, 0] >= lo[:, None, 0] - 1) & (av[None, :, 0] <= hi[:, None, 0] + 1) & (av[None, :, 1] >= lo[:, None, 1] - 1) & (av[None, :, 1] <= hi[:, None, 1] + 1)
        dp = c[:, None] - av[None]
        push += (hit[:, :, None] * dp / (np.linalg.norm(dp, axis=2, keepdims=True) + 1e-9)).sum(1)
        push[:, 0] += 2 * (lo[:, 0] < ab.x0) - 2 * (hi[:, 0] > ab.x1); push[:, 1] += 2 * (lo[:, 1] < ab.y0) - 2 * (hi[:, 1] > ab.y1)
        if not np.any(push): break
        off += push
    for t, o in zip(T, off):
        t.xyann = tuple(o / px)
        if np.hypot(*(o / px)) < 8: t.arrow_patch.set_visible(False)
    return T

def q_label(r: dict, qkey: str) -> str:
    """'q = 0.012' / 'q < 0.001' at the floor
    """
    t = fmt_p(r[qkey], r.get(qkey + "_floor"))
    return f'q {t}' if t[0] in '<≤' else f'q = {t}'

def side_name(side: str) -> str:
    return 'X (cell)' if side == 'X' else f'Y, {block_name(side[2:]).lower()} (patch)'

def summary_plot(ranked, comps, side_order, qkey: str, qthr: float, primary, set_labels, out_dir: str):
    """The summary dot plot (sets x component and side) of the ranked tests; also --plots_only, from scca_enrichment.csv"""
    columns = [(cpt, side) for cpt in comps for side in side_order]
    cells = {(r["collection"], r["set"], (r["component"], r["side"])): (r["nes"], r[qkey]) for r in ranked}
    fkey = qkey + "_floor"
    fl = [r[fkey] for r in ranked if r.get(fkey) is not None and np.isfinite(r[fkey])]
    floor = min(fl) if fl else 1e-4
    EP.summary_dotplot(cells, EP.select_rows(cells, qthr, primary), columns, ['X (cell)' if sd == 'X' else block_name(sd[2:]) for _, sd in columns],
                       [(cpt, [j for j, (c_, _) in enumerate(columns) if c_ == cpt]) for cpt in comps], SIGNED_CMAP, qthr, floor, 'NES',
                       'Gene-set enrichment per component and side', os.path.join(out_dir, 'summary_dotplot'), set_labels=set_labels)

def plots_only(stats_dir: str, qthr: float, primary, set_labels, out_dir: str):
    """Redraw the summary dot plot from statistics/scca_enrichment.csv (no tests; the other plots need the run)"""
    num = lambda v: float(v) if v not in ("", "nan", "None") else np.nan
    with open(os.path.join(stats_dir, 'scca_enrichment.csv')) as f:
        ranked = [dict(r, nes=num(r["nes"]), q=num(r["q"]), q_scca=num(r["q_scca"]), n_null_scca=num(r["n_null_scca"]))
                  for r in csv.DictReader(f) if r["test"] == "ranked"]
    has_null = any(np.isfinite(r["q_scca"]) and r["n_null_scca"] > 2 for r in ranked)
    qkey = "q_scca" if has_null else "q"
    for r in ranked: r["q_scca_floor"] = 1 / (1 + r["n_null_scca"]) if r["n_null_scca"] > 2 else np.nan
    comps = sorted({r["component"] for r in ranked}, key=lambda c: int(c[1:]))
    side_order = ["X"] + sorted({r["side"] for r in ranked if r["side"].startswith("Y_")}, key=lambda k: (k != "Y_own", k))
    summary_plot(ranked, comps, side_order, qkey, qthr, primary, set_labels, out_dir)
    print(f'summary dot plot redrawn from scca_enrichment.csv ({qkey}) -> {out_dir}')

def plot_enrichment(rows, sides, gsets, smap, a, freq, gene_ok, Cn: int, qkey: str, qthr: float, top_n: int, primary, out_dir: str,
                    set_labels: dict = None):
    """The figures of the ranked tests (qkey: the q used for selection, sizes and labels): the summary dot plot (sets x
    component and side; primary: the primary set names, always shown), and per component (X) the leading-edge
    overlap of the top sets, diverging NES bars, genes (structure correlation vs fold selection frequency), X vs Y genes
    and running sums; signs purple (positive) / green (negative)
    """
    ranked = [r for r in rows if r["test"] == "ranked"]
    comps = [f'C{c + 1}' for c in range(Cn)]
    fkey = qkey + "_floor"
    in_set = lambda genes, r: np.isin(harmonize(genes, smap), gsets[r["collection"]][r["set"]])
    # 1) summary dot plot: sets (grouped by collection; the primary ones always) x component and side
    summary_plot(ranked, comps, ["X"] + [k for k in sides if k.startswith("Y_")], qkey, qthr, primary, set_labels, out_dir)

    gx = sides["X"]["genes"]; gok = np.asarray(gene_ok)
    for c in range(Cn):
        rs = sorted([r for r in ranked if r["side"] == "X" and r["component"] == comps[c] and np.isfinite(r["nes"])], key=lambda r: (np.nan_to_num(r[qkey], nan=2.0), -abs(r["nes"]))) # NaN q last
        if not rs: continue
        # 2) leading-edge overlap: the sets with q < qthr (at most 12), else the 6 of lowest q
        sig = [r for r in rs if r[qkey] < qthr][:12]
        le_sets = sig or [r for r in rs if np.isfinite(r[qkey])][:6]
        EP.leading_edge_panel([dict(collection=r["collection"], name=(set_labels or {}).get(r["set"], r["set"]), members=[g for g, m in zip(gx, in_set(gx, r)) if m],
                                    leading=r["genes"].split(), text=f'NES {r["nes"]:.2f}, {q_label(r, qkey)}') for r in le_sets],
                              dict(zip(gx, sides["X"]["scores"][c])), SIGNED_CMAP, 'Structure\ncorrelation (X)',
                              f'{comps[c]}: leading edges of the ' + (f'sets with q < {qthr:g}' if sig else f'{len(le_sets)} sets of lowest q (none with q < {qthr:g})'),
                              os.path.join(out_dir, f'leading_edge_X_{comps[c]}'))
        # 3) diverging bars: the top sets by q, NES signed; q and leading-edge genes on the other side of zero
        top = sorted(rs[:top_n], key=lambda r: r["nes"])
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(top) + 1.1), constrained_layout=True)
        ax.barh(range(len(top)), [r["nes"] for r in top], color=[sign_color(r["nes"]) for r in top], height=0.7, zorder=3)
        for i, r in enumerate(top):
            txt = (q_label(r, qkey) + '  ' + ' '.join(r["genes"].split()[:5]))[:60]
            ax.annotate(txt, (0, i), xytext=(4 if r["nes"] < 0 else -4, 0), textcoords='offset points', ha='left' if r["nes"] < 0 else 'right',
                    va='center', fontsize=5.5, color=DARK_GREY)
        L = max(abs(r["nes"]) for r in top) * 1.12
        ax.set_xlim(-L, L); ax.set_ylim(-0.6, len(top) - 0.4); refline(ax, x=0); frame(ax)
        ax.set_yticks(range(len(top))); ax.set_yticklabels([r["set"][:50] for r in top], fontsize=6)
        ax.set_xlabel('Normalized enrichment score (X)'); ax.set_title(f'{comps[c]}: top sets (text: q{" (sCCA null)" if qkey == "q_scca" else " (gene null)"}, leading edge)', fontsize=8)
        savefig(fig, os.path.join(out_dir, f'bars_X_{comps[c]}'))
        # 4) genes: structure correlation vs selection frequency; the top 3 sets' genes by marker shape, sign-coloured
        sc = sides["X"]["scores"][c]
        yv = freq[c][gok] if freq is not None and len(freq) > c else np.abs(a[c][gok])
        fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
        ax.scatter(sc, yv, s=6, c=[sign_color(v) for v in sc], alpha=0.35, edgecolors='none', zorder=2)
        h = list()
        for r, mk in zip(rs[:3], ('o', 's', '^')):
            mem = in_set(gx, r)
            ax.scatter(sc[mem], yv[mem], s=20, marker=mk, c=[sign_color(v) for v in sc[mem]], edgecolors='k', linewidths=0.3, zorder=3)
            h.append(Line2D([], [], ls='', marker=mk, ms=5, mfc='white', mec='k', label=r["set"][:45]))
        top12 = np.argsort(-np.abs(sc))[:12]
        lim = max(np.abs(sc).max(), 1e-3) * 1.25; ax.set_xlim(-lim, lim); refline(ax, x=0); frame(ax)
        ax.set_ylim(-0.05 * max(yv.max(), 1e-3), 1.12 * max(yv.max(), 1e-3))
        repel_labels(ax, sc[top12], yv[top12], [gx[j] for j in top12], avoid=(sc, yv))
        ax.set_xlabel('Structure correlation (X)'); ax.set_ylabel('Selection frequency over folds' if freq is not None else '|Canonical weight|')
        if h: ax.legend(handles=h, fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
        ax.set_title(f'{comps[c]}: genes (purple positive, green negative; outlined: the top sets)', fontsize=9)
        savefig(fig, os.path.join(out_dir, f'genes_X_{comps[c]}'))
        # 5) X vs Y genes (cell profile vs patch block); the top set's genes purple
        ysides = [k for k in sides if k.startswith('Y_') and set(sides[k]["genes"]) & set(gx)][:3]
        if ysides:
            fig, axes = plt.subplots(1, len(ysides), figsize=(4.2 * len(ysides), 4.6), squeeze=False, constrained_layout=True)
            for ax, ys in zip(axes[0], ysides):
                yd = dict(zip(sides[ys]["genes"], sides[ys]["scores"][c]))
                common = [g for g in gx if g in yd]
                xv, yv2 = np.array([sc[gx.index(g)] for g in common]), np.array([yd[g] for g in common])
                ax.scatter(xv, yv2, s=5, color=GDV["grey"], alpha=0.6, edgecolors='none', zorder=2)
                mem = in_set(common, rs[0])
                ax.scatter(xv[mem], yv2[mem], s=12, color=POS, edgecolors='none', zorder=3, label=rs[0]["set"][:45])
                refline(ax, x=0, y=0); frame(ax)
                lx_, ly_ = max(np.abs(xv).max(), 1e-3) * 1.25, max(np.abs(yv2).max(), 1e-3) * 1.25
                ax.set_xlim(-lx_, lx_); ax.set_ylim(-ly_, ly_)
                top10 = np.argsort(-(np.abs(xv) + np.abs(yv2)))[:10]
                repel_labels(ax, xv[top10], yv2[top10], [common[j] for j in top10], avoid=(xv, yv2))
                ax.set_xlabel('Structure correlation, X (cell)'); ax.set_ylabel(f'Structure correlation, {side_name(ys)}'); ax.set_title(comps[c], fontsize=9)
            axes[0][0].legend(fontsize=6, frameon=False, loc='upper left', bbox_to_anchor=(0.0, -0.13))
            savefig(fig, os.path.join(out_dir, f'x_vs_y_{comps[c]}'))
        # 6) running sums of the top 4 sets (the line coloured by the sign of the NES)
        nr = min(4, len(rs))
        fig, axes = plt.subplots(1, nr, figsize=(3.6 * nr, 3.1), squeeze=False, constrained_layout=True)
        for ax, r in zip(axes[0], rs[:4]):
            mem = in_set(gx, r)
            run, order = running_sum(sc, mem)
            ax.plot(run, color=sign_color(r["nes"]), lw=1.2, zorder=3); refline(ax, y=0); frame(ax)
            ax.vlines(np.where(mem[order])[0], -0.08 * max(abs(run).max(), 1e-3) - 0.02, -0.02, color=DARK_GREY, lw=0.5)
            ax.set_title(f'{r["set"][:35]}\nNES {r["nes"]:.2f}, {q_label(r, qkey)}', fontsize=7); ax.set_xlabel('Gene rank (X)')
        axes[0][0].set_ylabel('Running enrichment score')
        savefig(fig, os.path.join(out_dir, f'running_X_{comps[c]}'))

def kept_components(model_dir: str, n_fitted: int, all_components: bool) -> int:
    """The components 5_2 kept (SORBET.reasoning.kept_components), with a message; stops if none was kept
    """
    n = reasoning.kept_components(model_dir, n_fitted, all_components)
    if not all_components: print(f'{n} of {n_fitted} components kept by 5_2 (--all_components: every one)')
    if n == 0: raise SystemExit('no component kept by 5_2 (scca_null.csv: p and stability); --all_components to analyse every fitted one')
    return n

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--gene_sets", type=str, default=os.path.join(os.path.dirname(HERE), "resources", "gene_sets"))
    parser.add_argument("--collections", nargs='+', default=["hallmark", "curated"], choices=list(COLLECTIONS))
    parser.add_argument("--optional", nargs='*', default=[], choices=["reactome", "gobp", "celltypes"], help="Added to --collections")
    parser.add_argument("--primary", type=str, default=PRIMARY, help='Curated sets tested as curated_primary (names file, relative to --gene_sets; "" for none)')
    parser.add_argument("--min_size", type=int, default=4, help="Minimum panel genes per set (4: the CosMx panel keeps 4 genes of several curated sets)")
    parser.add_argument("--max_size", type=int, default=300)
    parser.add_argument("--n_gene_perm", type=int, default=5000, help="Random sets per set size (the gene null)")
    parser.add_argument("--q", type=float, default=0.05, help="Significance for the plots")
    parser.add_argument("--top_n", type=int, default=12, help="Sets per component in the bar plots")
    parser.add_argument("--annotation", type=str, default=None, help="CSV marker,<category columns> (protein panels: category plots)")
    parser.add_argument("--annotation_only", action="store_true", help="Only the --annotation category plots (no gene-set tests; e.g. CosMx "
                        "with resources/marker_categories/cosmx.csv, whose gene sets were tested on their own)")
    parser.add_argument("--annotation_columns", nargs='*', default=None,
            help="Category columns to plot (default: lineage and function if present, else every column but marker / note)")
    parser.add_argument("--all_components", action="store_true", help="Every fitted component (default: those 5_2 kept, models/scca_selection.json)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plots_only", action="store_true", help="Only redraw the summary dot plot from statistics/scca_enrichment.csv (no tests)")
    opts = parser.parse_args()
    rng = np.random.default_rng(opts.seed)

    record = reasoning.load_data_split_record(opts.reasoning_dir)
    if opts.plots_only:
        fp = os.path.join(opts.gene_sets, 'set_labels.csv')
        with open(fp) if os.path.exists(fp) else io.StringIO("set,label\n") as f: short = {r["set"]: r["label"] for r in csv.DictReader(f)}
        plots_only(record.statistics_dir, opts.q, read_primary(os.path.join(opts.gene_sets, opts.primary)) if opts.primary else [], short,
                   os.path.join(record.plots_dir, 'scca_enrichment'))
        raise SystemExit(0)
    S = np.load(os.path.join(record.statistics_dir, 'scca_structure.npz'))
    markers, ycols = [str(m) for m in S["markers"]], [str(c) for c in S["ycols"]]
    Cn = kept_components(record.model_dir, len(S["sx"]), opts.all_components)
    sx, sy = S["sx"][:Cn], S["sy"][:Cn]
    a = reasoning.load_cca_model(os.path.join(record.model_dir, 'scca_model.p')).canonical_weight_vectors[0][:Cn]
    fold_fp, null_fp = os.path.join(record.statistics_dir, 'scca_fold_loadings.npz'), os.path.join(record.statistics_dir, 'scca_null.npz')
    freq = None
    if os.path.exists(fold_fp):
        FA = np.load(fold_fp)["a"][:, :Cn] # K x C x markers, NaN where a fold did not fit the component
        fitted = ~np.isnan(FA).all(2, keepdims=True)
        with np.errstate(invalid='ignore'): freq = ((FA != 0) & fitted).sum(0) / fitted.sum(0) # C x markers, over the fitted folds
    N = np.load(null_fp) if os.path.exists(null_fp) else None
    has_null = N is not None and "null_sx" in N.files and np.isfinite(N["null_sx"]).any()
    print(f'{Cn} components, {len(markers)} markers, {len(ycols)} patch columns; fold frequencies: {freq is not None}; sCCA null: {has_null}')
    out_dir = os.path.join(record.plots_dir, 'scca_enrichment')

    # sides: X, and Y per block (gene -> column)
    gene_ok = [not m.startswith(NON_GENES) for m in markers]
    sides = {"X": {"genes": [m for m, k in zip(markers, gene_ok) if k], "scores": sx[:, gene_ok],
                   "null": N["null_sx"][:, :Cn][:, :, gene_ok] if has_null else None}}
    blocks = defaultdict(list)
    for j, col in enumerate(ycols):
        mk, blk = split_column(col)
        if mk is not None and not mk.startswith(NON_GENES): blocks[blk].append((mk, j)) # learned units (sgcproj proj<k>|<u>) are no genes
    for blk, lst in blocks.items():
        idx = [j for _, j in lst]
        sides[f'Y_{blk}'] = {"genes": [mk for mk, _ in lst], "scores": sy[:, idx], "null": N["null_sy"][:, :Cn][:, :, idx].astype(float) if has_null else None}

    # protein panels: category plots, one per annotation column
    if opts.annotation:
        with open(opts.annotation) as f: ann = list(csv.DictReader(f))
        cols = opts.annotation_columns or ([k for k in ("lineage", "function") if k in ann[0]] or [k for k in ann[0] if k not in ("marker", "note")])
        panels = [k for k in sides if k == "X" or k.startswith("Y_")]
        for colname in cols:
            cat = {r["marker"]: r[colname] for r in ann}
            cats = sorted({cat.get(x, 'unannotated') for side in panels for x in sides[side]["genes"]})
            for c in range(Cn):
                fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 1, 0.55 * len(cats) + 1.4), sharey=True, squeeze=False,
                                         constrained_layout=True)
                for ax, side in zip(axes[0], panels):
                    g, sc_ = sides[side]["genes"], sides[side]["scores"][c]
                    thr = np.sort(np.abs(sc_))[-min(5, len(sc_))]
                    lim = max(np.abs(sc_).max(), 1e-3) * 1.35
                    row = np.array([cats.index(cat.get(x, 'unannotated')) for x in g], dtype=float)
                    yy = row + swarm_offsets(sc_, row, 0.045 * lim) # points of a category side by side, not on top of each other
                    ax.scatter(sc_, yy, s=14 if len(sc_) <= 150 else 6, c=[sign_color(v) for v in sc_], edgecolors="none", zorder=3)
                    ax.set_xlim(-lim, lim); ax.set_ylim(len(cats) - 0.4, -0.6)
                    refline(ax, x=0); frame(ax)
                    top = np.flatnonzero(np.abs(sc_) >= thr)
                    repel_labels(ax, sc_[top], yy[top], [marker_name(g[j]) for j in top], avoid=(sc_, yy)) # clear of every point
                    ax.set_yticks(range(len(cats))); ax.set_yticklabels([t[:1].upper() + t[1:] for t in cats], fontsize=7)
                    ax.set_title(f'C{c + 1}: {side_name(side)}', fontsize=9); ax.set_xlabel('Structure correlation')
                fig.suptitle(colname.capitalize(), fontsize=9)
                savefig(fig, os.path.join(record.plots_dir, f'scca_categories_{colname}_C{c + 1}'))

    if opts.annotation_only:
        print('category plots written (--annotation_only: no gene-set tests)'); raise SystemExit(0)

    # gene sets
    collections = list(dict.fromkeys(opts.collections + opts.optional))
    smap = load_symbol_map(opts.gene_sets) # previous / alias -> current HGNC symbol, applied to the sets and the panel alike
    gsets = load_collections(opts.gene_sets, collections, smap, opts.primary) # curated split into primary / secondary
    rows = list()
    for side, sd in sides.items():
        upper = harmonize(sd["genes"], smap)
        moved = sorted(f'{g} -> {h}' for g, h in zip(sd["genes"], upper) if g.upper() != h)
        if moved: print(f'{side}: {len(moved)} panel symbols read as their HGNC symbol: ' + ', '.join(moved))
        for col, sets in gsets.items():
            members = {name: np.isin(upper, genes) for name, genes in sets.items()}
            members = {k: v for k, v in members.items() if opts.min_size <= v.sum() <= opts.max_size}
            if not members: continue
            names = sorted(members); M = np.stack([members[k] for k in names])
            for c in range(Cn):
                sc = sd["scores"][c]
                if not np.isfinite(sc).all(): continue
                es = enrichment_scores(sc, M)
                cache, recs = dict(), list()
                null_es = None
                if sd["null"] is not None and c < sd["null"].shape[1]: # past 5_2's null components: gene null only
                    ns = sd["null"][:, c]; ns = ns[np.isfinite(ns).all(1)]
                    null_es = np.stack([enrichment_scores(v, M) for v in ns], 1) if len(ns) else None # sets x B
                B = null_es.shape[1] if null_es is not None else 0
                for k, name in enumerate(names):
                    gn = gene_null(sc, int(M[k].sum()), opts.n_gene_perm, rng, cache)
                    same = gn[gn >= 0] if es[k] >= 0 else gn[gn < 0]
                    nes = es[k] / max(np.mean(np.abs(same)), 1e-12) if len(same) else np.nan
                    p_gene = (1 + np.sum(np.abs(same) >= abs(es[k]))) / (1 + len(same)) if len(same) else np.nan
                    z_scca = p_emp = np.nan
                    if B > 2:
                        na = np.log(np.maximum(np.abs(null_es[k]), 1e-12)) # descriptive z only
                        z_scca = (np.log(max(abs(es[k]), 1e-12)) - na.mean()) / max(na.std(ddof=1), 1e-12)
                        p_emp = (1 + np.sum(np.abs(null_es[k]) >= abs(es[k]))) / (1 + B)
                    le = leading_edge(sc, M[k], sd["genes"], es[k])
                    recs.append(dict(component=f'C{c + 1}', side=side, collection=col, set=name, test='ranked', size=int(M[k].sum()),
                            es=es[k], nes=nes, p=p_gene, q_floor=1 / (1 + opts.n_gene_perm), z_scca=z_scca, p_scca_emp=p_emp,
                            n_null_scca=B if B > 2 else 0, q_scca_floor=1 / (1 + B) if B > 2 else np.nan, genes=' '.join(le)))
                if side == "X":
                    sel = a[c][np.asarray(gene_ok)] if len(a) > c else np.zeros(len(sc))
                    fq = freq[c][np.asarray(gene_ok)] if freq is not None and len(freq) > c else None
                    Np = len(sc)
                    for test, chosen in (('ora_pos', sel > 0), ('ora_neg', sel < 0)):
                        n = int(chosen.sum())
                        if n == 0: continue
                        for k, name in enumerate(names):
                            K_, ov = int(M[k].sum()), M[k] & chosen
                            kk = int(ov.sum())
                            p = hypergeom.sf(kk - 1, Np, K_, n) if kk > 0 else 1.0
                            g_ov = [sd["genes"][j] + (f'({fq[j]:.1f})' if fq is not None else '') for j in np.where(ov)[0]]
                            recs.append(dict(component=f'C{c + 1}', side=side, collection=col, set=name, test=test, size=K_,
                                    es=kk / max(n, 1), nes=(kk / n) / (K_ / Np), p=p, q_floor=None, z_scca=np.nan, p_scca_emp=np.nan,
                                    n_null_scca=0, q_scca_floor=np.nan, genes=' '.join(g_ov)))
                rows.extend(recs)
    # q values: one Benjamini-Hochberg family per collection and test, over the components and sides (module docstring)
    for col in sorted({r["collection"] for r in rows}):
        for test in ('ranked', 'ora_pos', 'ora_neg'):
            rr = [r for r in rows if r["collection"] == col and r["test"] == test]
            for r, q in zip(rr, bh([r["p"] for r in rr])): r["q"] = q
            for r, q in zip(rr, bh([r["p_scca_emp"] for r in rr])): r["q_scca"] = q
    if not rows:
        print('no gene set with enough panel genes (protein panel? use --annotation); nothing to test'); raise SystemExit(0)

    fields = ["component", "side", "collection", "set", "test", "size", "es", "nes", "p", "q", "p_scca_emp", "q_scca", "n_null_scca", "z_scca", "genes"]
    with open(os.path.join(record.statistics_dir, 'scca_enrichment.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows: w.writerow({k: (f'{r[k]:.4g}' if isinstance(r[k], float) else r[k]) for k in fields})
    qkey = "q_scca" if has_null else "q" # the q of the figures: the sCCA null's permutation q when available
    print(f'{len(rows)} tests -> statistics/scca_enrichment.csv; plots use {qkey}')
    primary = read_primary(os.path.join(opts.gene_sets, opts.primary)) if opts.primary else []
    fp = os.path.join(opts.gene_sets, 'set_labels.csv') # short readable names (set, label), as 4_3; sets without one keep their name
    with open(fp) if os.path.exists(fp) else io.StringIO("set,label\n") as f: short = {r["set"]: r["label"] for r in csv.DictReader(f)}
    plot_enrichment(rows, sides, gsets, smap, a, freq, gene_ok, Cn, qkey, opts.q, opts.top_n, primary, out_dir, set_labels=short)
    print(f'plots in {out_dir}')
