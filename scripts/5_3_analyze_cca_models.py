"""Sparse CCA, step 3: the fitted components (5_2) per patient, against response, and against the model.

Per graph (one pass over the graphs and draws; SORBET.reasoning.graph_variates): each cell's X variate u (its profile)
and Y variate v (the mean over draws of the patch containing it), and the within-graph correlation rho_g of the paired
variates (the coupling of the component in that tissue).

Outputs (the reasoning directory):
    statistics/scca_variates.npz        per cell: graphs, vertices, u, v (cells x components)
    statistics/scca_graphs.csv          per graph: label, cells, per component rho_g and the mean u / v
    statistics/scca_response.csv        per component and quantity (rho, mean u, mean v): mean per label, AUROC (label 1
                                        high) with its stratified bootstrap 95% CI (--n_boot; units resampled within each
                                        label), Mann-Whitney p, label-permutation p and its Benjamini-Hochberg q (the
                                        family: every component and quantity); per graph, or per --groups group (the mean
                                        of its graphs; e.g. one patient's ROIs)
    statistics/scca_head_alignment.csv  per component: correlation of the Y loadings b with the head weights w over all
                                        patch columns and per block, and the overlap of their top-20 columns
    plots/scca_loadings_C<c>        the largest canonical weights per side (X: the cell's markers; Y: patch columns),
                                    positive purple, negative green
    plots/scca_maps/<graph>         u and v (centred within the graph) of the first components on the tissue (cell
                                    outlines when the locations hold them: CosMx; else points), with the coupling rho
X is 5_1's (the markers in scca_stats.npz; dropped technical channels get a zero weight when the variates are computed
from the model's inputs).

Statistics across graphs treat graphs (or groups) as the units; with few patients they are descriptive.

Components: those 5_2 kept (models/scca_selection.json; --all_components: every fitted one). --plots_only redraws the
loadings and maps from the saved outputs (scca_variates.npz, scca_graphs.csv, 2_2's cell file for the positions): no
model, graphs or tests.

Usage (from the repository root):
    python3 scripts/5_3_analyze_cca_models.py REASONING_DIR [--groups graph_groups.csv] [--max_graphs 8] [--map_components 2]
        [--label_names NAME0 NAME1] [--polygons auto|on|off] [--all_components] [--plots_only]
"""
import os, json, re, csv
from types import SimpleNamespace
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

import SORBET.reasoning as reasoning
from SORBET.data_handling import file_digest
from SORBET.reasoning.marker_agreement import split_column
from _style import POS, NEG, SIGNED_CMAP, frame, refline, marker_name, tissue_map, display_extent, add_label_args, label_names, add_tissue_args, \
        outlines_for, savefig

def auroc(v: np.ndarray, y: np.ndarray) -> float:
    """P(value of a label-1 unit > that of a label-0 unit), ties 1/2
    """
    p, n = v[y == 1], v[y == 0]
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / max(len(p) * len(n), 1))

def auroc_ci(v: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Percentile 95% CI of the AUROC over bootstrap draws of the units within each label
    """
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(i1) or not len(i0) or n_boot <= 0: return np.nan, np.nan
    b = [auroc(np.concatenate([v[rng.choice(i1, len(i1))], v[rng.choice(i0, len(i0))]]), np.r_[np.ones(len(i1)), np.zeros(len(i0))])
         for _ in range(n_boot)]
    return tuple(np.percentile(b, [2.5, 97.5]))

def response_tests(v: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator):
    """Mean per label, AUROC, Mann-Whitney p and the two-sided label-permutation p of |AUROC - 0.5|
    """
    a = auroc(v, y)
    mw = mannwhitneyu(v[y == 1], v[y == 0]).pvalue if min((y == 1).sum(), (y == 0).sum()) > 0 else np.nan
    null = np.array([auroc(v, rng.permutation(y)) for _ in range(n_perm)])
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(a - 0.5) - 1e-12)) / (1 + n_perm)
    return v[y == 0].mean(), v[y == 1].mean(), a, mw, p

def graph_title(name: str) -> str:
    """A graph's display name: the file stem without a trailing _label_<k> (CODEX names carry the label)
    """
    return re.sub(r'_label_\d+$', '', name)

def plot_loadings(a_c: np.ndarray, b_c: np.ndarray, markers, ycols, top_k: int, comp: str, fpath: str):
    """The top_k nonzero canonical weights per side (by |weight|), positive purple, negative green
    """
    sel = [[i for i in np.argsort(-np.abs(v))[:top_k] if v[i] != 0][::-1] for v in (a_c, b_c)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.24 * max(len(sel[0]), len(sel[1]), 3) + 1.3), constrained_layout=True)
    for ax, vec, names, title, idx in ((axes[0], a_c, markers, 'Cell profile (X)', sel[0]), (axes[1], b_c, ycols, 'Patch (Y)', sel[1])):
        ax.barh(range(len(idx)), vec[idx], color=[POS if vec[i] > 0 else NEG for i in idx], height=0.7)
        ax.set_yticks(range(len(idx))); ax.set_yticklabels([marker_name(names[i]) for i in idx], fontsize=7)
        ax.set_ylim(-0.6, max(len(idx), 1) - 0.4); refline(ax, x=0); frame(ax)
        lim = max(np.abs(vec[idx]).max(initial=0), 1e-12) * 1.08; ax.set_xlim(-lim, lim)
        ax.set_xlabel('Canonical weight'); ax.set_title(f'{comp}: {title}', fontsize=9)
    savefig(fig, fpath)

def plot_variate_maps(Vg: dict, mc: int, title: str, fpath: str, xy=None, polys=None):
    """u and v (centred) of the first mc components on the tissue (outlines or points), SIGNED_CMAP, symmetric limits
    at the 99th percentile of |value|; the panel titles carry the within-graph coupling rho
    """
    w, h = display_extent(xy, polys) # as drawn (CODEX's cores tiled into a grid)
    wide = w / h > 2 # wide tissues: one panel per row
    pw = 8.0 if wide else 3.0; ph = float(np.clip(pw * h / w, 0.8, 5.0))
    nr, nc = (2 * mc, 1) if wide else (mc, 2)
    fig, axes = plt.subplots(nr, nc, figsize=(nc * pw + 1.4 * nc, nr * (ph + 0.5) + 0.4), squeeze=False, constrained_layout=True)
    axes = axes.reshape(mc, 2)
    for c in range(mc):
        for j, (key, name) in enumerate((("u", "cell (u)"), ("v", "patch (v)"))):
            vals = Vg[key][:, c] - Vg[key][:, c].mean()
            lim = float(np.percentile(np.abs(vals), 99)) or 1.0
            m = tissue_map(axes[c, j], vals, SIGNED_CMAP, -lim, lim, xy=xy, polys=polys,
                           title=f'C{c + 1} {name}' + (f', ρ = {Vg["rho"][c]:.2f}' if j == 0 else ''))
            axes[c, j].title.set_fontsize(8)
            cb = fig.colorbar(m, ax=axes[c, j], shrink=0.8, pad=0.02); cb.set_label(f'{key} (centred)', fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    savefig(fig, fpath)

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
    parser.add_argument("--groups", type=str, default=None, help="CSV graph,group: response tests per group (mean of its graphs)")
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--n_boot", type=int, default=2000, help="Bootstrap draws of the AUROC CIs")
    parser.add_argument("--top_k", type=int, default=15, help="Loadings shown per side")
    parser.add_argument("--max_graphs", type=int, default=8, help="Graphs with variate maps (half per label; 0: all)")
    parser.add_argument("--map_components", type=int, default=2)
    parser.add_argument("--all_components", action="store_true", help="Every fitted component (default: those 5_2 kept, models/scca_selection.json)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plots_only", action="store_true", help="Redraw the loadings and maps from the saved outputs (scca_variates.npz, "
                        "scca_graphs.csv, 2_2's cell file for the positions): no model, graphs or tests")
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    add_label_args(parser); add_tissue_args(parser)
    opts = parser.parse_args()
    lname = label_names(opts.label_names, opts.reasoning_dir)
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(opts.seed)

    record = reasoning.load_data_split_record(opts.reasoning_dir)
    _, meta = reasoning.load_statistics(os.path.join(record.model_dir, 'scca_stats.npz'))
    draws, y_key = int(meta["draws"]), str(meta["y_key"])
    markers, ycols = [str(m) for m in meta["markers"]], [str(c) for c in meta["ycols"]]
    x_index = np.asarray(meta["x_index"]) if "x_index" in meta else np.arange(len(markers)) # X columns of the model's input (5_1)
    cca = reasoning.load_cca_model(os.path.join(record.model_dir, 'scca_model.p'))
    a, b = cca.canonical_weight_vectors
    Cn = kept_components(record.model_dir, len(a), opts.all_components)
    a, b = a[:Cn], b[:Cn]
    ids = [str(g) for g in meta["graphs"]]
    outlines = outlines_for(opts.reasoning_dir, opts)
    if opts.plots_only: # the figures from the saved outputs
        for c in range(Cn): plot_loadings(a[c], b[c], markers, ycols, opts.top_k, f'C{c + 1}', os.path.join(record.plots_dir, f'scca_loadings_C{c + 1}'))
        Z = np.load(os.path.join(record.statistics_dir, 'scca_variates.npz'), allow_pickle=True)
        G = {r["graph"]: r for r in csv.DictReader(open(os.path.join(record.statistics_dir, 'scca_graphs.csv')))}
        if Z["u"].shape[1] < Cn: print(f'the saved variates have {Z["u"].shape[1]} components (the full run\'s): {Z["u"].shape[1]} shown'); Cn = Z["u"].shape[1]
        with np.load(record.cell_embedding_file, allow_pickle=True) as Ce: # 2_2's cell file: the positions only
            pos = {(str(g), str(v)): p for g, v, p in zip(Ce["graphs"], Ce["vertices"], Ce["positions"])}
        zg = Z["graphs"].astype(str)
        lab = np.array([int(G[gf.rsplit('.', 1)[0]]["label"]) for gf in ids])
        chosen = ids if opts.max_graphs <= 0 else [g for lv in (1, 0) for g in [x for x, l in zip(ids, lab) if l == lv][:max(1, opts.max_graphs // 2)]]
        mc = min(opts.map_components, Cn)
        for gf in chosen:
            stem = gf.rsplit('.', 1)[0]; m = zg == stem
            verts = [str(v) for v in Z["vertices"][m]]
            Vg = {"u": Z["u"][m][:, :Cn], "v": Z["v"][m][:, :Cn], "rho": [float(G[stem][f'rho_C{c + 1}']) for c in range(Cn)]}
            plot_variate_maps(Vg, mc, f'{graph_title(stem)} ({lname[int(G[stem]["label"])]})', os.path.join(record.plots_dir, 'scca_maps', stem),
                    xy=np.array([pos[(stem, v)] for v in verts]), polys=outlines.get(gf, list(Z["vertices"][m])))
        print(f'plots redrawn in {record.plots_dir} (loadings, {len(chosen)} maps)'); raise SystemExit(0)
    model, graphs, info, _ = reasoning.load_combined(opts.reasoning_dir, device, dict(graphs_dirpath=opts.graphs_dirpath,
            locations=opts.locations, learning_dirpath=opts.learning_dirpath))
    model = model.to(device).eval()
    assert reasoning.column_names(model, graphs.markers) == ycols and [str(graphs.markers[j]) for j in x_index] == markers, \
            'model / statistics mismatch (rerun 5_1 and 5_2)'
    a_in = np.zeros((Cn, len(graphs.markers))); a_in[:, x_index] = a # on the model's input (dropped markers: weight 0)
    hw = model.head.weight[0].detach().cpu().numpy()
    labels = {gf: graphs.label(gf) for gf in ids}

    # variates per graph
    V = reasoning.graph_variates(SimpleNamespace(canonical_weight_vectors=(a_in, b)), model, graphs, ids, range(draws), device, y_key)
    np.savez(os.path.join(record.statistics_dir, 'scca_variates.npz'),
            model_sha256=file_digest(os.path.join(record.model_dir, 'scca_model.p')),
            graphs=np.concatenate([np.full(V[gf]["n_cells"], gf.rsplit('.', 1)[0]) for gf in ids]),
            vertices=np.concatenate([np.asarray(graphs.vertex_ids[gf]) for gf in ids]),
            u=np.vstack([V[gf]["u"] for gf in ids]), v=np.vstack([V[gf]["v"] for gf in ids]))
    with open(os.path.join(record.statistics_dir, 'scca_graphs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["graph", "label", "n_cells"] + [f'{q}_C{c + 1}' for c in range(Cn) for q in ("rho", "mean_u", "mean_v")])
        for gf in ids:
            w.writerow([gf.rsplit('.', 1)[0], labels[gf], V[gf]["n_cells"]] + [f'{x:.5f}' for c in range(Cn)
                    for x in (V[gf]["rho"][c], V[gf]["u"][:, c].mean(), V[gf]["v"][:, c].mean())])

    # response: per graph, or per group
    unit_of = {gf: gf.rsplit('.', 1)[0] for gf in ids}
    if opts.groups:
        with open(opts.groups) as f: g = {r["graph"]: r["group"] for r in csv.DictReader(f)}
        reasoning.niches.check_groups(sorted(unit_of.values()), g, opts.groups)
        unit_of = {gf: g.get(u, u) for gf, u in unit_of.items()}
    units = sorted(set(unit_of.values()))
    members = defaultdict(list)
    for gf in ids: members[unit_of[gf]].append(gf)
    y = np.array([labels[members[u][0]] for u in units])
    assert all(labels[gf] == labels[members[u][0]] for u in units for gf in members[u]), 'labels differ within a group'
    res = []
    for c in range(Cn):
        for q, fn in (("rho", lambda gf: V[gf]["rho"][c]), ("mean_u", lambda gf: V[gf]["u"][:, c].mean()), ("mean_v", lambda gf: V[gf]["v"][:, c].mean())):
            vals = np.array([np.mean([fn(gf) for gf in members[u]]) for u in units])
            res.append((c, q, *response_tests(vals, y, opts.n_perm, rng), *auroc_ci(vals, y, opts.n_boot, rng)))
    qv = reasoning.enrichment.bh([x[6] for x in res])
    with open(os.path.join(record.statistics_dir, 'scca_response.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["component", "quantity", "units", "mean_label0", "mean_label1", "auroc", "auroc_lo", "auroc_hi",
                                       "mannwhitney_p", "permutation_p", "permutation_q"])
        for (c, q, m0, m1, au, mw, pp, lo, hi), qq in zip(res, qv):
            w.writerow([f'C{c + 1}', q, len(units), f'{m0:.4f}', f'{m1:.4f}', f'{au:.3f}', f'{lo:.3f}', f'{hi:.3f}', f'{mw:.4g}', f'{pp:.4g}', f'{qq:.4g}'])
            print(f'C{c + 1} {q:7s}: {lname[0]} {m0:+.3f}, {lname[1]} {m1:+.3f}, AUROC {au:.3f} [{lo:.3f}, {hi:.3f}], MWU p {mw:.3g}, perm p {pp:.3g}, '
                  f'q {qq:.3g} ({len(units)} units)')

    # agreement of the Y loadings with the head weights
    blocks = np.array([split_column(col)[1] for col in ycols]) # learned units (sgcproj proj<k>|<u>): block proj<k>
    yw = hw if y_key == 'standardized' else np.ones_like(hw)
    with open(os.path.join(record.statistics_dir, 'scca_head_alignment.csv'), 'w', newline='') as f:
        w = csv.writer(f); ub = list(dict.fromkeys(blocks))
        w.writerow(["component", "corr_all", "top20_overlap"] + [f'corr_{bk}' for bk in ub] + [f'loading_share_{bk}' for bk in ub])
        for c in range(Cn):
            corr = lambda m: float(np.corrcoef(b[c, m], yw[m])[0, 1]) if np.std(b[c, m]) > 0 and np.std(yw[m]) > 0 else np.nan
            k = min(20, len(ycols))
            top = len(set(np.argsort(-np.abs(b[c]))[:k]) & set(np.argsort(-np.abs(yw))[:k])) / k
            share = [float((b[c, blocks == bk] ** 2).sum() / max((b[c] ** 2).sum(), 1e-300)) for bk in ub]
            w.writerow([f'C{c + 1}', f'{corr(np.ones(len(ycols), bool)):.4f}', f'{top:.3f}'] + [f'{corr(blocks == bk):.4f}' for bk in ub] + [f'{s:.4f}' for s in share])

    # loadings
    for c in range(Cn): plot_loadings(a[c], b[c], markers, ycols, opts.top_k, f'C{c + 1}', os.path.join(record.plots_dir, f'scca_loadings_C{c + 1}'))

    # maps
    lab = np.array([labels[gf] for gf in ids])
    chosen = ids if opts.max_graphs <= 0 else [g for lv in (1, 0) for g in [x for x, l in zip(ids, lab) if l == lv][:max(1, opts.max_graphs // 2)]]
    mc = min(opts.map_components, Cn)
    for gf in chosen:
        stem = gf.rsplit('.', 1)[0]
        plot_variate_maps(V[gf], mc, f'{graph_title(stem)} ({lname[labels[gf]]})', os.path.join(record.plots_dir, 'scca_maps', stem),
                xy=np.asarray(graphs.coords[gf]), polys=outlines.get(gf, graphs.vertex_ids[gf]))
    print(f'outputs in {record.statistics_dir} and {record.plots_dir}')
