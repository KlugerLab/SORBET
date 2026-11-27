"""Niche analysis, step 3: markers of each cell state in each niche type, compared across patients (SORBET.reasoning.niches,
SORBET.reasoning.testing).

Groups: (niche type, center state) pairs, e.g. malignant cells in niche N3, and (niche type, all cells). Per unit
(patient; --groups as in 4_2) and group with >= --min_cells cells, a pseudobulk profile:
    --values counts   gene panels (CosMx): the summed raw counts (node data "non_normalized"; control probes left out),
                      genes filtered per group at edgeR filterByExpr's count thresholds, in at least as many units as the smaller label
                      (testing.filter_by_expression; stricter than filterByExpr above 10 units per label), as log2 counts per
                      million (voom's offsets); limma-trend (the prior variance a function of the mean)
    --values key      protein panels: the mean of a node data key (--key, e.g. the normalization key); limma
Per group with >= --min_units units of each label, every marker is compared across units with the moderated t of limma
(testing.moderated_t; checked against limma's eBayes): the marker variances shrink towards a prior estimated from all
markers, which at 10-30 patients per label gives more power than per-marker rank tests. Cliff's delta (label 1 vs 0) is
reported as the effect size. The unit is the patient: the cells only build each patient's profile.

Hierarchical testing (Benjamini & Bogomolov 2014): each group is a family. Its omnibus statistic, the mean squared
moderated t over its markers, is tested by permuting the unit labels (--n_omnibus; the same permutations for every group,
the moderated t recomputed); groups are selected by BH on the omnibus p at --q, and within the R selected groups of M the
markers' BH q-values are scaled by M / R (q_bb; rejected at q). A diffuse shift of many markers (a program) selects its
group even when no single marker would survive a correction over all groups; the flat BH over all groups and markers
(q_all) is reported too. Discoveries expected by chance: the whole procedure (omnibus, selection, q_bb; and q_all) on
--n_perm of the permutations, each treated as the observed labels (the omnibus p of a permutation against all the others).

Gene panels (--values counts, or --enrich): per group, markers ranked by the moderated t and tested for gene-set
enrichment (GSEA running sum, weight 1; panel background; resources/gene_sets/, symbols harmonized to HGNC on both sides,
SORBET/reasoning/enrichment.py harmonize) against unit-label permutations: the
ranking recomputed from the permuted labels (--n_gsea_perm of the same permutations), so the genes keep their
correlation in the null (a random-gene-set null ignores it and inflates significance). Per set: NES, nominal p, and
GSEA's FDR (each group and collection: the NES of all sets and permutations pooled as the null); --enrich_groups selected
(default) enriches only the groups the omnibus selects, all every tested group. The curated collection is tested as two:
curated_primary, the sets listed in --primary (resources/gene_sets/curated/primary.txt), and curated_secondary,
the rest (--primary "" keeps it whole).

Outputs (the reasoning directory):
    statistics/niche_markers_<NAME>.csv          group, marker, units per label, label means, difference (log2 CPM for
                                                 counts), delta, t, p, q (within the group), q_all, q_bb
    statistics/niche_markers_<NAME>_groups.csv   per group: units, markers, omnibus statistic, p, q, selected,
                                                 discoveries at q_bb
    statistics/niche_markers_<NAME>_null.csv     discoveries (q_bb, q_all) observed and under permuted labels
    statistics/niche_enrichment_<NAME>.csv       (gene panels) group, collection, set, size, ES, NES, p, fdr, leading edge
    plots/niche_markers_<NAME>                   moderated t of the top markers (rows) in the selected groups (else the
                                                 groups with the largest omnibus statistic); q_bb < --q dotted, markers
                                                 not tested in a group (filtered) hatched
    plots/niche_enrichment_<NAME>                (gene panels; sets named by --gene_sets/set_labels.csv) sets x enriched groups (headers: niche type; ticks: the
                                                 center state), rows grouped by collection: the primary sets
                                                 (curated_primary) always, then per collection the sets with FDR < --q in
                                                 a group (at most 25, lowest first); colour NES (moderated t ranking:
                                                 label 1 higher red), size -log10 FDR (an FDR of 0 at 1 / permutations),
                                                 outline FDR < --q (scripts/_enrichment_plots.py)

Usage (from the repository root):
    python3 scripts/4_3_niche_markers.py REASONING_DIR GRAPHS_DIR [--states types] --values counts      # CosMx
    python3 scripts/4_3_niche_markers.py REASONING_DIR GRAPHS_DIR [--states types] --values key --key log_p100_zc4
    python3 scripts/4_3_niche_markers.py REASONING_DIR --plots_only     # redraw the figures from the saved CSVs (no tests)
"""
import os, csv, io

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from SORBET.reasoning import niches
from SORBET.reasoning import enrichment
from SORBET.reasoning import testing
from SORBET.data_handling import graph_files
from _style import DARK_GREY, LABEL_CMAP, marker_name, add_label_args, label_names, state_name, savefig, hatch_cells
import _enrichment_plots as EP # summary dot plot (shared with 5_4)

def plot_markers(Tm, Qm, markers, groups, top, q, ln, fpath):
    """Moderated t (markers x groups; NaN: not tested in the group) of the --top markers by their largest |t|; cells with
    q_bb (Qm) < q dotted
    """
    order = np.argsort(-np.nan_to_num(np.abs(Tm), nan=-1).max(1))[:top]
    T = Tm[order]
    fig, ax = plt.subplots(figsize=(0.4 * len(groups) + 3.2, 0.22 * len(order) + 1.6))
    lim = max(float(np.nanmax(np.abs(T))) if np.isfinite(T).any() else 1.0, 1.0)
    cmap = LABEL_CMAP.copy(); cmap.set_bad('w')
    im = ax.imshow(np.ma.masked_invalid(T), aspect='auto', cmap=cmap, vmin=-lim, vmax=lim)
    ii, jj = np.where(np.isnan(T)) # untested: hatched (plain shapes: an SVG hatch pattern does not survive Illustrator)
    hatch_cells(ax, zip(jj, ii))
    ii, jj = np.where(np.nan_to_num(Qm[order], nan=np.inf) < q)
    ax.scatter(jj, ii, s=10, color=DARK_GREY, edgecolors='w', linewidths=0.4, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([marker_name(markers[i]) for i in order], fontsize=7)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f'{g.split(":", 1)[0]}: {state_name(g.split(":", 1)[1])}' for g in groups], rotation=90, fontsize=7)
    ax.set_xlabel('Niche type: center state', fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label(f'Moderated t ({ln[1]} higher: red)', fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_title(f'Niche markers (dots: hierarchical q < {q:g}; hatched: not tested)', fontsize=8)
    savefig(fig, fpath)

def plot_enrichment(cells, egroups, floor, n_perm, ln, opts, fpath):
    """The summary dot plot of the gene sets per niche group; cells {(collection, set, group): (NES, FDR floored)}
    """
    niche_of = lambda gn: gn.split(':', 1)[0]
    cols = sorted([gn for gn in egroups if any(k[2] == gn for k in cells)], # per niche type: all cells first, then the states
                  key=lambda gn: (int(niche_of(gn)[1:]), gn.split(':', 1)[1] != 'all', egroups.index(gn)))
    primary = enrichment.read_primary(os.path.join(opts.gene_sets, opts.primary)) if opts.primary else []
    fp = os.path.join(opts.gene_sets, 'set_labels.csv') # short readable names (set, label); sets without one keep their name
    with open(fp) if os.path.exists(fp) else io.StringIO("set,label\n") as f: short = {r["set"]: r["label"] for r in csv.DictReader(f)}
    EP.summary_dotplot(cells, EP.select_rows(cells, opts.q, primary), cols, [state_name(gn.split(':', 1)[1]) for gn in cols],
                       [(n, [j for j, gn in enumerate(cols) if niche_of(gn) == n]) for n in dict.fromkeys(niche_of(gn) for gn in cols)],
                       LABEL_CMAP, opts.q, floor, f'NES ({ln[1]} higher: red)',
                       f'Gene-set enrichment per niche group (GSEA FDR, {n_perm} label permutations)', fpath, q_name='FDR', set_labels=short)

def replot(opts):
    """Redraw plots/niche_markers_<NAME> and niche_enrichment_<NAME> from the saved CSVs
    """
    import pandas as pd
    st, pl = os.path.join(opts.reasoning_dir, 'statistics'), os.path.join(opts.reasoning_dir, 'plots')
    ln = label_names(opts.label_names, opts.reasoning_dir)
    M = pd.read_csv(os.path.join(st, f'niche_markers_{opts.name}.csv'))
    G = pd.read_csv(os.path.join(st, f'niche_markers_{opts.name}_groups.csv'))
    show = list(G[G.selected == 1].group) or list(G.sort_values("omnibus_mean_t2", ascending=False).group[:8])
    markers = sorted(M.marker.unique()); mi = {m: i for i, m in enumerate(markers)}
    Tm, Qm = np.full((len(markers), len(show)), np.nan), np.full((len(markers), len(show)), np.nan)
    for c, gn in enumerate(show):
        d = M[M.group == gn]; idx = d.marker.map(mi).values
        Tm[idx, c] = d.t.values; Qm[idx, c] = d.q_bb.values
    plot_markers(Tm, Qm, markers, show, opts.top, opts.q, ln, os.path.join(pl, f'niche_markers_{opts.name}'))
    fp = os.path.join(st, f'niche_enrichment_{opts.name}.csv')
    if os.path.exists(fp):
        E = pd.read_csv(fp); floor = 1 / max(opts.n_gsea_perm, 1)
        cells = {(r.collection, r.set, r.group): (r.nes, max(r.fdr, floor) if np.isfinite(r.fdr) else np.nan) for r in E.itertuples()}
        plot_enrichment(cells, list(dict.fromkeys(E.group)), floor, opts.n_gsea_perm, ln, opts, os.path.join(pl, f'niche_enrichment_{opts.name}'))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("graphs_dir", type=str, nargs='?', default=None, help="Not needed with --plots_only")
    parser.add_argument("--plots_only", action="store_true", help="Only redraw the markers and enrichment figures from the saved CSVs (no tests)")
    parser.add_argument("--states", type=str, default="types")
    parser.add_argument("--tag", type=str, default="", help="Suffix of the niche outputs and inputs (niches_<states><tag>.npz etc.; "
                        "e.g. _seed1 for another k-means seed, 4_1 --seed 1; default: none, the main result)")
    parser.add_argument("--values", type=str, default=None, choices=["counts", "key"], help="Required unless --plots_only")
    parser.add_argument("--key", type=str, default=None, help="--values key: the node data key")
    parser.add_argument("--groups", type=str, default=None, help="CSV graph,group (units = groups)")
    parser.add_argument("--min_cells", type=int, default=10, help="Cells of a group in a unit for its pseudobulk")
    parser.add_argument("--min_units", type=int, default=5, help="Units of each label for a group to be tested")
    parser.add_argument("--q", type=float, default=0.05, help="FDR level of the selection and of the reported discoveries")
    parser.add_argument("--top", type=int, default=25, help="Markers in the plot")
    parser.add_argument("--n_omnibus", type=int, default=1000, help="Unit-label permutations of the omnibus (and GSEA) nulls")
    parser.add_argument("--n_perm", type=int, default=100, help="Of those, permutations for the discoveries expected by chance (0: none)")
    parser.add_argument("--enrich", action="store_true", help="Gene-set enrichment also for --values key (default: counts only)")
    parser.add_argument("--enrich_groups", type=str, default="selected", choices=["selected", "all"],
            help="Groups enriched: those the omnibus selects (default) or every tested group")
    parser.add_argument("--gene_sets", type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources", "gene_sets"))
    parser.add_argument("--collections", nargs='+', default=["hallmark", "curated"], choices=list(enrichment.COLLECTIONS))
    parser.add_argument("--primary", type=str, default=enrichment.PRIMARY, help='Curated sets tested as curated_primary (names file, relative to --gene_sets; "" for none)')
    parser.add_argument("--min_size", type=int, default=4, help="Minimum panel genes per set (4: the CosMx panel keeps 4 genes of several curated sets)"); parser.add_argument("--max_size", type=int, default=300)
    parser.add_argument("--n_gsea_perm", type=int, default=1000, help="Label permutations of the GSEA null (at most --n_omnibus)")
    parser.add_argument("--seed", type=int, default=0)
    add_label_args(parser)
    opts = parser.parse_args()
    opts.name = opts.states + opts.tag # the niche files: niches_<name>.npz, niche_*_<name>.csv
    if opts.plots_only:
        replot(opts); raise SystemExit(0)
    assert opts.graphs_dir and opts.values, 'GRAPHS_DIR and --values are needed unless --plots_only'
    assert opts.values == "counts" or opts.key, '--values key needs --key'
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    Z = np.load(os.path.join(record.embeddings_dir, f'niches_{opts.name}.npz'), allow_pickle=False)
    k, gids = int(Z["k"]), [str(g) for g in Z["graph_ids"]]
    cg, cv, niche, states = Z["graphs"].astype(str), Z["vertices"].astype(str), Z["niche"], Z["states"].astype(str)
    unit_of = niches.units(gids, opts.groups); U = sorted(set(unit_of.values()))
    glab = dict(zip(gids, Z["labels"].tolist()))
    y = np.array([glab[[g for g in gids if unit_of[g] == u][0]] for u in U])
    assert all(glab[g] == y[U.index(unit_of[g])] for g in gids), 'labels differ within a group (--groups)'
    names = [str(s) for s in Z["state_names"]]
    groups = [(j, s) for j in range(k) for s in names] + [(j, None) for j in range(k)]
    gname = lambda j, s: f'N{j}:{s if s is not None else "all"}'

    block = "non_normalized" if opts.values == "counts" else opts.key
    files = {niches.graph_id(f): f for f in graph_files(opts.graphs_dir)}
    sums, ncell, markers = dict(), dict(), None # (unit, group) -> summed values, cells
    for g in gids:
        G = niches.read_graph_h5(os.path.join(opts.graphs_dir, files[g]), [block])
        mk, V = G[block]
        if markers is None: markers = mk
        assert mk == markers, f'{g}: other markers than the first graph'
        row = {niches.vertex_key(v): i for i, v in enumerate(G["vertices"])}
        m = cg == g
        idx = np.array([row[v] for v in cv[m]])
        Vg, nk, st = np.asarray(V, dtype=np.float64)[idx], niche[m], states[m]
        u = unit_of[g]
        for j, s in groups:
            sel = (nk == j) & ((st == s) if s is not None else True)
            if not sel.any(): continue
            key = (u, gname(j, s))
            sums[key] = sums.get(key, 0) + Vg[sel].sum(0); ncell[key] = ncell.get(key, 0) + int(sel.sum())
    keep = np.array([not str(x).startswith(enrichment.NON_GENES) for x in markers]) if opts.values == "counts" else np.ones(len(markers), bool)
    markers = [x for x, kk in zip(markers, keep) if kk]

    counts = opts.values == "counts"
    rng = np.random.default_rng(opts.seed)
    Y_all = testing.permutation_matrix(y, opts.n_omnibus, rng) # units x (1 + B): the same permutations for every group
    profiles = dict() # group -> (units, the tested markers' indices, values units x markers)
    for j, s in groups:
        gn = gname(j, s)
        us = [u for u in U if ncell.get((u, gn), 0) >= opts.min_cells]
        uy = np.array([y[U.index(u)] for u in us])
        if (uy == 1).sum() < opts.min_units or (uy == 0).sum() < opts.min_units: continue
        P = np.stack([sums[(u, gn)][keep] for u in us])
        if counts:
            mk = np.flatnonzero(testing.filter_by_expression(P, min(int((uy == 1).sum()), int((uy == 0).sum()))))
            if len(mk) < 3: continue
            P = testing.log_cpm(P)[:, mk] # library sizes over every gene (before the filter), as voom
        else:
            mk = np.arange(P.shape[1]); P = P / np.array([ncell[(u, gn)] for u in us])[:, None]
        profiles[gn] = (np.array([U.index(u) for u in us]), mk, P)
    assert profiles, 'no group with enough units of each label (lower --min_units / --min_cells)'
    tested = list(profiles)

    res, stat = dict(), dict() # group -> moderated t (all permutation columns), omnibus statistic per column
    for gn, (ui, mk, P) in profiles.items():
        r = testing.moderated_t(P, Y_all[ui], trend=counts)
        with np.errstate(all='ignore'): # constant markers (p NaN) left out; a column without both labels: NaN
            t2 = np.where(np.isnan(r["p"]), np.nan, r["t"] ** 2)
            stat[gn] = np.where(np.isnan(t2).all(1), np.nan, np.nansum(t2, 1) / np.maximum((~np.isnan(t2)).sum(1), 1))
        res[gn] = r
    omni = {gn: testing.omnibus_p(stat[gn]) for gn in tested} # entry 0: observed; b: permutation b as if observed

    def procedure(b): # the observed labels (b = 0) or permutation b: (q_all, q_bb, selected) over the groups
        ps = [res[gn]["p"][b] for gn in tested]
        q_all = niches.bh(np.concatenate(ps))
        sel, q_bb = testing.benjamini_bogomolov(np.array([omni[gn][b] for gn in tested]), [niches.bh(p) for p in ps], opts.q)
        return q_all, q_bb, sel
    q_all, q_bb, sel = procedure(0)
    q_omni = niches.bh(np.array([omni[gn][0] for gn in tested]))
    rows, at = [], 0
    for gi, gn in enumerate(tested):
        ui, mk, P = profiles[gn]; uy = y[ui]
        r = res[gn]; q = niches.bh(r["p"][0])
        a, b = P[uy == 1], P[uy == 0]
        for i, m in enumerate(mk):
            rows.append([gn, markers[m], int(len(b)), int(len(a)), b[:, i].mean(), a[:, i].mean(), r["difference"][0, i],
                         niches.cliffs_delta(a[:, i], b[:, i]), r["t"][0, i], r["p"][0, i], q[i], q_all[at + i], q_bb[gi][i]])
        at += len(mk)
    with open(os.path.join(record.statistics_dir, f'niche_markers_{opts.name}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["group", "marker", "units_0", "units_1", "mean_0", "mean_1", "difference", "delta", "t", "p", "q", "q_all", "q_bb"])
        for r in rows: w.writerow(r[:4] + [f'{x:.5g}' for x in r[4:]])
    with open(os.path.join(record.statistics_dir, f'niche_markers_{opts.name}_groups.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["group", "units_0", "units_1", "markers", "d0", "omnibus_mean_t2", "omnibus_p", "omnibus_q", "selected", "discoveries_q_bb"])
        for gi, gn in enumerate(tested):
            ui, mk, _ = profiles[gn]
            w.writerow([gn, int((y[ui] == 0).sum()), int((y[ui] == 1).sum()), len(mk), f'{res[gn]["d0"][0]:.3g}', f'{stat[gn][0]:.4g}',
                        f'{omni[gn][0]:.4g}', f'{q_omni[gi]:.4g}', int(sel[gi]), int(np.nansum(q_bb[gi] < opts.q))])
    n_bb = int(sum(np.nansum(x < opts.q) for x in q_bb)); n_all = int(np.sum(q_all < opts.q))
    print(f'{len(tested)} groups tested; omnibus selects {int(sel.sum())} at q < {opts.q}: '
          + ', '.join(f'{gn} ({int(np.nansum(q_bb[gi] < opts.q))})' for gi, gn in enumerate(tested) if sel[gi]))
    print(f'markers: {n_bb} with q_bb < {opts.q} (hierarchical), {n_all} with q_all < {opts.q} (flat over all groups)')
    if opts.n_perm > 0: # the procedure on permuted labels (permutations of permutations: no nested resampling)
        nb = min(opts.n_perm, opts.n_omnibus)
        null = []
        for b in range(1, nb + 1):
            qa, qb, sl = procedure(b)
            null.append((int(sum(np.nansum(x < opts.q) for x in qb)), int(np.sum(qa < opts.q)), int(sl.sum())))
        null = np.array(null)
        print(f'permuted labels ({nb}): q_bb discoveries mean {null[:, 0].mean():.2f} (95th pct {np.percentile(null[:, 0], 95):.0f}), '
              f'q_all {null[:, 1].mean():.2f} ({np.percentile(null[:, 1], 95):.0f}), groups selected {null[:, 2].mean():.2f}')
        with open(os.path.join(record.statistics_dir, f'niche_markers_{opts.name}_null.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["count", "observed", "null_mean", "null_q95", "n_perm"])
            for name, c, obs in (("q_bb", 0, n_bb), ("q_all", 1, n_all), ("groups_selected", 2, int(sel.sum()))):
                w.writerow([name, obs, f'{null[:, c].mean():.2f}', f'{np.percentile(null[:, c], 95):.1f}', nb])

    if counts or opts.enrich: # GSEA per group against label permutations
        egroups = [gn for gi, gn in enumerate(tested) if sel[gi] or opts.enrich_groups == "all"]
        if not egroups: print('enrichment: no group selected by the omnibus (--enrich_groups all to enrich every tested group)')
        B = min(opts.n_gsea_perm, opts.n_omnibus) + 1
        erows = []
        smap = enrichment.load_symbol_map(opts.gene_sets) if egroups else dict() # previous / alias -> HGNC symbol, both sides
        gsets = enrichment.load_collections(opts.gene_sets, opts.collections, smap, opts.primary) if egroups else dict() # curated split primary / secondary
        for col, sets in gsets.items():
            for gn in egroups:
                _, mk, _ = profiles[gn]
                upper = enrichment.harmonize([markers[m] for m in mk], smap)
                M = {n: np.isin(upper, gs) for n, gs in sets.items()}
                M = {n: v for n, v in M.items() if opts.min_size <= v.sum() <= opts.max_size}
                if not M: continue
                sn = sorted(M); Mx = np.stack([M[n] for n in sn])
                T = res[gn]["t"][:B]
                T = np.nan_to_num(T[~np.isnan(T).all(1)]) # permutations without both labels among the group's units dropped
                g = testing.gsea_permutation(T, Mx)
                for i, n in enumerate(sn):
                    erows.append([gn, col, n, int(Mx[i].sum()), g["es"][i], g["nes"][i], g["p"][i], g["fdr"][i],
                                  ' '.join(enrichment.leading_edge(T[0], Mx[i], [markers[m] for m in mk], g["es"][i])[:15])])
        with open(os.path.join(record.statistics_dir, f'niche_enrichment_{opts.name}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["group", "collection", "set", "size", "es", "nes", "p", "fdr", "leading_edge"])
            for r in erows: w.writerow(r[:4] + [f'{x:.4g}' for x in r[4:8]] + [r[8]])
        if erows:
            print(f'enrichment ({B - 1} label permutations): {len(erows)} sets x groups, {sum(r[7] < opts.q for r in erows)} with FDR < {opts.q} '
                  f'(GSEA FDR within each group and collection)')
            ln = label_names(opts.label_names, opts.reasoning_dir)
            floor = 1 / max(B - 1, 1) # GSEA's FDR can be 0 (no permutation NES as large): shown at 1 / permutations
            cells = {(r[1], r[2], r[0]): (r[5], max(r[7], floor) if np.isfinite(r[7]) else np.nan) for r in erows}
            plot_enrichment(cells, egroups, floor, B - 1, ln, opts, os.path.join(record.plots_dir, f'niche_enrichment_{opts.name}'))
        else: # nothing to plot (no group selected, or no set matched): a plot of an earlier run would not belong to this CSV
            for ext in ('png', 'svg'):
                fp = os.path.join(record.plots_dir, f'niche_enrichment_{opts.name}.{ext}')
                if os.path.exists(fp): os.remove(fp); print(f'enrichment: no set to plot; removed the earlier {fp}')

    order = np.argsort([-stat[gn][0] for gn in tested])
    show = [tested[i] for i in range(len(tested)) if sel[i]] or [tested[i] for i in order[:8]] # selected groups, else the largest omnibus
    Tm, Qm = np.full((len(markers), len(show)), np.nan), np.full((len(markers), len(show)), np.nan) # NaN: not tested (filtered)
    for c, gn in enumerate(show):
        Tm[profiles[gn][1], c] = res[gn]["t"][0]; Qm[profiles[gn][1], c] = q_bb[tested.index(gn)]
    plot_markers(Tm, Qm, markers, show, opts.top, opts.q, label_names(opts.label_names, opts.reasoning_dir),
                 os.path.join(record.plots_dir, f'niche_markers_{opts.name}'))
    print(f'-> {os.path.join(record.statistics_dir, f"niche_markers_{opts.name}.csv")}')
