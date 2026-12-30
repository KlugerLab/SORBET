"""Concordance of the per-marker readouts of the interpretation analyses: do the model, the marginal label association,
the niche marker tests and the sparse CCA point at the same markers, in the same direction?

Readouts (one signed score per marker; those present are used, a missing one is reported and left out):
    tissue mean         the marginal association: per graph, the mean of each marker over its cells (the combined
                        model's standardized inputs), moderated t of label 1 against label 0 over the graphs
                        (SORBET.reasoning.testing.moderated_t)
    model_weight        the combined model's head weights per SD, summed over each marker's column blocks (own, hop1,
                        hop2; 3_4's attribution_markers.csv; marker_agreement.head_marker_scores)
    model_contribution  the combined model's per-graph contributions (3_4's attribution_graphs.npz) summed over each
                        marker's columns: mean over label-1 graphs minus mean over label-0 graphs (weight x label
                        difference of the inputs, so positive means the marker separates the labels in the model's
                        direction, not that it is higher in label 1)
    sCCA C<c>           5_2's structure correlation of each X marker with the cell variate of component c (kept
                        components, models/scca_selection.json; --all_components: every fitted one). Oriented by 5_2 so
                        that a higher patch variate leans to a higher patch logit (label 1), not fitted on the labels
    niche <group>       4_3's moderated t (label 1 vs 0) of each marker in a niche group (--niche_groups selected: the
                        groups the omnibus selects; all; none) (--states: the 4_3 run's NAME)
Positive scores point to label 1 for tissue mean, model_weight and the niche readouts; model_contribution is positive
when the marker helps separate the labels, and the sCCA ones are aligned with the patch logit. Agreement per pair
of readouts over their common markers (SORBET/reasoning/marker_agreement.py pair_agreement): rho, the Spearman
correlation of the signed scores; rho_abs, of their magnitudes; jaccard, of their top-k markers by magnitude (k: --top_k,
default 10% of the markers, at least 5) with jaccard_random, its expectation for two random k-sets; sign_agreement over
the markers in both top-k sets. Descriptive: the readouts use the same graphs and markers are correlated (no p values);
the model and 4_3 readouts are fitted with the labels, so their agreement is in-sample.

Overlap (with 3_5 and 5_2's files): are the combined model's k most important markers (3_5's
attribution_stability_markers.csv, combined_rank <= k: the top 10% by the combined model's importance, not the
stability over the cross-validation models) over-represented among the markers the kept sCCA components select on the
cell side (a non-zero loading in any kept, non-technical component: scca_loadings_x.csv and scca_null.csv, with
5_7's scca_component_summary.csv for the technical flag, so 5_5 runs after 5_7)? One-sided hypergeometric
test against the sCCA's markers (marker_agreement.selection_overlap); top markers outside the sCCA panel are left out.

Outputs (the reasoning directory):
    statistics/marker_concordance_scores.csv    marker x readout scores
    statistics/marker_concordance.csv           per pair of readouts: n, k, rho, rho_abs, jaccard, jaccard_random,
                                                sign_agreement, n_shared_top
    statistics/table_marker_concordance.tex     the pairs (rho, rho_abs, Jaccard and its random value)
    statistics/marker_overlap_scca.csv          the overlap test: N, k, n, overlap, expected, ratio, p, the kept components
    plots/marker_concordance                    (model_weight shown as Linear-layer weight, model_contribution as Contribution, also
                                                in the LaTeX table) signed Spearman (green negative - purple positive) and top-k Jaccard
                                                (grey scale) between the readouts, values printed

Usage (from the repository root; after 3_4, 4_3 and 5_2):
    python3 scripts/5_5_marker_concordance.py REASONING_DIR [--states types] [--niche_groups selected] [--no_tissue_mean]
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import SORBET.learning as learning
import SORBET.reasoning as reasoning
from SORBET.reasoning import marker_agreement as MA
from SORBET.reasoning import testing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import SIGNED_CMAP, SEQ_CMAP, savefig

DISPLAY = {"model_weight": "Linear-layer weight", "model_contribution": "Contribution"} # readout names in the figure and the LaTeX table (the CSVs keep the keys)
show = lambda n: DISPLAY.get(n, n)

def tissue_mean_t(reasoning_dir: str, overrides: dict) -> np.ndarray:
    """Moderated t (label 1 vs 0) of the graphs' mean standardized model inputs, per marker
    """
    model, graphs, info, _ = reasoning.load_combined(reasoning_dir, torch.device('cpu'), overrides)
    mu, sd = model.input_mean.numpy().astype(np.float64), model.input_sd.numpy().astype(np.float64)
    ids = sorted(graphs.graphs)
    P = np.stack([((graphs.graphs[g].x.numpy().astype(np.float64) - mu) / sd).mean(0) for g in ids])
    y = np.array([graphs.label(g) for g in ids], dtype=float)
    return testing.moderated_t(P, y[:, None])["t"][0]

def by_marker(columns, values, markers) -> np.ndarray:
    """Sum of values over each marker's columns ("<marker>|<block>"; learned units left out)
    """
    pos = {m: i for i, m in enumerate(markers)}
    out = np.zeros(len(markers))
    for c, v in zip(columns, values):
        m, _ = MA.split_column(c)
        if m is not None and m in pos: out[pos[m]] += v
    return out

def overlap_test(F):
    """The model's top-k markers among the sCCA's cell-side selection (module docstring, overlap): writes
    statistics/marker_overlap_scca.csv; skipped with a message without 3_5's or 5_2's files
    """
    fps = [F('attribution_stability_markers.csv'), F('scca_loadings_x.csv'), F('scca_null.csv')]
    miss = [os.path.basename(f) for f in fps if not os.path.exists(f)]
    if miss: print(f'overlap test skipped: no {", ".join(miss)} (3_5, 5_2)'); return
    att = list(csv.DictReader(open(fps[0]))); k = int(att[0]["k"])
    top = [r["marker"] for r in att if int(float(r["combined_rank"])) <= k] # the combined model's k most important markers
    kept = [r["component"] for r in csv.DictReader(open(fps[2])) if str(r["kept"]).strip() in ("1", "True", "true")]
    summ = F('scca_component_summary.csv') # 5_7: the technical flag per component (left out, as in 5_8 and 5_9)
    if not os.path.exists(summ): print(f'overlap test skipped: no {os.path.basename(summ)} (run 5_7 first)'); return
    tech = {r["component"] for r in csv.DictReader(open(summ)) if str(r["technical"]).strip() in ("1", "True", "true")}
    named = {r["component"] for r in csv.DictReader(open(summ))}
    if named != set(kept): print(f'overlap test skipped: {os.path.basename(summ)} lists {sorted(named)}, the fit kept {sorted(kept)} (rerun 5_7)'); return
    kept = [c for c in kept if c not in tech]
    lx = list(csv.DictReader(open(fps[1]))); universe = [r["marker"] for r in lx]
    sel = [r["marker"] for r in lx if any(abs(float(r[c])) > 0 for c in kept)] # selected by any kept component
    outside = [m for m in top if m not in set(universe)] # e.g. IMC channels left out of the sCCA
    r = MA.selection_overlap([m for m in top if m in set(universe)], sel, universe)
    row = {**r, "k_model": k, "top_outside_scca": len(outside), "kept_components": " ".join(kept), "n_models": att[0].get("n_models", "")}
    with open(F('marker_overlap_scca.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow({a: (f'{v:.4g}' if isinstance(v, float) else v) for a, v in row.items()})
    print(f'overlap: {r["overlap"]} of the combined model\'s {r["k"]} most important markers among the {r["n"]} cell-side markers selected by '
          f'{" ".join(kept) or "no component"} (of {r["N"]}; {r["expected"]:.1f} expected, hypergeometric p {r["p"]:.2g})'
          + (f'; {len(outside)} of the top {k} not in the sCCA panel, left out' if outside else ''))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--states", type=str, default="types", help="NAME of the 4_3 run (niche_markers_<NAME>.csv)")
    parser.add_argument("--niche_groups", type=str, default="selected", choices=["selected", "all", "none"])
    parser.add_argument("--all_components", action="store_true", help="Every fitted sCCA component (default: those 5_2 kept)")
    parser.add_argument("--top_k", type=int, default=0, help="Top-k size (0: 10%% of the markers, at least 5)")
    parser.add_argument("--no_tissue_mean", "--no_pseudobulk", dest="no_tissue_mean", action="store_true",
                        help="Skip the tissue mean readout (it reads the graphs; --no_pseudobulk: its former name)")
    parser.add_argument("--graphs_dirpath", type=str, default=None); parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    opts = parser.parse_args()
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    S, F = record.statistics_dir, lambda name: os.path.join(record.statistics_dir, name)

    model, info = learning.load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), torch.device('cpu'))
    markers = [str(m) for m in info["markers"]]
    pos = {m: i for i, m in enumerate(markers)}
    scores = dict() # readout -> per marker (NaN: not scored)
    def put(name, mk, vals):
        v = np.full(len(markers), np.nan)
        for m, x in zip(mk, vals):
            if str(m) in pos: v[pos[str(m)]] = float(x)
        scores[name] = v
        print(f'{name}: {int(np.isfinite(v).sum())} markers')

    if not opts.no_tissue_mean:
        put('tissue mean', markers, tissue_mean_t(opts.reasoning_dir, dict(graphs_dirpath=opts.graphs_dirpath, locations=opts.locations,
                                                                          learning_dirpath=opts.learning_dirpath)))
    cols = reasoning.column_names(model, markers)
    put('model_weight', markers, MA.head_marker_scores(model.head.weight[0].detach().numpy(), cols, markers)[0])
    if os.path.exists(F('attribution_graphs.npz')):
        A = np.load(F('attribution_graphs.npz'), allow_pickle=True)
        per = np.stack([by_marker([str(c) for c in A["columns"]], row, markers) for row in A["contributions"]])
        lab = A["labels"].astype(int)
        put('model_contribution', markers, per[lab == 1].mean(0) - per[lab == 0].mean(0))
    else: print('no statistics/attribution_graphs.npz (3_4): model_contribution left out')
    if os.path.exists(F('scca_structure.npz')):
        Z = np.load(F('scca_structure.npz'), allow_pickle=True)
        n_fit = len(Z["sx"]); n = reasoning.kept_components(record.model_dir, n_fit, opts.all_components)
        print(f'sCCA: {n} of {n_fit} components' + (' (none kept by 5_2: sCCA left out; --all_components for every fitted one)' if n == 0 else ''))
        for c in range(n): put(f'sCCA C{c + 1}', [str(m) for m in Z["markers"]], Z["sx"][c])
    else: print('no statistics/scca_structure.npz (5_2): sCCA left out')
    nm = F(f'niche_markers_{opts.states}.csv')
    if opts.niche_groups != "none" and os.path.exists(nm):
        groups = None
        if opts.niche_groups == "selected":
            gfp = F(f'niche_markers_{opts.states}_groups.csv')
            if not os.path.exists(gfp): print(f'no {gfp} (4_3 before its omnibus): no group selected'); groups = []
            else:
                with open(gfp) as f: groups = [r["group"] for r in csv.DictReader(f) if int(float(r["selected"])) == 1]
            print(f'4_3: {len(groups)} omnibus-selected groups' + ('' if groups else ' (none: --niche_groups all to use every group)'))
        rows = list(csv.DictReader(open(nm)))
        if rows and "t" not in rows[0]: print(f'{nm}: no t column (an older 4_3; rerun it): niche readouts left out'); groups, rows = [], []
        for g in (groups if groups is not None else list(dict.fromkeys(r["group"] for r in rows))):
            rs = [r for r in rows if r["group"] == g]
            put(f'niche {g}', [r["marker"] for r in rs], [float(r["t"]) for r in rs])
    elif opts.niche_groups != "none": print(f'no {nm} (4_3): niche readouts left out')

    overlap_test(F)

    names = list(scores)
    assert len(names) >= 2, 'fewer than two readouts: nothing to compare'
    k = opts.top_k or MA.default_top_k(len(markers))
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append(dict(readout_a=names[i], readout_b=names[j], **MA.pair_agreement(scores[names[i]], scores[names[j]], k)))
    with open(F('marker_concordance_scores.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['marker'] + names)
        for m in range(len(markers)): w.writerow([markers[m]] + [f'{scores[n][m]:.5g}' for n in names])
    with open(F('marker_concordance.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader()
        for r in pairs: w.writerow({a: (f'{v:.4g}' if isinstance(v, float) else v) for a, v in r.items()})
    tex = lambda s: s.replace('_', r'\_')
    with open(F('table_marker_concordance.tex'), 'w') as f:
        f.write('\\begin{tabular}{llrrrr}\n\\toprule\nReadout & Readout & $\\rho$ & $\\rho_{|\\cdot|}$ & Jaccard (random) & $n$ \\\\\n\\midrule\n')
        for r in pairs:
            f.write(f'{tex(show(r["readout_a"]))} & {tex(show(r["readout_b"]))} & {r["rho"]:.2f} & {r["rho_abs"]:.2f} & '
                    f'{r["jaccard"]:.2f} ({r["jaccard_random"]:.2f}) & {r["n"]} \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    for r in pairs: print(f'  {r["readout_a"]:>22s} ~ {r["readout_b"]:<22s} n {r["n"]:4d}  rho {r["rho"]:+.2f}  rho_abs {r["rho_abs"]:+.2f}  '
                          f'top-{r["k"]} Jaccard {r["jaccard"]:.2f} (random {r["jaccard_random"]:.2f})')

    # heatmaps: signed Spearman (lower triangle) and top-k Jaccard (lower triangle)
    R, J = np.full((len(names),) * 2, np.nan), np.full((len(names),) * 2, np.nan)
    for r in pairs:
        i, j = names.index(r["readout_a"]), names.index(r["readout_b"])
        R[j, i], J[j, i] = r["rho"], r["jaccard"]
    np.fill_diagonal(R, 1.0); np.fill_diagonal(J, 1.0)
    sz = 0.55 * len(names) + 1.6
    fig, axes = plt.subplots(1, 2, figsize=(2 * sz + 1.2, sz))
    for ax, M, cmap, lo, title in ((axes[0], R, SIGNED_CMAP, -1, 'Spearman correlation (signed)'),
                                   (axes[1], J, SEQ_CMAP, 0, f'Top-{k} Jaccard (random {MA.expected_jaccard(len(markers), k):.2f})')):
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=lo, vmax=1)
        for i in range(len(names)):
            for j in range(i):
                if np.isfinite(M[i, j]): ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                                                 color='white' if (cmap is SEQ_CMAP and M[i, j] > 0.6) else 'black')
        ax.set_xticks(range(len(names))); ax.set_xticklabels([show(n) for n in names], rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([show(n) for n in names], fontsize=7)
        ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(title, fontsize=9); fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    savefig(fig, os.path.join(record.plots_dir, 'marker_concordance'))
    print(f'-> {S}: marker_concordance_scores.csv, marker_concordance.csv, table_marker_concordance.tex; plots/marker_concordance')
