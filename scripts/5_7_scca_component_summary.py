"""Sparse CCA, step 7: one summary of what each kept component (5_2) is, per pole, from the outputs of 5_2, 5_3 and 5_4
(no fitting), so that the components' names are traceable to their evidence.

Per component and pole (the sign of the cell side, X; poles: the genes with positive / negative weights):
    selected        the genes the sparse fit selects on the pole (non-zero X weight of that sign), with their selection
                    frequency over the CV fold fits (5_2 scca_fold_loadings.npz: the share of folds with a non-zero weight)
    top genes       the pole's genes ranked by their structure correlation (5_2 scca_structure.npz: each gene's
                    correlation with the cell-side variate; dense and stable, and the basis of 5_4's ranked tests)
    categories      over-representation of each category of --annotation (columns --category_columns, e.g. lineage and
                    function of resources/marker_categories/cosmx.csv) among the pole's selected genes: hypergeometric
                    against the annotated panel, ratio observed / expected, BH q within component, pole and column
    gene sets       5_4's ranked tests on X with the pole's sign of NES: the gene-null q (q: what the axis is made of) and
                    the spatial-null q (q_scca: more enriched than in components of spatially permuted tissue); with the
                    number of neighbourhood blocks (Y_own, Y_hop1, Y_hop2) where the same set has the same sign at gene q
                    < --q (the program on both sides of the coupling)
    proposed name   by rule: the set of largest |NES| passing both nulls; else passing the gene null; else the category
                    of largest ratio at q < --q (lineage before function); else "unnamed" (the rule column says which)
    name, reason    --names (CSV: component, pole, name, reason) overrides the proposal where we chose otherwise, with the
                    reason recorded; a name "technical" marks a component to leave out of the biology (both poles)
Per component, beside its poles: the held-out coupling against the null (5_2 scca_null.csv) and the label association of
the within-graph coupling rho (5_3 scca_response.csv: AUROC, permutation q).

Outputs (the reasoning directory):
    statistics/scca_component_summary.csv   per component and pole: the above, top genes, top categories, top sets
    statistics/scca_component_sets.csv      per component, pole and gene set (X, ranked): NES, q, q_scca, both, neighbourhood
                                            blocks agreeing
    statistics/scca_component_categories.csv  per component, pole, column and category: selected genes in it, panel genes,
                                            ratio observed / expected, p, q
    plots/scca_component_summary            rows: the component poles (named); left, the gene sets (the --sets_per_pole
                                            leading sets of each pole at gene q < --q; colour NES, size -log10 q, black
                                            outline: q_scca < --q too); right, the categories (the --cats_per_pole leading
                                            per pole at q < --q; colour log2 observed / expected, size -log10 q); the top
                                            genes beside each row; technical components greyed

Set labels: short readable names from --set_labels (resources/gene_sets/set_labels.csv: Hallmark sets by topic, curated sets
by topic and first author), in the figure, the proposed names and the CSVs (label column). --drop_technical leaves the
technical components out of the figure (plots/scca_component_summary_main, the main-text version; the CSVs keep them).

Usage (from the repository root):
    python3 scripts/5_7_scca_component_summary.py REASONING_DIR [--annotation resources/marker_categories/cosmx.csv]
        [--names resources/scca_component_names/cosmx.csv] [--drop_technical] [--q 0.05] [--top_genes 8] [--sets_per_pole 3]
        [--cats_per_pole 3] [--set_labels resources/gene_sets/set_labels.csv]
"""
import os, argparse, textwrap

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from SORBET.reasoning import kept_components
from SORBET.reasoning.enrichment import bh
from _style import POS, NEG, DARK_GREY, LIGHT_GREY, SIGNED_CMAP, SEQ_CMAP, frame, savefig, write_csv as write
from _enrichment_plots import set_label

POLES = ((1, "+"), (-1, "-"))
HERE = os.path.dirname(os.path.abspath(__file__))
SET_LABELS = {} # --set_labels: set -> short readable label

def short(collection: str, name: str) -> str:
    """A set's figure label: --set_labels, else 5_4's (Hallmark prefix removed)
    """
    return SET_LABELS.get(name) or set_label(collection, name)

def category_label(column: str, category: str) -> str:
    """A category's figure label: 'Lineage: stromal'; 'any (low specificity)' as 'low specificity'
    """
    if category.startswith('any (') and category.endswith(')'): category = category[5:-1]
    return f'{column.capitalize()}: {category}'

def category_tests(selected, panel, cats: pd.DataFrame, columns, q: float) -> list:
    """Per column and category: the pole's selected genes in it against the annotated panel (hypergeometric, upper tail),
    ratio observed / expected, BH q within the column
    """
    out = []
    for col in columns:
        ann = cats[col].reindex(panel).dropna(); ann = ann[ann != "unannotated"]
        sel = [g for g in selected if g in ann.index]; N, n = len(ann), len(sel)
        rows = []
        for k, K in ann.value_counts().items():
            x = int((ann.loc[sel] == k).sum())
            rows.append({"column": col, "category": k, "in_pole": x, "in_panel": int(K), "ratio": (x / n) / (K / N) if n else np.nan,
                         "p": float(hypergeom.sf(x - 1, N, K, n)) if x else 1.0})
        for r, qq in zip(rows, bh([r["p"] for r in rows])): r["q"] = qq
        out += rows
    return out

def summarize(rd: str, a):
    """The per-pole summary rows and the per-set rows
    """
    S = os.path.join(rd, 'statistics')
    st = np.load(os.path.join(S, 'scca_structure.npz'), allow_pickle=True)
    markers = st['markers'].astype(str)
    W = pd.read_csv(os.path.join(S, 'scca_loadings_x.csv')).set_index('marker').reindex(markers)
    fl = np.load(os.path.join(S, 'scca_fold_loadings.npz'), allow_pickle=True)
    assert list(fl['markers'].astype(str)) == list(markers), 'fold loadings and structure correlations: different marker orders'
    Cn = kept_components(os.path.join(rd, 'models'), fl['a'].shape[1])
    FA = fl['a'] # folds x components x markers, NaN where a fold did not fit the component
    fitted = ~np.isnan(FA).all(2, keepdims=True)
    with np.errstate(invalid='ignore'): freq = ((FA != 0) & fitted).sum(0) / fitted.sum(0) # components x markers: share of the fitted folds selecting the gene
    enr = pd.read_csv(os.path.join(S, 'scca_enrichment.csv'))
    enr = enr[enr.test == "ranked"]
    null = pd.read_csv(os.path.join(S, 'scca_null.csv')).set_index('component')
    resp = pd.read_csv(os.path.join(S, 'scca_response.csv'))
    cats = pd.read_csv(a.annotation).set_index('marker') if a.annotation else None
    columns = [c for c in a.category_columns if cats is not None and c in cats.columns]
    names = pd.read_csv(a.names, dtype=str).fillna('') if a.names else pd.DataFrame(columns=["component", "pole", "name", "reason"])
    technical = set(names[names.name.str.lower() == "technical"].component)
    rows, set_rows, cat_rows = [], [], []
    for i in range(Cn):
        c = f'C{i + 1}'
        s = pd.Series(st['sx'][i], index=markers); w = W[c]
        x = enr[(enr.component == c) & (enr.side == "X")]
        ysides = enr[(enr.component == c) & (enr.side != "X")]
        r_rho = resp[(resp.component == c) & (resp.quantity == "rho")]
        for sign, pole in POLES:
            sel = list(w.index[np.sign(w) == sign])
            top = s[np.sign(s) == sign].abs().sort_values(ascending=False).index[:a.top_genes]
            ct = category_tests(sel, markers, cats, columns, a.q) if columns else []
            for r in ct: cat_rows.append({"component": c, "pole": pole, **r})
            ps = x[np.sign(x.nes) == sign].copy()
            ps["both"] = (ps.q < a.q) & (ps.q_scca < a.q)
            agree = {r.set: int(((ysides.set == r.set) & (np.sign(ysides.nes) == sign) & (ysides.q < a.q)).sum()) for r in ps.itertuples()}
            ps["neighbourhood_blocks"] = ps.set.map(agree)
            for r in ps.itertuples():
                set_rows.append({"component": c, "pole": pole, "collection": r.collection, "set": r.set, "label": short(r.collection, r.set), "size": r.size, "nes": r.nes,
                                 "q": r.q, "q_scca": r.q_scca, "both": int(r.both), "neighbourhood_blocks": r.neighbourhood_blocks})
            sig = ps[ps.q < a.q].sort_values("nes", key=np.abs, ascending=False)
            both = sig[sig.both]
            catsig = sorted([r for r in ct if r["q"] < a.q], key=lambda r: (columns.index(r["column"]), -r["ratio"]))
            if len(both): proposed, rule = short(both.iloc[0].collection, both.iloc[0].set), "set: both nulls"
            elif len(sig): proposed, rule = short(sig.iloc[0].collection, sig.iloc[0].set), "set: gene null only"
            elif catsig: proposed, rule = catsig[0]["category"], f'category: {catsig[0]["column"]}'
            else: proposed, rule = "unnamed", "none"
            cur = names[(names.component == c) & ((names.pole == pole) | (names.pole == ""))]
            name = cur.iloc[0]["name"] if len(cur) else proposed
            reason = cur.iloc[0]["reason"] if len(cur) else ""
            rows.append({"component": c, "pole": pole, "name": name, "proposed_name": proposed, "rule": rule, "reason": reason,
                         "technical": int(c in technical), "selected": len(sel),
                         "selected_stable": int(sum(freq[i, list(markers).index(g)] >= 0.8 for g in sel)),
                         "top_genes": " ".join(top),
                         "top_categories": "; ".join(f'{r["category"]} ({r["in_pole"]}/{r["in_panel"]}, x{r["ratio"]:.1f}, q {r["q"]:.2g})' for r in catsig[:4]),
                         "top_sets": "; ".join(f'{short(r.collection, r.set)} ({r.nes:+.2f}, q {r.q:.2g}, q_scca {r.q_scca:.2g})' for r in sig.head(5).itertuples()),
                         "sets_gene_null": int(len(sig)), "sets_both": int(len(both)),
                         "heldout_corr": null.loc[c, "heldout_corr"], "null_mean": null.loc[c, "null_mean"],
                         "rho_auroc": float(r_rho.auroc.iloc[0]) if len(r_rho) else np.nan, "rho_q": float(r_rho.permutation_q.iloc[0]) if len(r_rho) else np.nan})
    return rows, set_rows, cat_rows

def plot_summary(rows, set_rows, cat_rows, a, fpath):
    """The dot heatmap: component poles x (leading gene sets | leading categories), top genes beside the rows
    """
    R = pd.DataFrame(rows); Sx = pd.DataFrame(set_rows); Cx = pd.DataFrame(cat_rows) if cat_rows else pd.DataFrame()
    if a.drop_technical: R = R[R.technical == 0].reset_index(drop=True)
    keys = list(zip(R.component, R.pole))
    sets = []
    for c, p in keys:
        s = Sx[(Sx.component == c) & (Sx.pole == p) & (Sx.q < a.q)].sort_values("nes", key=np.abs, ascending=False)
        for r in s.head(a.sets_per_pole).itertuples():
            if (r.collection, r.set) not in sets: sets.append((r.collection, r.set))
    catcols = []
    if len(Cx):
        for c, p in keys:
            s = Cx[(Cx.component == c) & (Cx.pole == p) & (Cx.q < a.q)].sort_values("ratio", ascending=False)
            for r in s.head(a.cats_per_pole).itertuples():
                if (r.column, r.category) not in catcols: catcols.append((r.column, r.category))
    n = len(keys)
    H = 0.34 * n + 3.4
    fig = plt.figure(figsize=(0.3 * (len(sets) + len(catcols)) + 7.5, H))
    gs = fig.add_gridspec(1, 3, width_ratios=[max(len(sets), 1), max(len(catcols), 1), 9], wspace=0.04, top=1 - 0.45 / H, bottom=2.6 / H)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    size = lambda q: 12 + 70 * np.clip(-np.log10(np.maximum(q, 1e-4)) / 4, 0, 1)
    for j, (col, name) in enumerate(sets):
        for i, (c, p) in enumerate(keys):
            r = Sx[(Sx.component == c) & (Sx.pole == p) & (Sx.set == name)]
            if not len(r): continue
            r = r.iloc[0]
            ax1.scatter(j, i, s=size(r.q), c=[r.nes], cmap=SIGNED_CMAP, vmin=-2.5, vmax=2.5, edgecolors='k' if r.both else 'none',
                        linewidths=0.8, alpha=1 if r.q < a.q else 0.35, zorder=3)
    for j, (col, name) in enumerate(catcols):
        for i, (c, p) in enumerate(keys):
            r = Cx[(Cx.component == c) & (Cx.pole == p) & (Cx.column == col) & (Cx.category == name)]
            if not len(r) or r.iloc[0].in_pole == 0: continue
            r = r.iloc[0]
            ax2.scatter(j, i, s=size(r.q), c=[np.log2(max(r.ratio, 1e-3))], cmap=SEQ_CMAP, vmin=0, vmax=2,
                        alpha=1 if r.q < a.q else 0.35, edgecolors='none', zorder=3)
    tech = R.technical.values == 1
    for ax, labels in ((ax1, [short(cl, nm) for cl, nm in sets]), (ax2, [category_label(cl, nm) for cl, nm in catcols])):
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=60, ha='right', rotation_mode='anchor', fontsize=6.5)
        ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(-0.6, max(len(labels), 1) - 0.4); ax.set_yticks(range(n)); ax.set_yticklabels([])
        ax.grid(True, color=LIGHT_GREY, lw=0.5); ax.set_axisbelow(True)
        for i in np.flatnonzero(tech): ax.axhspan(i - 0.5, i + 0.5, color=LIGHT_GREY, alpha=0.6, zorder=0)
        for i in range(2, n, 2): ax.axhline(i - 0.5, color=DARK_GREY, lw=0.6)
    ax1.set_yticklabels([f'{c} {"+" if p == "+" else "−"}  {nm}' for c, p, nm in zip(R.component, R.pole, R.name)], fontsize=6.5)
    for t, p in zip(ax1.get_yticklabels(), R.pole): t.set_color(POS if p == "+" else NEG)
    ax1.set_title('Gene sets (cell side)', fontsize=8); ax2.set_title('Categories (selected genes)', fontsize=8)
    ax3.set_ylim(n - 0.5, -0.5); ax3.axis('off')
    for i, r in enumerate(R.itertuples()):
        ax3.text(0.02, i, textwrap.shorten(r.top_genes.replace(' ', ', '), 70, placeholder='…'), fontsize=6, va='center',
                 color=DARK_GREY if not r.technical else '#9AA5AB')
        if r.pole == "+":
            ax3.text(1.0, i + 0.5, f'r {r.heldout_corr:.2f} (null {r.null_mean:.2f}); ρ AUROC {r.rho_auroc:.2f}, q {r.rho_q:.2g}',
                     fontsize=5.5, va='center', ha='right', color=DARK_GREY, transform=ax3.get_yaxis_transform())
    ax3.set_title('Top genes (structure correlation)', fontsize=8, loc='left')
    sm1 = plt.cm.ScalarMappable(cmap=SIGNED_CMAP, norm=matplotlib.colors.Normalize(-2.5, 2.5))
    sm2 = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=matplotlib.colors.Normalize(0, 2))
    for ax, sm, lab in ((ax1, sm1, 'NES'), (ax2, sm2, 'log2 observed / expected')): # below the panels, outside the grid (rows stay aligned)
        b = ax.get_position()
        cb = fig.colorbar(sm, cax=fig.add_axes([b.x0 + 0.15 * b.width, 0.25 / H, 0.7 * b.width, 0.1 / H]), orientation='horizontal')
        cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=5)
    handles = [Line2D([], [], marker='o', ls='', color=DARK_GREY, markersize=np.sqrt(size(qv)), label=f'q {qv:g}') for qv in (0.05, 0.001)] + \
              [Line2D([], [], marker='o', ls='', markerfacecolor='w', markeredgecolor='k', markersize=6, label=f'both nulls (q < {a.q:g})')]
    fig.legend(handles=handles, fontsize=6, frameon=False, loc='lower right', ncol=3)
    savefig(fig, fpath)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir")
    p.add_argument("--annotation", default=None, help="Marker categories CSV (marker and --category_columns)")
    p.add_argument("--category_columns", nargs='+', default=["lineage", "function"])
    p.add_argument("--names", default=None, help="CSV component, pole (+ / - / empty: both), name, reason: our names where they differ "
                   "from the proposal; name 'technical' marks a component")
    p.add_argument("--set_labels", default=os.path.join(HERE, '..', 'resources', 'gene_sets', 'set_labels.csv'),
                   help="CSV set, label: short readable set names for the figure and tables (missing sets: the MSigDB name)")
    p.add_argument("--drop_technical", action="store_true", help="Leave the technical components out of the figure (main text)")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--top_genes", type=int, default=8)
    p.add_argument("--sets_per_pole", type=int, default=3)
    p.add_argument("--cats_per_pole", type=int, default=3)
    a = p.parse_args()
    if a.set_labels and os.path.exists(a.set_labels):
        SET_LABELS.update(pd.read_csv(a.set_labels).set_index('set')['label'].to_dict())
    rows, set_rows, cat_rows = summarize(a.reasoning_dir, a)
    S = os.path.join(a.reasoning_dir, 'statistics')
    write(os.path.join(S, 'scca_component_summary.csv'), rows)
    write(os.path.join(S, 'scca_component_sets.csv'), set_rows)
    if cat_rows: write(os.path.join(S, 'scca_component_categories.csv'), cat_rows)
    plot_summary(rows, set_rows, cat_rows, a, os.path.join(a.reasoning_dir, 'plots', 'scca_component_summary' + ('_main' if a.drop_technical else '')))
    for r in rows:
        print(f'{r["component"]} {r["pole"]} [{r["selected"]} genes, {r["selected_stable"]} in >= 80% of folds] {r["name"]}'
              + (f' (proposed: {r["proposed_name"]})' if r["name"] != r["proposed_name"] else f' ({r["rule"]})'))
        print(f'    genes: {r["top_genes"]}\n    sets: {r["top_sets"] or "-"}\n    categories: {r["top_categories"] or "-"}')
