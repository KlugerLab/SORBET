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
    carried by      which cells carry the pole (--profile, default the 4_0 cell types and 4_1 niche types of
                    embeddings/niches_<NAME>.npz; 'none' to skip): each cell's variate standardized within its tissue, averaged
                    per tissue over the cells of each cell type (niche type) with >= --profile_min_cells cells, then over the
                    tissues (each tissue counts once; groups in fewer than --profile_min_tissues tissues left out of the
                    names and the figure, kept in the CSV); pole-aligned (the + pole's value, or minus it for the - pole), so
                    above 0 means the type carries the pole. Descriptive; a type making up most of
                    a tissue (e.g. CosMx malignant cells) sits near 0 by construction, so read it against the others. For panels with few markers (IMC, CODEX), where
                    gene sets say little, this and the top markers are what the names rest on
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
    statistics/scca_component_cells.csv     per component, kind (cell type / niche) and group: the mean within-tissue variate
                                            (the + pole's direction), tissues and cells
    plots/scca_component_summary            rows: the component poles (named); left, the gene sets (the --sets_per_pole
                                            leading sets of each pole at gene q < --q; colour NES, size -log10 q, black
                                            outline: q_scca < --q too); then the categories (the --cats_per_pole leading
                                            per pole at q < --q; colour log2 observed / expected, size -log10 q); then the
                                            cell types carrying each pole (the --cells_per_pole leading per pole; colour the
                                            pole-aligned mean within-tissue variate); the top genes and the leading niches
                                            beside each row; technical components greyed

Set labels: short readable names from --set_labels (resources/gene_sets/set_labels.csv: Hallmark sets by topic, curated sets
by topic and first author), in the figure, the proposed names and the CSVs (label column). --drop_technical leaves the
technical components out of the figure (plots/scca_component_summary_main, the main-text version; the CSVs keep them).

Usage (from the repository root):
    python3 scripts/5_7_scca_component_summary.py REASONING_DIR [--annotation resources/marker_categories/cosmx.csv]
        [--names resources/scca_component_names/cosmx.csv] [--drop_technical] [--q 0.05] [--top_genes 8] [--sets_per_pole 3]
        [--cats_per_pole 3] [--set_labels resources/gene_sets/set_labels.csv] [--profile types|none] [--cells_per_pole 3]
    IMC / CODEX: --annotation resources/marker_categories/imc.csv --names resources/scca_component_names/imc.csv (codex)
"""
import os, argparse, textwrap

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pathlib import Path
from SORBET.reasoning import kept_components
from SORBET.data_handling import file_digest
from SORBET.learning import atomic_json
from SORBET.reasoning.enrichment import bh
from _style import POS, NEG, DARK_GREY, LIGHT_GREY, SIGNED_CMAP, SEQ_CMAP, frame, savefig, marker_name, state_name, typeset, write_csv as write, dataset_of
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

def cell_profiles(rd: str, name: str, n_components: int, min_cells: int) -> pd.DataFrame:
    """Per component, kind (cell type / niche) and group: the mean over tissues of the group's mean within-tissue
    standardized cell variate (5_3 scca_variates.npz u; the + pole's direction), with the tissues and cells counted
    """
    v = np.load(os.path.join(rd, 'statistics', 'scca_variates.npz'), allow_pickle=True)
    nz = np.load(os.path.join(rd, 'embeddings', f'niches_{name}.npz'), allow_pickle=True)
    key = lambda g, x: pd.Index([f'{a_}|{b_}' for a_, b_ in zip(np.asarray(g).astype(str), np.asarray(x).astype(str))])
    idx = key(nz['graphs'], nz['vertices']).get_indexer(key(v['graphs'], v['vertices']))
    assert (idx >= 0).mean() > 0.99, f'niches_{name}.npz and scca_variates.npz: {np.mean(idx < 0):.1%} of the variate cells unmatched'
    ok = idx >= 0
    groups = {"cell type": np.array([state_name(x, plain=True) for x in np.asarray(nz['states']).astype(str)[idx[ok]]]), "niche": np.array([f'N{int(k)}' for k in nz['niche'][idx[ok]]])}
    graphs = np.asarray(v['graphs']).astype(str)[ok]
    rows = []
    for j in range(min(n_components, v['u'].shape[1])):
        u = pd.Series(v['u'][ok, j])
        z = (u - u.groupby(graphs).transform('mean')) / u.groupby(graphs).transform('std').replace(0, np.nan)
        for kind, lab in groups.items():
            d = pd.DataFrame({"g": graphs, "k": lab, "z": z.values})
            d = d[~d.k.str.lower().isin(["unassigned", state_name("unassigned").lower()])]
            per = d.groupby(["k", "g"]).z.agg(["mean", "size"]).reset_index()
            per = per[per["size"] >= min_cells]
            for k, p in per.groupby("k"):
                rows.append({"component": f'C{j + 1}', "kind": kind, "group": k, "mean_z": p["mean"].mean(), "tissues": len(p), "cells": int(p["size"].sum())})
    return pd.DataFrame(rows)

def carried(prof: pd.DataFrame, c: str, kind: str, sign: int, k: int, min_tissues: int = 5) -> list:
    """The k groups of a kind carrying the pole most (pole-aligned mean above 0), as (group, aligned value)
    """
    if prof is None or not len(prof): return []
    p = prof[(prof.component == c) & (prof.kind == kind) & (prof.tissues >= min_tissues)]
    al = (sign * p.mean_z).values
    o = np.argsort(-al)
    return [(p.group.iloc[i], al[i]) for i in o[:k] if al[i] > 0]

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
    fe = os.path.join(S, 'scca_enrichment.csv') # absent when 5_4 ran with --annotation_only on its own (IMC): no gene sets
    enr = pd.read_csv(fe) if os.path.exists(fe) else pd.DataFrame(columns=["component", "side", "collection", "set", "test", "size", "nes", "q", "q_scca"])
    enr = enr[enr.test == "ranked"]
    null = pd.read_csv(os.path.join(S, 'scca_null.csv')).set_index('component')
    resp = pd.read_csv(os.path.join(S, 'scca_response.csv'))
    cats = pd.read_csv(a.annotation).set_index('marker') if a.annotation else None
    columns = [c for c in a.category_columns if cats is not None and c in cats.columns]
    names = pd.read_csv(a.names, dtype=str).fillna('') if a.names else pd.DataFrame(columns=["component", "pole", "name", "reason"])
    bad = sorted(set(names.pole) - {"+", "-", ""})
    assert not bad, f'--names {a.names}: poles must be +, - or empty (found {bad})'
    assert not names.duplicated(["component", "pole"]).any(), f'--names {a.names}: more than one row for a component and pole'
    technical = set(names[names.name.str.lower() == "technical"].component)
    prof = cell_profiles(rd, a.profile, Cn, a.profile_min_cells) if a.profile.lower() != 'none' else None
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
                         "carried_by": "; ".join(f'{g} ({v_:+.2f})' for g, v_ in carried(prof, c, "cell type", sign, a.cells_per_pole, a.profile_min_tissues)),
                         "niches": "; ".join(f'{g} ({v_:+.2f})' for g, v_ in carried(prof, c, "niche", sign, 2, a.profile_min_tissues)),
                         "top_categories": "; ".join(f'{r["category"]} ({r["in_pole"]}/{r["in_panel"]}, x{r["ratio"]:.1f}, q {r["q"]:.2g})' for r in catsig[:4]),
                         "top_sets": "; ".join(f'{short(r.collection, r.set)} ({r.nes:+.2f}, q {r.q:.2g}, q_scca {r.q_scca:.2g})' for r in sig.head(5).itertuples()),
                         "sets_gene_null": int(len(sig)), "sets_both": int(len(both)),
                         "heldout_corr": null.loc[c, "heldout_corr"], "null_mean": null.loc[c, "null_mean"],
                         "rho_auroc": float(r_rho.auroc.iloc[0]) if len(r_rho) else np.nan, "rho_q": float(r_rho.permutation_q.iloc[0]) if len(r_rho) else np.nan})
    return rows, set_rows, cat_rows, prof

def plot_summary(rows, set_rows, cat_rows, a, fpath, prof=None):
    """The dot heatmap: component poles x (leading gene sets | leading categories), top genes beside the rows
    """
    R = pd.DataFrame(rows); Sx = pd.DataFrame(set_rows) if set_rows else pd.DataFrame(columns=["component", "pole", "collection", "set", "nes", "q", "both"]); Cx = pd.DataFrame(cat_rows) if cat_rows else pd.DataFrame()
    if a.drop_technical:
        R = R[R.technical == 0].reset_index(drop=True)
        if R.empty:
            for ext in ('png', 'svg', 'pdf'): Path(f'{fpath}.{ext}').unlink(missing_ok=True)
            return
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
    cellcols = []
    if prof is not None and len(prof):
        for c, p in keys:
            for g, _ in carried(prof, c, "cell type", 1 if p == "+" else -1, a.cells_per_pole, a.profile_min_tissues):
                if g not in cellcols: cellcols.append(g)
    n = len(keys)
    # panels with something to show (a protein panel may have no gene set or category at q < --q); at least 3 columns wide
    # so their titles and colourbars stay readable
    labels = {"sets": [short(cl, nm) for cl, nm in sets], "cats": [category_label(cl, nm) for cl, nm in catcols], "cells": cellcols}
    panels = [k for k in ("sets", "cats", "cells") if labels[k]] or ["sets"]
    longest = max([len(x) for k in panels for x in labels[k]] + [8])
    H = 0.34 * n + 1.4 + 0.045 * longest # the bottom margin follows the longest rotated column label
    fig = plt.figure(figsize=(0.3 * sum(max(len(labels[k]), 3) for k in panels) + 7.5, H))
    gs = fig.add_gridspec(1, len(panels) + 1, width_ratios=[max(len(labels[k]), 3) for k in panels] + [9], wspace=0.06,
                          top=1 - 0.55 / H, bottom=(0.75 + 0.045 * longest) / H)
    A = {k: fig.add_subplot(gs[j]) for j, k in enumerate(panels)}; ax3 = fig.add_subplot(gs[len(panels)])
    size = lambda q: 12 + 70 * np.clip(-np.log10(np.maximum(q, 1e-4)) / 4, 0, 1)
    if "sets" in A:
        for j, (col, name) in enumerate(sets):
            for i, (c, p) in enumerate(keys):
                r = Sx[(Sx.component == c) & (Sx.pole == p) & (Sx.set == name)]
                if not len(r): continue
                r = r.iloc[0]
                A["sets"].scatter(j, i, s=size(r.q), c=[r.nes], cmap=SIGNED_CMAP, vmin=-2.5, vmax=2.5, edgecolors='k' if r.both else 'none',
                                  linewidths=0.8, alpha=1 if r.q < a.q else 0.35, zorder=3)
    if "cats" in A:
        for j, (col, name) in enumerate(catcols):
            for i, (c, p) in enumerate(keys):
                r = Cx[(Cx.component == c) & (Cx.pole == p) & (Cx.column == col) & (Cx.category == name)]
                if not len(r) or r.iloc[0].in_pole == 0: continue
                r = r.iloc[0]
                A["cats"].scatter(j, i, s=size(r.q), c=[np.log2(max(r.ratio, 1e-3))], cmap=SEQ_CMAP, vmin=0, vmax=2,
                                  alpha=1 if r.q < a.q else 0.35, edgecolors='none', zorder=3)
    if "cells" in A:
        for j, g in enumerate(cellcols):
            for i, (c, p) in enumerate(keys):
                r = prof[(prof.component == c) & (prof.kind == "cell type") & (prof.group == g)]
                if not len(r): continue
                v_ = (1 if p == "+" else -1) * r.mean_z.iloc[0]
                A["cells"].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=SIGNED_CMAP(0.5 + np.clip(v_, -1, 1) / 2), zorder=1))
    tech = R.technical.values == 1
    titles = {"sets": 'Gene sets\n(cell side)', "cats": 'Categories\n(selected genes)', "cells": 'Carried by\n(cell types)'}
    for k, ax in A.items():
        lab = labels[k]
        ax.set_xticks(range(len(lab))); ax.set_xticklabels([typeset(x) for x in lab] if k == "cells" else lab, rotation=60, ha='right', rotation_mode='anchor', fontsize=6.5)
        ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(-0.6, max(len(lab), 3) - 0.4); ax.set_yticks(range(n)); ax.set_yticklabels([])
        ax.grid(True, color=LIGHT_GREY, lw=0.5); ax.set_axisbelow(True)
        for i in np.flatnonzero(tech): ax.axhspan(i - 0.5, i + 0.5, color=LIGHT_GREY, alpha=0.6, zorder=0)
        for i in range(2, n, 2): ax.axhline(i - 0.5, color=DARK_GREY, lw=0.6)
        ax.set_title(titles[k], fontsize=7.5)
    first = A[panels[0]]
    first.set_yticklabels([f'{c} {"+" if p == "+" else "−"}  {nm}' for c, p, nm in zip(R.component, R.pole, R.name)], fontsize=6.5)
    for t, p in zip(first.get_yticklabels(), R.pole): t.set_color(POS if p == "+" else NEG)
    ax3.set_ylim(n - 0.5, -0.5); ax3.axis('off')
    for i, r in enumerate(R.itertuples()):
        genes = ', '.join(marker_name(g) for g in r.top_genes.split())
        if r.niches: genes += f'  |  {r.niches.replace("; ", ", ")}'
        ax3.text(0.02, i, textwrap.shorten(genes, 90, placeholder='…'), fontsize=6, va='center',
                 color=DARK_GREY if not r.technical else '#9AA5AB')
        if r.pole == "+":
            ax3.text(1.0, i + 0.5, f'r {r.heldout_corr:.2f} (null {r.null_mean:.2f}); ρ AUROC {r.rho_auroc:.2f}, q {r.rho_q:.2g}',
                     fontsize=5.5, va='center', ha='right', color=DARK_GREY, transform=ax3.get_yaxis_transform())
    feature = 'genes' if dataset_of(a.reasoning_dir) in (None, 'cosmx') else 'markers' # protein panels (IMC, CODEX)
    ax3.set_title(f'Top {feature} (structure correlation)' + ('  |  leading niches' if prof is not None and len(prof) else ''), fontsize=7.5, loc='left')
    bars = {"sets": (SIGNED_CMAP, (-2.5, 2.5), 'NES'), "cats": (SEQ_CMAP, (0, 2), 'log2 observed / expected'),
            "cells": (SIGNED_CMAP, (-1, 1), 'within-tissue score\n(pole-aligned, s.d.)')}
    for k, ax in A.items(): # below the panels, outside the grid (rows stay aligned)
        if not labels[k]: continue
        cm, (lo, hi), lab = bars[k]
        b = ax.get_position()
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=matplotlib.colors.Normalize(lo, hi)),
                          cax=fig.add_axes([b.x0 + 0.15 * b.width, 0.3 / H, 0.7 * b.width, 0.1 / H]), orientation='horizontal')
        cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=5)
    handles = [Line2D([], [], marker='o', ls='', color=DARK_GREY, markersize=np.sqrt(size(qv)), label=f'q {qv:g}') for qv in (0.05, 0.001)] + \
              [Line2D([], [], marker='o', ls='', markerfacecolor='w', markeredgecolor='k', markersize=6, label=f'both nulls (q < {a.q:g})')]
    if labels["sets"] or labels["cats"]: fig.legend(handles=handles, fontsize=6, frameon=False, loc='lower right', ncol=3) # dot sizes: only with a dot panel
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
    p.add_argument("--profile", default="types", help="The 4_1 output name for the cell-type / niche profile (embeddings/niches_<NAME>.npz); 'none': skip")
    p.add_argument("--profile_min_cells", type=int, default=10, help="Cells of a type in a tissue for the tissue to count")
    p.add_argument("--profile_min_tissues", type=int, default=5, help="Tissues a cell type / niche must be counted in to name a pole")
    p.add_argument("--cells_per_pole", type=int, default=3)
    a = p.parse_args()
    if kept_components(os.path.join(a.reasoning_dir, 'models'), 1) == 0:
        stats_dir = Path(a.reasoning_dir) / 'statistics'
        stats_dir.mkdir(exist_ok=True)
        columns = {
            "summary": "component pole name proposed_name rule reason technical selected selected_stable top_genes carried_by niches top_categories top_sets sets_gene_null sets_both heldout_corr null_mean rho_auroc rho_q",
            "sets": "component pole collection set label size nes q q_scca both neighbourhood_blocks",
            "categories": "component pole column category in_pole in_panel ratio p q",
            "cells": "component kind group mean_z tissues cells",
        }
        for name, fields in columns.items():
            pd.DataFrame(columns=fields.split()).to_csv(stats_dir / f'scca_component_{name}.csv', index=False)
        (stats_dir / 'scca_component_summary_provenance.json').unlink(missing_ok=True)
        for stem in ('scca_component_summary', 'scca_component_summary_main'):
            for ext in ('png', 'svg', 'pdf'):
                (Path(a.reasoning_dir) / 'plots' / f'{stem}.{ext}').unlink(missing_ok=True)
        print('No retained sCCA components. Wrote empty component summaries.')
        raise SystemExit(0)
    if a.set_labels and os.path.exists(a.set_labels):
        SET_LABELS.update(pd.read_csv(a.set_labels).set_index('set')['label'].to_dict())
    model_file = Path(a.reasoning_dir) / 'models' / 'scca_model.p'
    signature = file_digest(model_file)
    rows, set_rows, cat_rows, prof = summarize(a.reasoning_dir, a)
    S = os.path.join(a.reasoning_dir, 'statistics')
    if not rows: raise ValueError('The sCCA component summary is empty despite the nonzero selection')
    summary = Path(S) / 'scca_component_summary.csv'
    if file_digest(model_file) != signature: raise ValueError('sCCA model changed while generating its component summary')
    write(summary, rows)
    atomic_json(Path(S) / 'scca_component_summary_provenance.json',
                {"model_sha256": signature, "summary_sha256": file_digest(summary)})
    write(os.path.join(S, 'scca_component_sets.csv'), set_rows)
    if cat_rows: write(os.path.join(S, 'scca_component_categories.csv'), cat_rows)
    if prof is not None and len(prof): write(os.path.join(S, 'scca_component_cells.csv'), prof.to_dict('records'))
    plot_summary(rows, set_rows, cat_rows, a, os.path.join(a.reasoning_dir, 'plots', 'scca_component_summary' + ('_main' if a.drop_technical else '')), prof)
    for r in rows:
        print(f'{r["component"]} {r["pole"]} [{r["selected"]} genes, {r["selected_stable"]} in >= 80% of folds] {r["name"]}'
              + (f' (proposed: {r["proposed_name"]})' if r["name"] != r["proposed_name"] else f' ({r["rule"]})'))
        print(f'    genes: {r["top_genes"]}\n    sets: {r["top_sets"] or "-"}\n    categories: {r["top_categories"] or "-"}\n    carried by: {r["carried_by"] or "-"}; niches {r["niches"] or "-"}')
