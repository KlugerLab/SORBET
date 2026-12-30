"""Gene-set enrichment figures shared by 5_4_scca_gene_set_enrichment.py (sCCA components) and 4_3_niche_markers.py
(niche groups).

summary_dotplot   gene sets (rows) x tested rankings (columns: sCCA component x side; niche groups), rows grouped and
                  labelled by collection (select_rows): the primary sets (curated_primary) always, in the order of
                  the primary list, then per other collection (Hallmark, curated secondary, optional ones) the sets with
                  q < the threshold in any column, the largest |NES| among those first (at most max_per_collection). Columns grouped under
                  headers (the component; the niche type). Colour: NES (the caller's colormap: SIGNED_CMAP for sCCA,
                  LABEL_CMAP for rankings by a label statistic); size: -log10 q down to the floor; outline: q < the
                  threshold; no dot: not tested there (too few panel genes, or no null).
leading_edge_panel  the top sets of one ranking (rows) x the genes of their leading edges (columns, by score): a square
                  coloured by the gene's score where the gene is in the set's leading edge, a grey dot where it is in the
                  set but outside the leading edge; above, each gene's score; right, the Jaccard index of the sets'
                  leading edges (values >= 0.5 printed). Rows ordered by average-linkage clustering of the Jaccard
                  distance (optimal leaf order), so sets carried by the same genes sit together: one signal, not several.
"""
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _style import DARK_GREY, SEQ_CMAP, fmt_p, frame

COLLECTION_ORDER = ["curated_primary", "hallmark", "curated_secondary", "curated", "reactome", "gobp", "celltypes"]
COLLECTION_NAMES = {"curated_primary": "Primary (curated)", "hallmark": "Hallmark", "curated_secondary": "Curated, secondary",
                    "curated": "Curated", "reactome": "Reactome", "gobp": "GO biological process", "celltypes": "Cell types"}

def set_label(collection: str, name: str, width: int = 55) -> str:
    """A set's row label: Hallmark sets without the HALLMARK_ prefix, cut to width
    """
    if collection == "hallmark" and name.startswith("HALLMARK_"): name = name[len("HALLMARK_"):]
    return name if len(name) <= width else name[:width - 1] + '…'

def select_rows(cells: dict, qthr: float, primary=(), max_per_collection: int = 25) -> list:
    """The rows of the summary dot plot, [(collection, set)], from cells {(collection, set, column): (nes, q)}: per
    collection in COLLECTION_ORDER, curated_primary in full (primary order, then any other name), every other collection
    its sets with q < qthr in some column, at most max_per_collection, ranked by the largest |NES| among those columns
    (as the sCCA pole names), then the lowest q (a permutation null puts many sets at its q floor: ranking by q alone,
    ties broken by name, would cut the list alphabetically)
    """
    best, seen = defaultdict(lambda: np.inf), set()
    top = defaultdict(float) # the largest |NES| among the set's columns with q < qthr
    for (col, name, _), (nes, q) in cells.items():
        seen.add((col, name))
        if np.isfinite(q):
            best[(col, name)] = min(best[(col, name)], q)
            if q < qthr and np.isfinite(nes): top[(col, name)] = max(top[(col, name)], abs(nes))
    rank = lambda c: COLLECTION_ORDER.index(c) if c in COLLECTION_ORDER else len(COLLECTION_ORDER)
    rows = []
    for col in sorted({c for c, _ in seen}, key=lambda c: (rank(c), c)):
        names = [n for c, n in seen if c == col]
        if col == "curated_primary":
            pos = {n: i for i, n in enumerate(primary)}
            names = sorted(names, key=lambda n: (pos.get(n, len(pos)), n))
        else:
            names = sorted([n for n in names if best[(col, n)] < qthr],
                           key=lambda n: (-top[(col, n)], best[(col, n)], n))[:max_per_collection]
        rows += [(col, n) for n in names]
    return rows

def summary_dotplot(cells: dict, rows: list, columns: list, col_labels: list, col_groups: list, cmap, qthr: float, floor: float,
                    color_label: str, title: str, fpath: str, vlim: float = 2.5, q_name: str = 'q', set_labels: dict = None):
    """The summary dot plot (module docstring) of cells {(collection, set, column): (nes, q)} over rows [(collection,
    set)] and columns (keys; col_labels their tick labels; col_groups [(header, [column indices])], or None); a gap row
    with the collection's name above each collection's sets; set_labels {set: short label} replaces the sets' names where
    given. Returns the figure's path, or None without rows
    """
    from _style import savefig
    if not rows: return None
    ypos, headers, y = [], [], 0
    for i, (col, _) in enumerate(rows):
        if i == 0 or col != rows[i - 1][0]:
            if i: y += 0.6
            headers.append((y, COLLECTION_NAMES.get(col, col))); y += 1
        ypos.append(y); y += 1
    nc = len(columns)
    floor = min(max(floor, 1e-12), 0.5); cap = -np.log10(floor) # a floor of 1 (no permutations) would scale every dot to 0 / 0
    size = lambda q: 8 + 70 * min(-np.log10(max(q, floor)), cap) / cap
    fig, ax = plt.subplots(figsize=(3.4 + 0.3 * nc, 1.5 + 0.19 * y), constrained_layout=True)
    for (col, name), yy in zip(rows, ypos):
        for j, key in enumerate(columns):
            v = cells.get((col, name, key))
            if v is None or not np.isfinite(v[0]) or not np.isfinite(v[1]): continue
            ax.scatter(j, yy, s=size(v[1]), c=[v[0]], cmap=cmap, vmin=-vlim, vmax=vlim, edgecolors='k' if v[1] < qthr else 'none',
                       linewidths=0.6, zorder=3)
    for yy, h in headers:
        ax.text(-0.45, yy, h, fontsize=6.5, fontweight='bold', va='center', ha='left', color=DARK_GREY)
        if yy > 0: ax.axhline(yy - 0.8, color='0.75', lw=0.6, zorder=1)
    ax.set_yticks(ypos); ax.set_yticklabels([(set_labels or {}).get(n) or set_label(c, n) for c, n in rows], fontsize=6)
    ax.set_xticks(range(nc)); ax.set_xticklabels(col_labels, fontsize=6.5, rotation=90)
    ax.set_xlim(-0.6, nc - 0.4); ax.set_ylim(y - 0.4, -0.6); frame(ax)
    if col_groups:
        tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for k, (header, idx) in enumerate(col_groups):
            ax.text(np.mean(idx), 1.005, header, transform=tr, fontsize=7, ha='center', va='bottom')
            if k: ax.axvline(min(idx) - 0.5, color='0.6', lw=0.8, zorder=1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(-vlim, vlim))
    cb = fig.colorbar(sm, ax=ax, shrink=min(1.0, 6 / max(y, 1) + 0.25), aspect=15); cb.set_label(color_label, fontsize=7); cb.ax.tick_params(labelsize=6)
    qs = [0.5, qthr, floor] if floor < qthr else [0.5, qthr]
    h = [Line2D([], [], ls='', marker='o', ms=np.sqrt(size(q)), mfc=DARK_GREY, mec='none',
                label=f'{q_name} {fmt_p(q, floor) if q <= floor else "= " + fmt_p(q)}') for q in qs]
    h.append(Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec='k', label=f'Outlined: {q_name} < {qthr:g}'))
    fig.legend(handles=h, frameon=False, fontsize=6, loc='outside lower center', ncol=2)
    ax.set_title(title, fontsize=8, pad=14 if col_groups else 6)
    savefig(fig, fpath)
    return fpath

def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0

def set_order(leading: list) -> np.ndarray:
    """Row order of the sets by average-linkage clustering of the Jaccard distance of their leading edges (optimal leaf
    order); the given order for fewer than 3 sets
    """
    n = len(leading)
    if n < 3: return np.arange(n)
    from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
    from scipy.spatial.distance import squareform
    D = np.array([[1 - jaccard(a, b) for b in leading] for a in leading]); np.fill_diagonal(D, 0)
    d = squareform(D, checks=False)
    return leaves_list(optimal_leaf_ordering(linkage(d, 'average'), d))

def leading_edge_panel(sets: list, scores: dict, cmap, score_label: str, title: str, fpath: str, max_genes: int = 45):
    """The leading-edge overlap panel (module docstring). sets: [dict(collection, name, members: the set's panel genes,
    leading: its leading-edge genes, text: the annotation after its name, e.g. NES and q)], scores {gene: score}. Genes kept:
    each set's max(2, max_genes / (2 x sets)) leading-edge genes of largest |score|, then those in the most leading edges
    (then the largest |score|) up to max_genes; the rest are left out (their number in the title). Rows numbered;
    the Jaccard matrix uses the numbers. Returns the path, or None
    """
    from _style import savefig
    if not sets: return None
    lead = [set(s["leading"]) for s in sets]
    count = defaultdict(int)
    for L in lead:
        for g in L: count[g] += 1
    strength = lambda g: (-count[g], -abs(scores.get(g, 0.0)), g)
    per_set = max(2, max_genes // (2 * len(sets))) # every set keeps its strongest genes (by |score|), so no row is empty
    genes = list(dict.fromkeys(g for L in lead for g in sorted(L, key=lambda g: (-abs(scores.get(g, 0.0)), g))[:per_set]))
    genes += [g for g in sorted(count, key=strength) if g not in genes][:max(0, max_genes - len(genes))]
    dropped = len(count) - len(genes)
    genes = sorted(genes, key=lambda g: (-scores.get(g, 0.0), g)) # positive scores left
    order = set_order(lead)
    sets, lead = [sets[i] for i in order], [lead[i] for i in order]
    ns, ng = len(sets), len(genes)
    vals = np.array([scores.get(g, np.nan) for g in genes])
    lim = max(float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0, 1e-3)
    fig = plt.figure(figsize=(3.6 + 0.15 * ng + 0.2 * ns, 1.9 + 0.22 * ns), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[max(ng, 4), max(0.5 * ns, 2.5)], height_ratios=[1.6, max(ns, 2)])
    top, ax, jx, lx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[0, 1])
    norm = matplotlib.colors.Normalize(-lim, lim)
    top.bar(range(ng), vals, color=cmap(norm(vals)), width=0.75, zorder=3)
    top.axhline(0, color='k', lw=0.6); top.set_xlim(-0.6, ng - 0.4); top.set_xticks([]); frame(top)
    top.set_ylabel(score_label, fontsize=6.5); top.tick_params(labelsize=6)
    for i, s in enumerate(sets):
        mem = set(s["members"])
        for j, g in enumerate(genes):
            if g in lead[i]:
                ax.scatter(j, i, s=34, marker='s', color=cmap(norm(scores.get(g, 0.0))), edgecolors='k', linewidths=0.3, zorder=3)
            elif g in mem:
                ax.scatter(j, i, s=6, color='0.6', edgecolors='none', zorder=2)
    ax.set_xticks(range(ng)); ax.set_xticklabels(genes, rotation=90, fontsize=6)
    ax.set_yticks(range(ns)); ax.set_yticklabels([f'{i + 1}. {set_label(s["collection"], s["name"], 45)}  ({s["text"]})' for i, s in enumerate(sets)], fontsize=6)
    ax.set_xlim(-0.6, ng - 0.4); ax.set_ylim(ns - 0.5, -0.5); frame(ax)
    J = np.array([[jaccard(a, b) for b in lead] for a in lead])
    im = jx.imshow(J, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect='auto')
    for i in range(ns):
        for j in range(ns):
            if i != j and J[i, j] >= 0.5: jx.text(j, i, f'{J[i, j]:.1f}'.lstrip('0'), ha='center', va='center', fontsize=5, color='w')
    jx.set_xticks(range(ns)); jx.set_xticklabels([str(i + 1) for i in range(ns)], fontsize=5.5); jx.set_yticks(range(ns))
    jx.set_yticklabels([str(i + 1) for i in range(ns)], fontsize=5.5); jx.set_title('Leading-edge Jaccard', fontsize=7)
    cb = fig.colorbar(im, ax=jx, location='bottom', shrink=0.9, aspect=12); cb.ax.tick_params(labelsize=5.5)
    h = [Line2D([], [], ls='', marker='s', ms=5, mfc='white', mec='k', label='In the leading edge (colour: score)'),
         Line2D([], [], ls='', marker='o', ms=3, mfc='0.6', mec='none', label='In the set, outside the leading edge')]
    lx.axis('off'); lx.legend(handles=h, frameon=False, fontsize=6, loc='center')
    top.set_title(title + (f' ({dropped} more leading-edge genes left out)' if dropped else ''), fontsize=8)
    savefig(fig, fpath)
    return fpath
