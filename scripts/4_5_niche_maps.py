"""Niche analysis, step 5: tissue maps of the niche types (4_1), each cell coloured by its niche type, for chosen tissues
(e.g. the exemplars of 4_4). No fitting; reads 4_1's niches_<NAME>.npz and niche_types_<NAME>.csv and 2_2's cell file.

The niche colours are categorical and keep to the shared palette (red and blue stay for the labels). The legend names
each niche type by its most frequent center cell types (from niche_types_<NAME>.csv; unassigned left out).

Outputs (the reasoning directory):
    plots/niche_maps_<NAME>             one panel per tissue, in the order of --graphs, with the shared legend and a scale bar
    plots/niche_maps_<NAME>/<graph>     each tissue alone, without title or legend
    Cells are drawn as outlines when the locations hold them (CosMx; --polygons), else as points.

Usage (from the repository root):
    python3 scripts/4_5_niche_maps.py REASONING_DIR --graphs run_5612_fov_25 run_5612_fov_6 run_5612_fov_26 run_5612_fov_23
        [--states types] [--clinical outputs/report/clinical_cosmx.csv --category_column best_response] [--scalebar 100]
        [--polygons auto|on|off] [--label_names Non-responder Responder] [--ncols 4]
"""
import os, argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from _style import category_colors, add_label_args, label_names, add_tissue_args, outlines_for, tissue_map, state_name, savefig

def niche_legend(fp: str, k: int, top: int = 2) -> list:
    """Per niche type 'N<j>: <top center states with their shares>' (4_1's niche_types_<NAME>.csv)
    """
    T = pd.read_csv(fp).set_index("niche"); out = []
    for j in range(k):
        parts = [p.strip().rsplit(' ', 1) for p in str(T.loc[j, "top_center_states"]).split(';') if len(p.strip().rsplit(' ', 1)) == 2] # empty for a niche type without cells
        kept = [f'{state_name(s)} {100 * float(v):.0f}%' for s, v in parts if s != "unassigned"][:top]
        out.append(f'N{j}: ' + ', '.join(kept))
    return out

def scale_bar(ax, length: float):
    """A bar of length um at the bottom left of a tissue panel (y axis inverted by tissue_map), labelled
    """
    (x0, x1), (y1, y0) = ax.get_xlim(), ax.get_ylim()
    x, y = x0 + 0.03 * (x1 - x0), y1 - 0.03 * (y1 - y0)
    ax.plot([x, x + length], [y, y], color='k', lw=1.5, solid_capstyle='butt', zorder=5)
    ax.text(x + length / 2, y - 0.015 * (y1 - y0), f'{length:g} µm', ha='center', va='bottom', fontsize=6)

def draw(ax, g, cells, k, cmap, outlines, title=None, bar=0.0):
    m = cells["graphs"] == g
    polys = outlines.get(g, list(cells["vertices"][m])) if outlines is not None else None
    tissue_map(ax, cells["niche"][m].astype(float), cmap, -0.5, k - 0.5, xy=None if polys is not None else cells["xy"][m], polys=polys, title=title)
    if bar > 0: scale_bar(ax, bar)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir")
    p.add_argument("--graphs", nargs='+', required=True, help="Tissues to draw, in panel order")
    p.add_argument("--states", default="types", help="The 4_0 / 4_1 output name")
    p.add_argument("--clinical", default=None, help="CSV with graph and --category_column, for the panel titles")
    p.add_argument("--category_column", default="best_response")
    p.add_argument("--scalebar", type=float, default=100, help="Scale bar, um (0: none)")
    p.add_argument("--ncols", type=int, default=4)
    add_label_args(p); add_tissue_args(p)
    a = p.parse_args()
    rd = a.reasoning_dir; names = label_names(a.label_names, rd)
    Z = np.load(os.path.join(rd, 'embeddings', f'niches_{a.states}.npz'), allow_pickle=False)
    k = int(Z["k"]); glab = dict(zip(Z["graph_ids"].astype(str), Z["labels"].astype(int)))
    niche_of = {(g, v): n for g, v, n in zip(Z["graphs"].astype(str), Z["vertices"].astype(str), Z["niche"])}
    with np.load(os.path.join(rd, 'embeddings', 'cell_embeddings.npz'), allow_pickle=True) as Ce:
        cg, cv, xy = Ce["graphs"].astype(str), np.asarray(Ce["vertices"]), np.asarray(Ce["positions"], dtype=float)
    miss = [g for g in a.graphs if g not in glab]; assert not miss, f'--graphs: unknown {miss}'
    keep = np.isin(cg, a.graphs)
    # the cell file's vertices are the ids the outlines are keyed by
    cells = {"graphs": cg[keep], "vertices": cv[keep], "xy": xy[keep], "niche": np.array([niche_of[(g, str(v))] for g, v in zip(cg[keep], cv[keep])])}
    cat = {}
    if a.clinical:
        c = pd.read_csv(a.clinical, dtype=str).fillna(''); cat = dict(zip(c.graph, c[a.category_column]))
    outlines = outlines_for(rd, a) if a.polygons != "off" else None
    nk = [f'N{j}' for j in range(k)]; col = category_colors(nk); cmap = ListedColormap([col[n] for n in nk])
    leg = niche_legend(os.path.join(rd, 'statistics', f'niche_types_{a.states}.csv'), k)

    nc = min(a.ncols, len(a.graphs)); nr = int(np.ceil(len(a.graphs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc, 2.5 * nr + 0.5), squeeze=False)
    for ax, g in zip(axes.ravel(), a.graphs):
        draw(ax, g, cells, k, cmap, outlines, title=f'{cat.get(g) or names[glab[g]]}: {g}', bar=a.scalebar)
    for ax in axes.ravel()[len(a.graphs):]: ax.axis('off')
    fig.legend(handles=[Line2D([], [], marker='s', ls='', color=col[n], markersize=6, label=t) for n, t in zip(nk, leg)], fontsize=6.5, frameon=False,
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=min(3, k))
    savefig(fig, os.path.join(rd, 'plots', f'niche_maps_{a.states}'))
    for g in a.graphs:
        fig, ax = plt.subplots(figsize=(3, 3)); draw(ax, g, cells, k, cmap, outlines, bar=a.scalebar)
        savefig(fig, os.path.join(rd, 'plots', f'niche_maps_{a.states}', g))
    print(f'{len(a.graphs)} tissues -> {os.path.join(rd, "plots", f"niche_maps_{a.states}")}; ' + ('outlines' if outlines is not None and outlines.ok else 'points'))
