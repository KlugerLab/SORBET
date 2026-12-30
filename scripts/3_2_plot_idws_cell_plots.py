"""Per-graph maps of the IDWS (3_1): each cell coloured by its score (or its null z) for one p (blue - grey - red, high =
near label-1 tissue; z in [-3, 3], scores symmetric around the anchor graphs' base rate), as its outline (CosMx: a
locations file of polygons, by default the combined model's --locations; --polygons) or as a point at the cell file's
position; equal aspect, y down. One combined figure per graph label, graphs in natural order, one shared colorbar
(plots/idw_<value>_p<p>_<label name>_subset, e.g. idw_z_p10_responder_subset), and one per graph with its own colorbar
(plots/per_graph_<value>_p<p>/<graph>).

Rows of 3_1's output are aligned to the cell file by its saved graphs / vertices (checked).

Usage (from the repository root):
    python3 scripts/3_2_plot_idws_cell_plots.py REASONING_DIR [-p 2] [--value z|score] [--polygons auto|on|off]
        [--locations_file locs.p] [--px_size 0.12] [--label_names Non-responder Responder] [--ncols 6]
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from _style import COLOR, LABEL_CMAP, add_label_args, label_names, safe, add_tissue_args, outlines_for, tissue_map, display_extent, natural_key, savefig

def score_limits(anchor_values) -> tuple:
    """Colour limits of the raw score: symmetric around the anchor graphs' base rate b (mean of 2v - 1; the score at
    p -> 0), half-width 1 - |b| (within [-1, 1])
    """
    b = float(np.mean(2 * np.asarray(anchor_values, dtype=float) - 1))
    return b - (1 - abs(b)), b + (1 - abs(b))

def label_colorbar(fig, mappable, ax, label: str, names: dict, **kw):
    """A colorbar labelled, with the label names at its ends (label 1 at the top, red; label 0 at the bottom, blue)
    """
    cb = fig.colorbar(mappable, ax=ax, label=label, **kw)
    cb.ax.text(0.5, 1.02, names[1], transform=cb.ax.transAxes, ha='center', va='bottom', fontsize=7, color=COLOR[1])
    cb.ax.text(0.5, -0.02, names[0], transform=cb.ax.transAxes, ha='center', va='top', fontsize=7, color=COLOR[0])
    return cb

def draw(ax, gid, rows, values, cells, outlines, vlim, title):
    """One graph's cells (rows of the cell file) on ax: outlines if available, else points; returns the mappable
    """
    polys = outlines.get(gid, list(cells["vertices"][rows]))
    return tissue_map(ax, values[rows], LABEL_CMAP, *vlim, xy=None if polys is not None else cells["positions"][rows], polys=polys, title=title)

def aspect(xy) -> float:
    """Width / height of a set of positions as drawn (tile_pieces: CODEX's cores in a grid; clipped to [1/8, 8]; panels
    are sized by it)
    """
    w, h = display_extent(np.asarray(xy)[:, :2])
    return float(np.clip(w / max(h, 1e-9), 0.125, 8)) if w > 0 else 1.0

def plot_idw_subgraphs(cells: dict, values: np.ndarray, outlines, names: dict, vlim: tuple, cbar_label: str, title: str, ncols: int = 6,
        output_directory: str = None, combined_plot_fmt: str = "idw_scores_{0}_subset", graph_subdir: str = "per_graph"):
    """The maps: per graph label one combined figure (graphs in natural order, one shared colorbar; file name by the
    label name, combined_plot_fmt) and per graph one untitled figure (graph_subdir/<graph>); panels
    shaped by the tissues' width / height (wide graphs, e.g. several cores side by side, get wide panels and fewer columns)
    """
    cg = cells["graphs"]
    rows_of = {g: np.flatnonzero(cg == g) for g in sorted(set(cg), key=natural_key)}
    glabel = {g: int(cells["labels"][r[0]]) for g, r in rows_of.items()}
    for lab in (1, 0):
        subset = [g for g in rows_of if glabel[g] == lab]
        if not subset: continue
        a = np.sqrt(np.median([aspect(cells["positions"][rows_of[g]]) for g in subset])); pw, ph = 2.3 * a, 2.3 / a
        nc = min(len(subset), max(1, int(round(ncols / a)))); nrows = int(np.ceil(len(subset) / nc))
        fig, axes = plt.subplots(nrows, nc, figsize=(pw * nc + 0.9, (ph + 0.3) * nrows + 0.5), squeeze=False)
        for ax in axes.ravel(): ax.set_axis_off()
        for idx, gid in enumerate(subset):
            ax = axes[idx // nc, idx % nc]; ax.set_axis_on()
            m = draw(ax, gid, rows_of[gid], values, cells, outlines, vlim, gid)
        label_colorbar(fig, m, axes, cbar_label, names, shrink=min(0.8, 0.3 + 0.15 * nrows), pad=0.02)
        fig.suptitle(f'{names[lab]}: {title}', fontsize=10)
        if output_directory: savefig(fig, os.path.join(output_directory, combined_plot_fmt.format(safe(names[lab]))))
        else: plt.close(fig)

    for gid, rows in rows_of.items():
        a = np.sqrt(aspect(cells["positions"][rows]))
        fig, ax = plt.subplots(figsize=(3.4 * a + 0.8, 3.4 / a + 0.4))
        m = draw(ax, gid, rows, values, cells, outlines, vlim, None) # untitled: the SI atlas labels each tile (tissue, label), the caption gives alpha
        label_colorbar(fig, m, ax, cbar_label, names, shrink=0.8)
        if output_directory: savefig(fig, os.path.join(output_directory, graph_subdir, str(gid)))
        else: plt.close(fig)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("-p", "--distance_parameter", type=str, default="2")
    parser.add_argument("--value", type=str, default="z", choices=["score", "z"], help="The null z (default; range [-3, 3]) or the IDWS "
            "itself (symmetric around the anchor graphs' base rate, where it lies at small p)")
    parser.add_argument("--ncols", type=int, default=6, help="Maps per row of the combined figures")
    parser.add_argument("--idw_scores_filename", type=str, default="idw_scores.npz")
    add_tissue_args(parser)
    add_label_args(parser)
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_dir)
    with np.load(record.cell_embedding_file, allow_pickle=True) as f: # only what the maps need
        cells = {k: f[k] for k in ("graphs", "vertices", "labels", "positions")}
    cells["graphs"] = cells["graphs"].astype(str)
    S = np.load(os.path.join(record.embeddings_dir, opts.idw_scores_filename))
    if "graphs" in S.files: # 3_1's rows are the cell file's rows
        assert np.array_equal(S["graphs"].astype(str), cells["graphs"]) and np.array_equal(S["vertices"], cells["vertices"]), \
            f'{opts.idw_scores_filename} rows do not match the cell file (rerun 3_1 after 2_2)'
    p = float(opts.distance_parameter)
    key = f'{"z_" if opts.value == "z" else ""}p_{p:g}' # as 3_1 writes it
    assert key in S.files, f'{key} not in {opts.idw_scores_filename} ({S.files}); --value z needs the null (label anchors)'
    vlim = (-3, 3) if opts.value == "z" else (score_limits(S["anchor_values"]) if "anchor_values" in S.files and str(S["anchors"]) == "labels" else (-1, 1))

    names = label_names(opts.label_names, opts.reasoning_dir)
    outlines = outlines_for(opts.reasoning_dir, opts)
    print(f'maps: {"outlines" if outlines.ok else "points"}; {key}, colour range [{vlim[0]:.2f}, {vlim[1]:.2f}]')
    plot_idw_subgraphs(cells, S[key], outlines, names, vlim, 'CPS z' if opts.value == "z" else 'CPS',
            f'CPS{" z" if opts.value == "z" else ""} (α = {p:g})', ncols=opts.ncols, output_directory=record.plots_dir,
            combined_plot_fmt=f'idw_{opts.value}_p{p:g}_{{0}}_subset', graph_subdir=f'per_graph_{opts.value}_p{p:g}')
