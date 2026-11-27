"""The example panels of the overview figure (Fig. 1a) from one graph (default CosMx run_5619_fov_12), cells
drawn as their outlines (the locations' polygons):
    1_tissue          the raw tissue: every cell's outline, one neutral fill
    1_tissue_cell_types   the same, cells coloured by cell type (4_0's cell_states_types.csv; --cell_types), with its
                      legend (1_tissue_cell_types_legend)
    2_knn_graph       the cell graph: k-nearest-neighbour edges (--k, default 6) between the cell centres over the tissue
    3_partition       one partition (a graph Voronoi partition of the bank; --seed, --draw): cells coloured by their patch,
                      arbitrary colours (adjacent patches differ; --color_seed)
    4_subgraph_predictions   that partition's out-of-fold patch predictions: each cell coloured by its patch's calibrated
                      probability (the run's calibration applied to the patch logit, as 1_7), label colormap 0 - 1
    4_subgraph_predictions_mean   each cell's 1_7 probability (its patch's calibrated probability, mean over the draws and
                      runs; heterogeneity_cells.npz), as the 1_7 maps
    5_graph_prediction       the whole tissue in one colour: the graph's out-of-fold probability from 1_7
                      (heterogeneity_graphs.csv: the mean over the CV runs), label colormap 0 - 1
    overview          the panels in a row with titles and the probability colorbar (a preview; the colorbars for the
                      figure: figures/colorbars.py)
The predictions come from the reference's cross-validation runs (no fitting): the repeat (--repeat, default the first that
has the run) in which the graph is a test graph; the dataset and the partition bank are rebuilt from the run's args.json, as
1_7_tissue_heterogeneity.py does (the bank check: the patch count of the draw must match the run's patch predictions).

1_7's outputs: --heterogeneity (default <learning_dir>/../heterogeneity/); cell types: --cell_types (default
<learning_dir>/../reasoning/statistics/cell_states_types.csv).

Outputs (--out_dir, default outputs/report/overview/<graph>/): each panel as .png / .svg / .pdf (SVG text as text), and
example.json (graph, label, seed, repeat, draw, cells, patches, edges, the 1_7 graph probability, this run's and this
draw's, and the cells per type).

Usage (from the repository root, where the data are):
    python3 scripts/figures/fig1a_overview.py [--graph run_5619_fov_12] [--learning_dir outputs/CosMx/learning/]
        [--run "abl_cosmx_ref_p_s{seed}_C0.1"] [--seed 0] [--repeat R] [--draw 0] [--k 6] [--scalebar 100] [--vector]
"""
import os, sys, json, glob, pickle, argparse, importlib.util

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # scripts/ (this file is in scripts/figures/)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from _style import LABEL_CMAP, LIGHT_GREY, DARK_GREY, qualitative, label_names, category_colors
import csv
TYPE_NAMES = {"Mal": "Malignant", "Endo.": "Endothelial", "T.CD4": "CD4 T cell", "T.CD8": "CD8 T cell", "T.cell": "T cell",
              "B.cell": "B cell", "NK": "NK cell", "CAF": "CAF", "unassigned": "Unassigned"} # legend names (CosMx states)

plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})

def load_heterogeneity_module():
    """1_7_tissue_heterogeneity.py as a module (run_options, load_fit_module)
    """
    spec = importlib.util.spec_from_file_location("heterogeneity", os.path.join(HERE, "1_7_tissue_heterogeneity.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def find_run(L: str, run: str, seed: int, repeat):
    """The _p run directory of the seed in --repeat, else in the first repeat that has it
    """
    name = run.replace('{seed}', str(seed))
    reps = [repeat] if repeat is not None else sorted(int(d.rsplit('_', 1)[-1]) for d in glob.glob(os.path.join(L, 'repeat_*')))
    for r in reps:
        d = os.path.join(L, f'repeat_{r}', 'perf', name)
        if os.path.exists(os.path.join(d, 'args.json')): return d, r
    raise SystemExit(f'no run {name} with args.json in {L} (repeats {reps})')

def test_predictions(run_dir: str, gf: str, draw: int):
    """The split in which gf is a test graph: (label, patch probabilities {patch: p} of the draw, the _f run's graph
    probability, the calibration (alpha, beta, scale) or None)
    """
    het = load_heterogeneity_module()
    patches, probs, labels, _, calib, _ = het.read_patch_run(run_dir, het.fold_checker())
    if gf not in labels or draw not in patches[gf]:
        raise SystemExit(f'{run_dir}: no held-out predictions for {gf}, draw {draw}')
    return labels[gf], patches[gf][draw], probs[gf], calib[gf]

def patch_colors(n: int, edges: np.ndarray, rng: np.random.Generator) -> list:
    """Arbitrary patch colours, adjacent patches different (greedy colouring in a random order over the patch graph)
    """
    nb = [set() for _ in range(n)]
    for i, j in edges.T:
        if i != j: nb[i].add(j); nb[j].add(i)
    palette = qualitative(max(12, max((len(s) for s in nb), default=0) + 1))
    palette = [palette[i] for i in rng.permutation(len(palette))]
    col = -np.ones(n, dtype=int)
    for i in rng.permutation(n):
        used = {col[j] for j in nb[i]}
        free = [c for c in range(len(palette)) if c not in used]
        col[i] = free[rng.integers(min(len(free), 4))] # a few choices: not always the first free colour
    return [palette[c] for c in col]

def tissue_axes(ax, polys):
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    allp = np.vstack(polys); pad = 0.02 * np.ptp(allp, axis=0).max()
    ax.set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad); ax.set_ylim(allp[:, 1].max() + pad, allp[:, 1].min() - pad) # y down

def draw_cells(ax, polys, facecolors, edgecolor='none', lw=0.0, raster=True, zorder=1):
    pc = PolyCollection(polys, facecolors=facecolors, edgecolors=edgecolor, linewidths=lw, rasterized=raster, zorder=zorder)
    ax.add_collection(pc)
    return pc

def scalebar(ax, polys, length: float):
    """A length-um bar at the bottom left (no label: the caption gives the length)
    """
    allp = np.vstack(polys); x0, y1 = allp[:, 0].min(), allp[:, 1].max()
    ax.plot([x0, x0 + length], [y1, y1], color='k', lw=1.5, solid_capstyle='butt', zorder=5)

def read_cell_types(fpath: str, graph: str) -> dict:
    """vertex -> state of the graph, and every state of the file (sorted: the colours are the same for every graph)
    """
    states, allstates = dict(), set()
    with open(fpath) as f:
        for r in csv.DictReader(f):
            allstates.add(r["state"])
            if r["graph"] == graph: states[str(r["vertex"])] = r["state"]
    assert states, f'{graph}: no cell types in {fpath}'
    return states, sorted(allstates, key=lambda s: (s.lower() == 'unassigned', s))

def heterogeneity_outputs(hdir: str, graph: str):
    """1_7's graph probability (heterogeneity_graphs.csv) and cell probabilities {vertex: p} (heterogeneity_cells.npz)
    """
    with open(os.path.join(hdir, 'heterogeneity_graphs.csv')) as f:
        row = next((r for r in csv.DictReader(f) if r["graph"] == graph), None)
    assert row is not None, f'{graph}: not in {hdir}/heterogeneity_graphs.csv'
    z = np.load(os.path.join(hdir, 'heterogeneity_cells.npz'), allow_pickle=False)
    sel = z["graph"] == graph
    return float(row["prob"]), int(row["runs"]), dict(zip(z["vertex"][sel].astype(str), z["prob"][sel].astype(float)))

def save(fig, out, name):
    for ext in ('png', 'svg', 'pdf'): fig.savefig(os.path.join(out, f'{name}.{ext}'), bbox_inches='tight', dpi=300, transparent=True)
    plt.close(fig)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", default="run_5619_fov_12", help="Graph id (file name without .pt)")
    p.add_argument("--learning_dir", default="outputs/CosMx/learning/")
    p.add_argument("--run", default="abl_cosmx_ref_p_s{seed}_C0.1", help="The reference's _p runs, with {seed}")
    p.add_argument("--seed", type=int, default=0, help="Run seed (also the partition bank's seed)")
    p.add_argument("--repeat", type=int, default=None, help="Repeat (default: the first that has the run)")
    p.add_argument("--draw", type=int, default=0, help="Partition draw (bank entry) among the run's test draws")
    p.add_argument("--k", type=int, default=6, help="Neighbours of the k-NN graph panel")
    p.add_argument("--color_seed", type=int, default=0, help="Seed of the arbitrary patch colours")
    p.add_argument("--scalebar", type=float, default=100, help="Scale bar on the tissue panel, um (0: none)")
    p.add_argument("--vector", action="store_true", help="Cells as vector shapes in SVG / PDF (default rasterized: smaller files)")
    p.add_argument("--panel_size", type=float, default=2.4, help="Panel width and height, inches")
    p.add_argument("--label_names", nargs=2, default=None, metavar=("LABEL0", "LABEL1"))
    p.add_argument("--heterogeneity", default=None, help="1_7's output directory (default <learning_dir>/../heterogeneity/)")
    p.add_argument("--cell_types", default=None, help="4_0's cell types (default <learning_dir>/../reasoning/statistics/cell_states_types.csv)")
    p.add_argument("--graphs_dirpath", default=None); p.add_argument("--locations", default=None); p.add_argument("--partition_cache", default=None)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    out = a.out_dir or os.path.join('outputs', 'report', 'overview', a.graph)
    os.makedirs(out, exist_ok=True)
    names = label_names(a.label_names, a.learning_dir)
    raster = not a.vector

    # the dataset and the partition bank of the run (as 1_7)
    run_dir, repeat = find_run(a.learning_dir, a.run, a.seed, a.repeat)
    het = load_heterogeneity_module()
    fit = het.load_fit_module()
    opts = het.run_options(fit, json.load(open(os.path.join(run_dir, 'args.json'))),
                           dict(graphs_dirpath=a.graphs_dirpath, locations=a.locations, partition_cache=a.partition_cache))
    from SORBET.learning.data_loading import load_dataset
    from SORBET.data_handling import spatial_edges, point_mean
    dataset = load_dataset(opts)
    dataset.seed = a.seed
    gf = f'{a.graph}.pt'
    assert gf in dataset.graphs, f'{a.graph} not in {opts.graphs_dirpath}'

    label, patch_p, run_prob, cal = test_predictions(run_dir, gf, a.draw)
    base = os.path.dirname(os.path.normpath(a.learning_dir))
    graph_prob, n_runs, cell_prob18 = heterogeneity_outputs(a.heterogeneity or os.path.join(base, 'heterogeneity'), a.graph)
    types, alltypes = read_cell_types(a.cell_types or os.path.join(base, 'reasoning', 'statistics', 'cell_states_types.csv'), a.graph)
    h = dataset.get(gf, a.draw)
    assign, mass, pedges = h.assign_1.numpy(), h.patch_mass.numpy().astype(float), h.edge_index_1.numpy()
    assert len(patch_p) == len(mass), f'draw {a.draw}: {len(patch_p)} patch predictions, {len(mass)} patches (other banks than the fit?)'
    calibrate = (lambda z: 1 / (1 + np.exp(-(cal[0] * z / cal[2] + cal[1])))) if cal is not None else (lambda z: 1 / (1 + np.exp(-z)))
    pv = np.clip(np.array([patch_p[j] for j in range(len(mass))]), 1e-7, 1 - 1e-7)
    logit, w = np.log(pv / (1 - pv)), mass / mass.sum()
    patch_prob = calibrate(logit) # the graph probability if every patch scored as this one (1_7's cell probability)
    draw_prob = float(calibrate((w * logit).sum())) # this draw's calibrated readout (the _f probability: the mean over draws)

    # cells: outlines and centres (um), k-NN edges on the polygon-vertex means (as the preprocessing)
    with open(opts.locations, 'rb') as f: locations = pickle.load(f)
    vertices = dataset.vertex_ids[gf]
    polys = [np.asarray(locations[a.graph][v], dtype=float).reshape(-1, 2) * opts.px_size for v in vertices]
    assert min(len(q) for q in polys) >= 3, f'{a.graph}: the locations hold points, not outlines'
    centres = np.asarray(dataset.coords[gf])
    missing = [v for v in vertices if str(v) not in types or str(v) not in cell_prob18]
    assert not missing, f'{a.graph}: {len(missing)} cells without a cell type or a 1_7 probability (e.g. {missing[:3]})'
    cell_type = [types[str(v)] for v in vertices]
    type_col = category_colors(alltypes)
    prob18 = np.array([cell_prob18[str(v)] for v in vertices])
    knn = spatial_edges(np.array([point_mean(locations[a.graph][v]) for v in vertices]), f'knn:{a.k}')
    knn = np.unique(np.sort(knn, axis=0), axis=1); knn = knn[:, knn[0] != knn[1]]
    print(f'{a.graph}: {names[label]}, {len(polys)} cells, {knn.shape[1]} k-NN edges (k {a.k}); run {os.path.basename(run_dir)} repeat {repeat}, '
          f'draw {a.draw}: {len(mass)} patches; graph probability (1_7, mean of {n_runs} runs) {graph_prob:.3f} (this run {run_prob:.3f}, '
          f'this draw\'s readout {draw_prob:.3f})')

    cols = patch_colors(len(mass), pedges, np.random.default_rng(a.color_seed))
    panels = [
        ('1_tissue', 'Tissue', lambda ax: (draw_cells(ax, polys, LIGHT_GREY, DARK_GREY, 0.15, raster),
                                           scalebar(ax, polys, a.scalebar) if a.scalebar > 0 else None)),
        ('1_tissue_cell_types', 'Cell types', lambda ax: (draw_cells(ax, polys, [type_col[s] for s in cell_type], 'white', 0.1, raster),
                                                          scalebar(ax, polys, a.scalebar) if a.scalebar > 0 else None)),
        ('2_knn_graph', f'Cell graph (k-NN, k = {a.k})', lambda ax: (
            draw_cells(ax, polys, LIGHT_GREY, 'none', 0, raster),
            ax.add_collection(LineCollection(centres[knn.T], colors=DARK_GREY, linewidths=0.25, rasterized=raster, zorder=2)),
            ax.scatter(centres[:, 0], centres[:, 1], s=0.6, c='k', linewidths=0, rasterized=raster, zorder=3))),
        ('3_partition', 'Partition (graph Voronoi)', lambda ax: draw_cells(ax, polys, [cols[j] for j in assign], raster=raster)),
        ('4_subgraph_predictions', 'Subgraph predictions', lambda ax: draw_cells(ax, polys, LABEL_CMAP(patch_prob[assign]), raster=raster)),
        ('4_subgraph_predictions_mean', 'Subgraph predictions (mean)', lambda ax: draw_cells(ax, polys, LABEL_CMAP(prob18), raster=raster)),
        ('5_graph_prediction', f'Graph prediction (p = {graph_prob:.2f})', lambda ax: draw_cells(ax, polys, [LABEL_CMAP(graph_prob)] * len(polys), raster=raster)),
    ]
    for name, _, draw in panels: # each panel alone, no title
        fig, ax = plt.subplots(figsize=(a.panel_size, a.panel_size))
        draw(ax); tissue_axes(ax, polys)
        save(fig, out, name)
    fig, axes = plt.subplots(1, len(panels), figsize=(a.panel_size * len(panels) + 0.8, a.panel_size + 0.5))
    for ax, (_, title, draw) in zip(axes, panels):
        draw(ax); tissue_axes(ax, polys); ax.set_title(title, fontsize=8)
    from matplotlib.patches import Patch
    present = [s for s in alltypes if s in set(cell_type)]
    handles = [Patch(facecolor=type_col[s], edgecolor='none', label=TYPE_NAMES.get(s, s)) for s in present]
    axes[1].legend(handles=handles, fontsize=5.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3)
    lf, lax = plt.subplots(figsize=(1.6, 0.18 * len(handles) + 0.2)); lax.axis('off')
    lax.legend(handles=handles, fontsize=7, frameon=False, loc='center left')
    save(lf, out, '1_tissue_cell_types_legend')
    sm = plt.cm.ScalarMappable(cmap=LABEL_CMAP, norm=matplotlib.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes[-3:], shrink=0.7, pad=0.02, ticks=[0, 0.5, 1]); cb.set_label('Probability', fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.suptitle(f'{a.graph} ({names[label]}); scale bar {a.scalebar:g} um', fontsize=8)
    save(fig, out, 'overview')

    json.dump({"graph": a.graph, "label": names[label], "seed": a.seed, "repeat": repeat, "draw": a.draw, "run": os.path.basename(run_dir),
               "cells": len(polys), "patches": int(len(mass)), "knn_k": a.k, "knn_edges": int(knn.shape[1]),
               "graph_probability": graph_prob, "graph_probability_runs": n_runs, "run_probability": run_prob,
               "draw_readout_probability": draw_prob, "cell_types": {s: cell_type.count(s) for s in present}, "calibration": cal,
               "patch_probability_range": [float(patch_prob.min()), float(patch_prob.max())], "scalebar_um": a.scalebar},
              open(os.path.join(out, 'example.json'), 'w'), indent=1)
    print(f'-> {out}/ (1_tissue[_cell_types] ... 5_graph_prediction, overview, the cell type legend; .png .svg .pdf; example.json)')
