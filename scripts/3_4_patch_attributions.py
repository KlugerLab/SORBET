"""Exact attributions of a combined patch model (fitted with --all_graphs) from its cell / patch embedding files.

The patch logit is linear in the standardized patch representation: logit_p = sum_j w_j rn_pj + b, so every quantity
below is an exact decomposition, not an approximation:
    columns     per representation column ("<marker>|<block>": own, hop1, hop2, ...): its head weight w (per sd of the
                column) and the column's mixture weights over the patch statistics (max, mean, q90, q75)
                -> statistics/attribution_columns.csv; per marker x block -> attribution_markers.csv and the heatmap
                plots/attribution_marker_blocks of the top markers (head weight per sd, label 1 red, label 0 blue)
    graphs      per graph, the readout (the readout-weighted mean patch logit, averaged over the saved draws) split
                into per-column contributions sum_p a_p w_j rn_pj (+ b) -> statistics/attribution_graphs.npz (graphs x
                columns), attribution_graph_blocks.csv (per block); with the model's calibration, f = the graph
                probability and a = with the graph-derived columns removed (f - a: what the neighbourhood columns add
                to that graph); plots/attribution_top_markers (mean contribution per label of the top markers: label 1
                red, label 0 blue)
    patches     per patch, its logit split per block -> statistics/attribution_patch_blocks.npz
    cells       per graph, each cell's score at its position (the logit of the cell file's row: by default (2_2 --niche_hops 2) the
                cell's 2-hop niche pooled as a patch; with --niche_hops 0, its own columns h_i as a one-cell patch) -> plots/cell_scores/<graph>.png
                (label 1 red, label 0 blue, symmetric at the 95th percentile of |logit| over the cells below the +-10 clip; CosMx: the cells'
                outlines from the combined model's locations (--polygons / --locations_file / --px_size), else points)
Checks (printed): the contributions sum to the saved logits / readouts.
Labels named by --label_names (default from the dataset in the path); markers without IMC channel prefixes.

Usage: python3 scripts/3_4_patch_attributions.py <reasoning_dir> [--top_k 25] [--max_graphs 12] [--no_cell_maps]
    [--label_names NDB DCB] [--polygons auto]
"""
import os, sys, csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import SORBET.learning as learning
import SORBET.reasoning as reasoning
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import (COLOR, LABEL_CMAP, frame, refline, marker_name, block_name, add_label_args, label_names, add_tissue_args,
                    outlines_for, tissue_map, display_extent)
from matplotlib.ticker import MaxNLocator

def split_column(name: str):
    """(marker, block) of a column name ("<marker>|<block>"; learned units "<layer>|<unit>" or "<proj>|<unit>": (unit, block))
    """
    a, b = str(name).rsplit('|', 1)
    return (f'unit {b}', a) if a.startswith(('layer', 'proj')) else (a, b)

def savefig(fig, fpath):
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    fig.savefig(f'{fpath}.svg', format='svg', bbox_inches='tight', transparent=True)
    fig.savefig(f'{fpath}.png', format='png', dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--top_k", type=int, default=25, help="Markers in the heatmap / bar plot")
    parser.add_argument("--max_graphs", type=int, default=12, help="Graphs with niche-score maps (0: all)")
    parser.add_argument("--no_cell_maps", action="store_true")
    add_label_args(parser); add_tissue_args(parser)
    opts = parser.parse_args()
    names = label_names(opts.label_names, opts.reasoning_dir)
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    model, info = learning.load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), torch.device('cpu'))
    assert getattr(model, "reweight", "none") == "none", ('the combined model has a reweighted read-out (--reweight): the contributions '
            'here are rebuilt with the fixed read-out weights (patch mass or uniform) and would not sum to its logit')
    P = reasoning.load_embeddings(record.subgraph_embedding_file)
    cols = [str(c) for c in P["columns"]]
    w, b = P["head_weight"].astype(np.float64), float(P["head_bias"])
    gm = P["graph_mask"].astype(bool)
    mix, stats = P["mixture"], [str(s) for s in P["stats"]]
    os.makedirs(record.statistics_dir, exist_ok=True)

    # columns: head weights and mixture weights
    mk = [split_column(c) for c in cols]
    with open(os.path.join(record.statistics_dir, 'attribution_columns.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['column', 'marker', 'block', 'graph_derived', 'head_weight', 'abs_weight', *[f'mix_{s}' for s in stats], 'main_statistic'])
        for j in np.argsort(-np.abs(w)):
            wr.writerow([cols[j], *mk[j], int(gm[j]), w[j], abs(w[j]), *mix[j], stats[int(np.argmax(mix[j]))]])
    blocks = list(dict.fromkeys(bl for _, bl in mk))
    markers = list(dict.fromkeys(m for m, bl in mk if not bl.startswith(('layer', 'proj'))))
    mblocks = list(dict.fromkeys(bl for m, bl in mk if m in markers)) # the blocks of per-marker columns (not learned units)
    W = np.zeros((len(markers), len(mblocks)))
    for j, (m, bl) in enumerate(mk):
        if m in markers: W[markers.index(m), mblocks.index(bl)] = w[j]
    order = np.argsort(-np.abs(W).sum(1))
    with open(os.path.join(record.statistics_dir, 'attribution_markers.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['marker', *[f'w_{bl}' for bl in mblocks], 'sum_abs_weight'])
        for i in order: wr.writerow([markers[i], *W[i], np.abs(W[i]).sum()])
    top = order[:opts.top_k]
    if not len(top): print('no per-marker columns (every column a learned unit): no marker heatmap')
    else:
        fig, ax = plt.subplots(figsize=(2.6 + 0.55 * len(mblocks), 0.24 * len(top) + 1.4))
        vmax = float(np.abs(W[top]).max()) or 1.0
        im = ax.imshow(W[top], cmap=LABEL_CMAP, vmin=-vmax, vmax=vmax, aspect='auto')
        ax.set_yticks(range(len(top))); ax.set_yticklabels([marker_name(markers[i]) for i in top], fontsize=7)
        ax.set_xticks(range(len(mblocks))); ax.set_xticklabels([block_name(bl) for bl in mblocks], rotation=45, ha='right', fontsize=8)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, shrink=min(0.6, 6 / max(len(top), 1) + 0.25), pad=0.03)
        cb.set_label('Linear-layer weight', fontsize=8); cb.ax.tick_params(labelsize=7)
        savefig(fig, os.path.join(record.plots_dir, 'attribution_marker_blocks'))

    # patches: per-block contributions (exact: they sum to the logit)
    E = P["standardized"].astype(np.float64) * w # = the head-weighted representation
    logit = E.sum(1) + b
    err_p = float(np.max(np.abs(1 / (1 + np.exp(-logit)) - P["predictions"])))
    bidx = {bl: np.array([j for j, (_, x) in enumerate(mk) if x == bl]) for bl in blocks}
    PB = np.stack([E[:, bidx[bl]].sum(1) for bl in blocks], 1)
    np.savez(os.path.join(record.statistics_dir, 'attribution_patch_blocks.npz'), contributions=PB, blocks=np.array(blocks),
             subgraphs=P["subgraphs"].astype(str), graphs=P["graphs"].astype(str), draws=P["draws"], labels=P["labels"], bias=b)

    # graphs: readout-weighted contributions, averaged over draws; f and a with the calibration
    readout = info["params"].get("readout", "marker")
    alpha, beta, scale = (float(model.cal_alpha), float(model.cal_beta), float(model.cal_scale)) if bool(model.calibrated) else (1.0, 0.0, 1.0)
    G = defaultdict(list) # graph -> per draw (contributions, readout, ablated readout)
    graphs, draws = P["graphs"].astype(str), P["draws"]
    for g in np.unique(graphs):
        for d in np.unique(draws[graphs == g]):
            m = (graphs == g) & (draws == d)
            a = P["mass"][m].astype(np.float64) if readout == "marker" else np.ones(int(m.sum()))
            a = a / a.sum()
            c = a @ E[m]
            G[g].append((c, float(c.sum() + b), float(c[~gm].sum() + b)))
    gids = sorted(G)
    C = np.stack([np.mean([x[0] for x in G[g]], 0) for g in gids])
    sig = lambda v: 1 / (1 + np.exp(-v))
    f = np.array([np.mean([sig(alpha * x[1] / scale + beta) for x in G[g]]) for g in gids])
    a_ = np.array([np.mean([sig(alpha * x[2] / scale + beta) for x in G[g]]) for g in gids])
    if list(model.pool_stats) != ["mean"]: # the decomposition is of the weighted-mean readout; f / a need the model's mixture
        print(f'note: the model reads out a mixture of {model.pool_stats}; f and a (the weighted-mean readout) are not written')
        f, a_ = np.full(len(gids), np.nan), np.full(len(gids), np.nan)
    lab = np.array([int(P["labels"][graphs == g][0]) for g in gids])
    rd = np.array([np.mean([x[1] for x in G[g]]) for g in gids])
    err_g = float(np.max(np.abs(C.sum(1) + b - rd)))
    np.savez(os.path.join(record.statistics_dir, 'attribution_graphs.npz'), contributions=C, graphs=np.array(gids), labels=lab,
             columns=np.array(cols), bias=b, readout=rd, f=f, a=a_)
    with open(os.path.join(record.statistics_dir, 'attribution_graph_blocks.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['graph', 'label', 'readout', 'bias', *[f'c_{bl}' for bl in blocks], 'f', 'a', 'f_minus_a'])
        for i, g in enumerate(gids):
            wr.writerow([g, lab[i], rd[i], b, *[C[i, bidx[bl]].sum() for bl in blocks], f[i], a_[i], f[i] - a_[i]])
    MC = np.zeros((len(gids), len(markers))) # per graph and marker, summed over blocks
    for j, (m, bl) in enumerate(mk):
        if m in markers: MC[:, markers.index(m)] += C[:, j]
    diff = MC[lab == 1].mean(0) - MC[lab == 0].mean(0) if len(set(lab)) > 1 else MC.mean(0)
    top = np.argsort(-np.abs(diff))[:opts.top_k]
    fig, ax = plt.subplots(figsize=(5, 0.26 * len(top) + 1.4))
    yy = np.arange(len(top))
    for k, lv in enumerate((1, 0)): # label 1 above label 0 in each row
        if (lab == lv).any(): ax.barh(yy + (k - 0.5) * 0.4, MC[lab == lv][:, top].mean(0), height=0.4, color=COLOR[lv], label=names[lv])
    ax.set_yticks(yy); ax.set_yticklabels([marker_name(markers[i]) for i in top], fontsize=7); ax.set_ylim(len(top) - 0.5, -0.5)
    frame(ax); ax.tick_params(axis='y', length=0); refline(ax, x=0)
    ax.set_xlabel('Mean contribution to the tissue logit'); ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.75 / (0.26 * len(top) + 1.4)), ncol=2, frameon=False, fontsize=8)
    savefig(fig, os.path.join(record.plots_dir, 'attribution_top_markers'))

    # cells: score maps (the cell file's rows: h_i, or the k-hop niche)
    if not opts.no_cell_maps and os.path.exists(record.cell_embedding_file):
        Cl = reasoning.load_embeddings(record.cell_embedding_file)
        cg, pos = Cl["graphs"].astype(str), Cl["positions"]
        nh = int(Cl["niche_hops"]) if "niche_hops" in Cl else 2 # files written before niche_hops was saved: 2 hops
        what = 'Cell logit (own columns)' if nh == 0 else f'{nh}-hop niche logit'
        nl = np.log(Cl["predictions"] / (1 - Cl["predictions"]).clip(min=1e-12)).clip(-10, 10)
        chosen = gids if opts.max_graphs <= 0 else [g for lv in (1, 0) for g in [x for x, l in zip(gids, lab) if l == lv][:max(1, opts.max_graphs // 2)]]
        inside = np.abs(nl) < 10 - 1e-6
        vmax = float(np.percentile(np.abs(nl[inside] if inside.any() else nl), 95)) or 1.0 # symmetric, below the +-10 clip
        outl = outlines_for(opts.reasoning_dir, opts)
        for g in chosen:
            m = cg == g
            polys = outl.get(g, Cl["vertices"][m])
            w_, h_ = display_extent(pos[m], polys)
            r = float(np.clip(w_ / h_, 0.2, 8)) # map width / height as drawn (CODEX: cores tiled)
            mw = float(np.clip(4.2 * np.sqrt(r), 3.0, 11)); mh = float(np.clip(mw / r, 1.2, 6)) # map size (in)
            fig, ax = plt.subplots(figsize=(mw + 1.3, mh + 0.8))
            sc = tissue_map(ax, nl[m], LABEL_CMAP, -vmax, vmax, xy=pos[m], polys=polys)
            ax.set_title(f'{g} ({names[int(Cl["labels"][m][0])]})', fontsize=9)
            cb = fig.colorbar(sc, ax=ax, shrink=0.8 if mh > 2.5 else 1.0, pad=0.02, fraction=0.15 if r < 2 else 0.03, aspect=15 if mh > 2.5 else 8, extend='both')
            cb.set_label(what, fontsize=8); cb.ax.tick_params(labelsize=7)
            savefig(fig, os.path.join(record.plots_dir, 'cell_scores', g))
    print(f'{len(cols)} columns ({int(gm.sum())} graph-derived), {len(gids)} graphs, {len(logit)} patches; checks: patch logits '
          f'reproduce the saved predictions to {err_p:.1e}, graph contributions sum to the readouts to {err_g:.1e}; '
          f'mean f - a {np.mean(f - a_):+.3f}; outputs in {record.statistics_dir} and {record.plots_dir}')
