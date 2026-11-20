"""Sparse CCA, step 1: the per-fold statistics of the cell-patch pairs and the cross-validated sparsity on X.

X = each cell's standardized profile, Y = the representation of a patch containing it (the patch model's head input),
over the partition draws (SORBET.reasoning.patch_cca; the module docstring has the design). The combined model and its
dataset are rebuilt as in 2_2 (from the model's saved data options). Graphs are split into K folds stratified by label;
held-out correlations are of graphs not used in the fit. --drop_x_markers_file removes markers from X (technical
channels, e.g. resources/marker_groups/imc_technical.txt); Y keeps every patch column of the model. 5_2 - 5_4 use the
X markers saved here.

Outputs (the reasoning directory):
    models/scca_stats.npz       per-fold statistics + metadata (markers: the X markers; x_index: their columns in the
                                model's input; x_dropped; ycols, graphs, folds, center, draws, y_key, seed)
    statistics/scca_cv.csv      per lambdax: mean / sd / per-fold held-out correlation (first component), nonzero
                                loadings (both sides; X alone)
    models/scca_cv.json         the chosen lambdax (rule: 1se, the sparsest within one SE of the best; or max); a
                                warning when it is at an end of the grid
    plots/scca_cv               held-out correlation and X support size against lambdax

Usage (from the repository root):
    python3 scripts/5_1_fit_sparse_cca_cv.py REASONING_DIR [--draws 5] [-K 5] [--center graph|global] [--lambdas 0 1e-4 ...]
        [--drop_x_markers_file resources/marker_groups/imc_technical.txt]
"""
import os, json, csv

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from _style import GDV, frame, refline, savefig

DEF_lambdas = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 0.1, 0.2, 0.5]

def read_marker_list(fpath: str) -> list:
    """Markers of a list file (one per line, # comments)
    """
    with open(fpath) as f: return [l.strip() for l in f if l.strip() and not l.lstrip().startswith('#')]

def x_selection(markers, drop_file: str = None):
    """Indices of the X markers kept (all without drop_file) and the dropped markers; unknown names reported
    """
    drop = read_marker_list(drop_file) if drop_file else []
    unknown = [m for m in drop if m not in markers]
    if unknown: print(f'--drop_x_markers_file: not in the panel (ignored): {", ".join(unknown)}')
    keep = np.array([j for j, m in enumerate(markers) if m not in set(drop)], dtype=int)
    assert len(keep), 'every X marker dropped'
    return keep, [m for m in markers if m in set(drop)]

def grid_warning(lx, chosen: float, requested=None):
    """A warning when the chosen lambdax is the smallest or largest valid value (or larger values were invalid)
    """
    lx = sorted(lx)
    if len(lx) > 1 and chosen == lx[-1]:
        bad = sorted(set(requested or []) - set(lx))
        print(f'WARNING: chosen lambdax {chosen:g} is the largest of the grid' + (f' (larger values invalid: {", ".join(f"{l:g}" for l in bad if l > chosen)})'
              if any(l > chosen for l in bad) else '; extend --lambdas upward'))
    elif len(lx) > 1 and chosen == lx[0]:
        print(f'WARNING: chosen lambdax {chosen:g} is the smallest of the grid' + ('' if chosen == 0 else '; extend --lambdas downward'))

def draw_cv(ax, lx, mean, sd, nnz_x, chosen: float, n_x: int = None, legend: bool = True, fontsize: float = 8):
    """On ax: mean +- sd held-out correlation (C1, black) and the mean number of nonzero X loadings (green, right axis;
    nnz_x None: left out) per lambdax; the chosen value dashed. Returns the right axis (or None)
    """
    xs = np.arange(len(lx))
    ax.errorbar(xs, mean, yerr=sd, color='k', marker='o', ms=4, capsize=3, lw=1, label='Held-out correlation (C1)')
    refline(ax, x=list(lx).index(chosen)); frame(ax)
    ax.set_xticks(xs); ax.set_xticklabels([f'{l:g}' for l in lx], rotation=45, ha='right', fontsize=fontsize - 1)
    ax.set_xlabel('Sparsity (lambda x)', fontsize=fontsize); ax.set_ylabel('Held-out correlation (C1)', fontsize=fontsize)
    ax.set_title(f'Chosen lambda x = {chosen:g}', fontsize=fontsize + 1)
    if nnz_x is None: return None
    ax2 = ax.twinx(); ax2.plot(xs, nnz_x, color=GDV["green"], marker='s', ms=4, lw=1, label='Nonzero loadings (X)')
    ax2.set_ylabel('Nonzero loadings (X' + (f', of {n_x})' if n_x else ')'), color=GDV["green"], fontsize=fontsize)
    ax2.tick_params(axis='y', colors=GDV["green"], labelsize=fontsize - 1)
    ax2.set_ylim(0, max(np.nanmax(nnz_x), 1) * 1.08)
    if legend:
        h = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
        ax.legend(h, [x.get_label() for x in h], frameon=False, fontsize=fontsize, loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2)
    return ax2

def plot_cv(lx, mean, sd, nnz_x, chosen: float, fpath: str, n_x: int = None):
    """draw_cv as its own figure (plots/scca_cv)
    """
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * len(lx) + 1.5), 3.6))
    draw_cv(ax, lx, mean, sd, nnz_x, chosen, n_x)
    savefig(fig, fpath)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--draws", type=int, default=5, help="Partition draws per graph (each cell paired with its patch in each)")
    parser.add_argument("-K", "--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--center", type=str, default="graph", choices=["graph", "global"])
    parser.add_argument("--y_key", type=str, default="standardized", choices=["standardized", "weighted"],
            help="Patch representation: rn (default) or rn * w (identical CCA up to columns with w = 0)")
    parser.add_argument("--lambdas", type=float, nargs='+', default=DEF_lambdas, help="Sparsity grid on X (Y: no sparsity); "
            "the L0 gate penalty per marker (default 0 - 0.5: at 0.03 CosMx keeps ~4 of 960 X markers, IMC ~7 of 29, CODEX ~14 of 56)")
    parser.add_argument("--drop_x_markers_file", type=str, default=None, help="Markers left out of X, one per line (# comments; "
            "e.g. resources/marker_groups/imc_technical.txt); Y unchanged")
    parser.add_argument("--rule", type=str, default="1se", choices=["1se", "max"])
    parser.add_argument("-i", "--max_iters", type=int, default=60, help="Epochs per fit (each 50 full-data steps)")
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    opts = parser.parse_args()
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, graphs, info, record = reasoning.load_combined(opts.reasoning_dir, device, dict(graphs_dirpath=opts.graphs_dirpath,
            locations=opts.locations, learning_dirpath=opts.learning_dirpath))
    model = model.to(device).eval()
    ids = sorted(graphs.graphs)
    labels = np.array([graphs.label(gf) for gf in ids])
    folds = reasoning.assign_graph_folds(ids, labels, opts.folds, opts.seed)
    ycols = reasoning.column_names(model, graphs.markers)
    all_markers = [str(m) for m in graphs.markers]
    x_index, dropped = x_selection(all_markers, opts.drop_x_markers_file)
    xm = [all_markers[j] for j in x_index]
    print(f'{info["model_type"]}: {len(ids)} graphs in {opts.folds} folds, X {len(xm)} markers' + (f' ({len(dropped)} dropped: '
          f'{", ".join(dropped)})' if dropped else '') + f', Y {len(ycols)} patch columns ({opts.y_key}), {opts.draws} draws, centering {opts.center}')

    fold_stats = reasoning.fold_statistics(model, graphs, ids, folds, opts.folds, range(opts.draws), device, opts.center, opts.y_key)
    fold_stats = [s.select_x(x_index) for s in fold_stats] # X restricted (exact: sub-blocks of the moments)
    reasoning.save_statistics(fold_stats, os.path.join(record.model_dir, 'scca_stats.npz'), markers=np.array(xm), x_index=x_index,
            x_dropped=np.array(dropped, dtype=str), ycols=np.array(ycols), graphs=np.array(ids), graph_labels=labels, folds=folds,
            center=np.array(opts.center), draws=np.array(opts.draws), y_key=np.array(opts.y_key), seed=np.array(opts.seed))
    print(f'pairs (cells) per fold: {[int(s.n) for s in fold_stats]}')

    torch.manual_seed(opts.seed) # the fits' gate noise (as 5_2)
    results = reasoning.kfold_cv_from_statistics(fold_stats, opts.lambdas, [0.0], center=opts.center, C=1, display=True,
            dev=device, max_iters=opts.max_iters)
    assert results, 'no valid sparsity parameter'
    chosen = reasoning.select_regularization(results, opts.rule)
    nnz_x = {k: float(np.mean([np.count_nonzero(np.nan_to_num(r[0])) for r in results[k]["a"]])) for k in results} # first component, per fold
    with open(os.path.join(record.statistics_dir, 'scca_cv.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["lambdax", "lambday", "mean_corr", "sd_corr", "mean_nnz", "mean_nnz_x"] + [f'corr_fold{k}' for k in range(opts.folds)])
        for k in sorted(results):
            c = results[k]["corr"][:, 0]
            w.writerow([f'{k[0]:g}', f'{k[1]:g}', f'{np.nanmean(c):.4f}', f'{np.nanstd(c, ddof=1):.4f}', f'{results[k]["nnz"].mean():.1f}', f'{nnz_x[k]:.1f}'] + [f'{v:.4f}' for v in c])
            print(f'lambdax {k[0]:<8g} held-out corr {np.nanmean(c):.3f} +- {np.nanstd(c, ddof=1):.3f}, nonzero {results[k]["nnz"].mean():.1f} (X {nnz_x[k]:.1f})')
    with open(os.path.join(record.model_dir, 'scca_cv.json'), 'w') as f:
        json.dump({"lambdax": chosen[0], "lambday": chosen[1], "rule": opts.rule, "center": opts.center, "draws": opts.draws,
                   "x_dropped": dropped}, f, indent=1)
    lx = sorted(k[0] for k in results)
    grid_warning(lx, chosen[0], opts.lambdas)
    plot_cv(lx, [np.nanmean(results[(l, 0.0)]["corr"][:, 0]) for l in lx], [np.nanstd(results[(l, 0.0)]["corr"][:, 0], ddof=1) for l in lx],
            [nnz_x[(l, 0.0)] for l in lx], chosen[0], os.path.join(record.plots_dir, 'scca_cv'), len(xm))
    print(f'chosen lambdax {chosen[0]:g} ({opts.rule}) -> {os.path.join(record.model_dir, "scca_cv.json")}')
