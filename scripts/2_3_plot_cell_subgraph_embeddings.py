"""Dimension reduction of the 2_2 cell and patch files: PCA and UMAPs over n_neighbors 5, 10, 15, 25, 50, colored by
label and by sample.

The PCs kept (--n_pcs): by default Horn's parallel analysis, the leading components whose eigenvalue exceeds the 95th
percentile of the same PCA on data with each column permuted independently (--n_null permutations, default 100;
the columns' variances kept, their correlations removed): the components with structure beyond each
column's own noise. The reported maps (100 permutations, draw-0 patches): IMC 4 PCs, CosMx 60 (about half its variance:
its sparse counts leave about half the variance as gene-specific noise, which no component compresses), CODEX 7.
"variance": the fewest reaching 95%. --pa_check: only the counts with 5 and with --n_null permutations on the map's
patches, against the saved map (nothing written).

The map is the patches' (default): the PCA and the UMAPs are fitted on the patches of one partition draw (--map_draw,
default 0: they do not overlap), and the other draws' patches and the cell rows (by default each cell's 2-hop niche
pooled as a patch, in the patch distribution) are placed onto them with the same PCA and the UMAPs' transform, each
next to the patches it resembles. Overlapping rows cluster by sample: the 5 draws cut the same tissue 5 ways, so a
patch's nearest patches are its own region in the other draws (CosMx: 92% of a patch's 10 nearest patches on an
all-draw map from its own FOV, 51% on a one-draw map; the cells placed 57% / 35%; chance 3%). What remains is the
difference between samples (CosMx: a FOV is a patient). A UMAP fitted on the cell rows themselves splits into one island per
sample by construction: neighbouring cells share most of their niche, so a row's nearest rows are its spatial
neighbours (CosMx: 99% of the 10 nearest rows within 30 um of the cell), and the UMAP's neighbour graph stays within
each sample. --own_cell_umap: that UMAP instead (the cells' own PCA and UMAP fits).

Outputs (the reasoning directory): embeddings/cell_niche_embedding_dimred_coords.npz and
subgraph_embedding_dimred_coords.npz (PCA, UMAP_<k>; 3_1 plots the IDWS on the cells' UMAP_<k>), and the PCA / UMAP
plots (cell_niche_*: the cells on the patch map, unless --own_cell_umap): *_pca_explained_variance_ratio (the data's
eigenvalues black, the permutation null black dashed, the cut-off dark grey dotted; its values in
statistics/<id>_pca_explained_variance.csv), *_pca_top_k_components (PC pairs
as density), *_umap_parameter_sweep (the map per n_neighbors), *_umap_k_<k> (label 1 red, label 0 blue, named by
--label_names (default from the dataset in the path); samples in qualitative colours, no per-sample legend).

Usage (from the repository root): python3 scripts/2_3_plot_cell_subgraph_embeddings.py REASONING_DIR [--n_pcs parallel] [--n_null 100] [--own_cell_umap]
    python3 scripts/2_3_plot_cell_subgraph_embeddings.py REASONING_DIR --pa_check     # the counts with 5 and 100 permutations only
    python3 scripts/2_3_plot_cell_subgraph_embeddings.py REASONING_DIR --variance_only  # the explained-variance panel and CSV only
    [--label_names NDB DCB]
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import SORBET.reasoning as reasoning
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import COLOR, DARK_GREY, frame, natural_key, refline, qualitative, add_label_args, label_names as dataset_label_names

N_NULL = 100 # permutations of the parallel analysis (--pa_check compares the first 5 with all)

def parallel_null(embedding: np.ndarray, k: int, n_null: int = N_NULL, seed: int = 0) -> np.ndarray:
    """The eigenvalues (n_null x k) of the PCA after each column is permuted independently (the columns' variances
    kept, their correlations removed). One generator for all permutations, so the first n of a longer run are the
    permutations of a run with n_null = n
    """
    rng = np.random.default_rng(seed)
    solver = 'randomized' if k < min(embedding.shape) else 'full'
    return np.array([PCA(n_components=k, svd_solver=solver, random_state=seed).fit(
            np.column_stack([rng.permutation(embedding[:, j]) for j in range(embedding.shape[1])])).explained_variance_ for _ in range(n_null)])

def parallel_analysis(embedding: np.ndarray, k: int, n_null: int = N_NULL, quantile: float = 95, seed: int = 0) -> np.ndarray:
    """Horn's parallel analysis (permutation form; Horn 1965, Buja & Eyuboglu 1992): per component the quantile of the
    eigenvalues over n_null column permutations (parallel_null); components above it carry structure beyond each
    column's own noise
    """
    return np.percentile(parallel_null(embedding, k, n_null, seed), quantile, axis=0)

def n_above(ev: np.ndarray, null: np.ndarray, n_pcs_min: int = 2) -> int:
    """The leading run of components whose eigenvalue exceeds the null's, at least n_pcs_min (and at most all)"""
    above = ev > null
    n_sel = int(np.argmin(above)) if not above.all() else len(ev)
    return min(len(ev), max(n_pcs_min, n_sel))

def pa_check(embedding: np.ndarray, embedding_id: str, n_null: int, max_components: int = 300, n_pcs_min: int = 2,
             quantile: float = 95, stored: int = None) -> dict:
    """--pa_check: the PCs kept by the parallel analysis with the first 5 permutations
    and with all n_null, on the same PCA (nothing written). stored: the PCs of the saved map, for comparison
    """
    k = min(max_components, *embedding.shape)
    ev = PCA(n_components=k, svd_solver='randomized' if k < min(embedding.shape) else 'full', random_state=0).fit(embedding).explained_variance_
    null = parallel_null(embedding, k, n_null)
    out = {n: n_above(ev, np.percentile(null[:n], quantile, axis=0), n_pcs_min) for n in sorted({min(5, n_null), n_null})}
    margin = {n: float(ev[out[n]] / np.percentile(null[:n], quantile, axis=0)[out[n]]) if out[n] < k else np.nan for n in out}
    print(f'{embedding_id}: {embedding.shape[0]} rows x {embedding.shape[1]} columns; PCs kept by parallel analysis: '
          + ', '.join(f'{n} permutations {c} (first PC dropped at {margin[n]:.3f} x its null)' for n, c in out.items())
          + (f'; the saved map has {stored}' if stored is not None else ''))
    if stored is not None and stored not in out.values():
        print(f'  NOTE: the saved map ({stored} PCs) matches neither count: it was fitted on other embeddings or with another --n_null')
    elif stored is not None and stored != out[n_null]:
        print(f'  NOTE: the saved map ({stored} PCs) is the {min(5, n_null)}-permutation count; refit it for {out[n_null]} PCs ({n_null} permutations)')
    if len(set(out.values())) > 1: print(f'  CHANGED: {out[min(5, n_null)]} -> {out[n_null]} PCs; the maps and every CPS result read them (3_1 onward)')
    return out

def plot_principal_components(embedding: np.ndarray, embedding_id: str, n_pcs: str = "parallel", n_pcs_min: int = 2,
        explained_variance_min: float = 0.95, max_components: int = 300, n_null: int = N_NULL, output_dir: str = None,
        explained_variance_fmt: str = '{0}_pca_explained_variance_ratio',
        plot_top_k: int = 5, top_k_fmt: str = '{0}_pca_top_k_components', statistics_dir: str = None):
    """The principal components of the input embedding (at most max_components computed) and the number kept:
    n_pcs "parallel" (default): the leading components whose eigenvalue exceeds the 95th percentile of n_null
    permutation nulls (parallel_analysis); "variance": the fewest reaching explained_variance_min (all computed ones if
    not reached); an integer: that many. At least n_pcs_min. Returns (the kept components, the PCA, their number).
    With statistics_dir: the plotted values as <statistics_dir>/<embedding_id>_pca_explained_variance.csv (per component:
    eigenvalue, explained variance ratio, cumulative, the null's 95th percentile as eigenvalue and as ratio, kept)
    """
    print(f'Starting PCA computation for {embedding_id}')
    k = min(max_components, *embedding.shape) # the leading components only (randomized; the full SVD is costly at scale)
    pca = PCA(n_components=k, svd_solver='randomized' if k < min(embedding.shape) else 'full', random_state=0)
    embedding_pcs = pca.fit_transform(embedding)
    ev, evr = pca.explained_variance_, pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    null = None
    if str(n_pcs) == "parallel":
        null = parallel_analysis(embedding, k, n_null)
        n_sel = n_above(ev, null, 1) # the leading run above the null (n_pcs_min below)
        rule = f'parallel analysis ({n_null} column permutations, 95th percentile)'
    elif str(n_pcs) == "variance":
        n_sel = next((i + 1 for i, c in enumerate(cum) if c >= explained_variance_min), k)
        rule = f'{explained_variance_min:.0%} of the variance' + ('' if cum[-1] >= explained_variance_min else f' (not reached in {k} PCs: all)')
    else:
        n_sel, rule = min(int(n_pcs), k), 'fixed'
    n_sel = min(k, max(n_pcs_min, n_sel))

    fig, axes = plt.subplots(1,2,figsize=(10,4.2))
    pcs_x = np.arange(1, k + 1) # PCs numbered from 1
    ax = axes[0]
    ax.plot(pcs_x, ev / ev.sum() * cum[-1], c='k', lw=1, label='Data')
    if null is not None: ax.plot(pcs_x, null / ev.sum() * cum[-1], c='k', lw=0.8, ls='--', label='Permuted columns (95th percentile)')
    ax.axvline(n_sel, color=DARK_GREY, lw=0.9, ls=':', label=f'{n_sel} PCs kept')
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio (log)", yscale='log')
    ax.set_title("Explained variance ratio per component", fontsize=10)
    frame(ax); ax.legend(fontsize=7, frameon=False, loc='upper right')

    # cumulative explained variance (of the total; with few computed components it may stay below 1)
    ax = axes[1]
    ax.plot(pcs_x, cum, c='k', lw=1)
    refline(ax, y=explained_variance_min)
    ax.text(k, explained_variance_min - 0.01, f'{explained_variance_min:.0%}', ha='right', va='top', fontsize=7)
    ax.axvline(n_sel, color=DARK_GREY, lw=0.9, ls=':')
    ax.set(xlabel="Principal component", ylabel="Cumulative explained variance ratio", ylim=(0, 1.0))
    ax.set_title(f"{n_sel} PCs kept ({rule.split(' (')[0]}): {cum[n_sel - 1]:.2f} of the variance", fontsize=10)
    frame(ax)
    print(f'{embedding_id}: {embedding.shape[1]} columns; {k} PCs computed ({cum[-1]:.3f} of the variance); {n_sel} kept by {rule} ({cum[n_sel - 1]:.3f})')

    if statistics_dir is not None: # the values of the explained-variance panel (Source Data)
        tv = ev[0] / evr[0] # total variance of the embedding
        pd.DataFrame({"component": pcs_x, "eigenvalue": ev, "explained_variance_ratio": evr, "cumulative": cum,
                      "null_q95_eigenvalue": null if null is not None else np.nan, "null_q95_ratio": null / tv if null is not None else np.nan,
                      "kept": (pcs_x <= n_sel).astype(int)}).assign(rule=rule).to_csv(
            os.path.join(statistics_dir, f'{embedding_id}_pca_explained_variance.csv'), index=False, float_format='%.6g')
    if output_dir is not None:
        ofile = os.path.join(output_dir, explained_variance_fmt.format(embedding_id))
        fig.savefig(f'{ofile}.svg', format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(f'{ofile}.png', format="png", dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    # Plot i vs j components for `plot_top_k` components
    K = min(plot_top_k, embedding_pcs.shape[1])
    fig, axes = plt.subplots(K,K,figsize=(2.6 * K, 2.6 * K), squeeze=False)
    for i in range(K):
        axes[i,i].hist(embedding_pcs[:,i], bins=60, color=DARK_GREY)
        axes[i,i].set_yticks([])

    for i in range(K):
        for j in range(i+1, K):
            axes[i,j].set_axis_off()
            axes[j,i].hexbin(embedding_pcs[:,i], embedding_pcs[:,j], gridsize=80, bins='log', cmap='Greys', mincnt=1, rasterized=True) # density, not overplotted points
    for i in range(K): # PC i on the outer edges: columns at the bottom, rows on the left
        for j in range(i + 1):
            ax = axes[i, j]; frame(ax); ax.tick_params(labelsize=6)
            if i == K - 1: ax.set_xlabel(f'PC {j+1}')
            else: ax.tick_params(labelbottom=False)
            if j == 0 and i > 0: ax.set_ylabel(f'PC {i+1}')
            elif j > 0: ax.tick_params(labelleft=False)
    fig.tight_layout()

    if output_dir is not None:
        ofile = os.path.join(output_dir, top_k_fmt.format(embedding_id))
        fig.savefig(f'{ofile}.svg', format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(f'{ofile}.png', format="png", dpi=300, bbox_inches='tight', transparent=True)
    plt.close()
    return embedding_pcs[:,:n_sel], pca, n_sel

def plot_umap_embeddings(embedding_pcs: np.ndarray, embedding_id: str, subgraph_labels: np.ndarray, subgraph_ids: np.ndarray, ks: list = [5, 10, 15, 25, 50],
        format_graph_id = lambda x: x.split("vertex")[0], output_dir: str = None, umap_parameter_sweep: str = '{0}_umap_parameter_sweep', umap_biplot: str = '{0}_umap_k_{1}',
        project: list = None, plot_fit: bool = True, label_names: dict = None):
    """Plots UMAP embeddings across multiple potential neighborhood parameters `k`; project: a list of (pcs, id, labels,
    ids), rows in the same PC space placed onto each fitted UMAP (umap's transform) and plotted as id; returns {k: coords}
    (and the list of {k: projected coords} with project). plot_fit False: no biplots of the fitted rows themselves;
    label_names: {0: name, 1: name} for the label legend
    """
    label_names = label_names or {0: 'label 0', 1: 'label 1'}
    print(f'Starting UMAP computation for {embedding_id}') 
    N_ks = len(ks)
    
    embedding_per_k, projected = dict(), [dict() for _ in (project or [])]

    fig, axes = plt.subplots(1,N_ks,figsize=(N_ks * 3.2, 3.4), squeeze=False)
    axes = axes[0]

    for i, k in enumerate(ks):
        um = umap.UMAP(n_neighbors=k, random_state=0)
        coords = um.fit_transform(embedding_pcs)
        embedding_per_k[k] = coords
        for (pcs, pid, _, _), out in zip(project or [], projected):
            print(f'Placing {len(pcs)} {pid} rows onto the {embedding_id} UMAP (k = {k})')
            out[k] = um.transform(pcs)

        ax = axes[i]
        ax.scatter(coords[:,0], coords[:,1], c=DARK_GREY, s=1, linewidths=0, rasterized=True)
        ax.set_title(f'n_neighbors = {k}', fontsize=10); frame(ax)
        ax.tick_params(labelleft=False, labelbottom=False, length=0)
        ax.set_xlabel("UMAP 1")
        if i == 0: ax.set_ylabel("UMAP 2")
    fig.tight_layout()

    if output_dir is not None:
        ofile = os.path.join(output_dir, umap_parameter_sweep.format(embedding_id)) 
        fig.savefig(f'{ofile}.svg', format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(f'{ofile}.png', format="png", dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    def biplots(per_k, subgraph_labels, subgraph_ids, embedding_id): # per k: the points colored by label and by sample
        from matplotlib.lines import Line2D
        graphs = np.array([reasoning.graph_of(s) for s in subgraph_ids])
        samples = {g: i for i, g in enumerate(sorted(set(graphs), key=natural_key))}
        sample_idx = np.array([samples[g] for g in graphs])
        sample_cols = np.array(qualitative(len(samples)))
        labs = np.asarray(subgraph_labels).astype(int)
        s = float(np.clip(3000 / max(len(labs), 1), 0.2, 4))

        for k, coords in per_k.items():
            fig, axes = plt.subplots(1,2,figsize=(8,4.4))
            draw = np.random.default_rng(0).permutation(len(coords)) # random drawing order: neither label / sample hides the other

            ax = axes[0]
            ax.scatter(coords[draw,0], coords[draw,1], c=[COLOR[int(l)] for l in labs[draw]], s=s, linewidths=0, rasterized=True)
            handles = [Line2D([], [], ls='', marker='o', ms=5, color=COLOR[lv], label=label_names[lv]) for lv in (1, 0) if (labs == lv).any()]
            ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=8)
            ax.set_title("Label", fontsize=10)

            ax = axes[1]
            ax.scatter(coords[draw,0], coords[draw,1], c=sample_cols[sample_idx[draw]], s=s, linewidths=0, rasterized=True)
            ax.set_title(f"Sample ({len(samples)})", fontsize=10)

            for ax in axes:
                frame(ax)
                ax.tick_params(length=0, labelleft=False, labelbottom=False)
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
            fig.tight_layout()

            if output_dir is not None:
                ofile = os.path.join(output_dir, umap_biplot.format(embedding_id, k))
                fig.savefig(f'{ofile}.svg', format="svg", bbox_inches='tight', transparent=True)
                fig.savefig(f'{ofile}.png', format="png", dpi=300, bbox_inches='tight', transparent=True)
            plt.close(fig) # each k's figure


    if plot_fit: biplots(embedding_per_k, subgraph_labels, subgraph_ids, embedding_id)
    for (_, pid, plabels, pids), out in zip(project or [], projected): biplots(out, plabels, pids, pid)

    print(f'Completed UMAP computation for {embedding_id}') 
    return (embedding_per_k, projected) if project is not None else embedding_per_k

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--embedding_coordinates_filename", type=str, default="{0}_embedding_dimred_coords.npz")
    parser.add_argument("--own_cell_umap", action="store_true", help="Fit the cells' own PCA and UMAPs instead of placing them on the patches'")
    parser.add_argument("--n_pcs", type=str, default="parallel", help="PCs kept for the maps: parallel (default; Horn's parallel analysis "
                        "against column-permuted data), variance (the fewest reaching 95%%), or a number")
    add_label_args(parser)
    parser.add_argument("--map_draw", type=int, default=0, help="The partition draw whose patches the map is fitted on (default 0: "
                        "non-overlapping patches; -1: every draw, whose overlapping patches cluster by sample)")
    parser.add_argument("--n_null", type=int, default=N_NULL, help="Column permutations of the parallel analysis (default %(default)s)")
    parser.add_argument("--pa_check", action="store_true", help="Only print the PCs kept by the parallel analysis with 5 and with --n_null "
                        "permutations on the map's patches, against the saved map (nothing written; no UMAP)")
    parser.add_argument("--variance_only", action="store_true", help="Only the explained-variance panel and its CSV "
                        "(statistics/subgraph_pca_explained_variance.csv) on the map's patches, checked against the saved map's PCs "
                        "(the map and the UMAPs are not refitted)")
    opts = parser.parse_args()
    names = dataset_label_names(opts.label_names, opts.reasoning_dir)
    
    record = reasoning.create_data_split_record(opts.reasoning_dir)
    save = lambda eid, coords: np.savez(os.path.join(opts.reasoning_dir, record.embeddings_dir, opts.embedding_coordinates_filename.format(eid)), **coords)
    cells, cell_labels, cell_ids, _, _ = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    patches, patch_labels, patch_ids, _ = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)
    cells, patches = cells.astype(float), patches.astype(float)

    if opts.variance_only: # the explained-variance panel and its CSV, on the map's patches; the saved map is not touched
        assert not opts.own_cell_umap, '--variance_only: the patch map only'
        draws = np.load(record.subgraph_embedding_file)["draws"]
        fit = draws == (opts.map_draw if opts.map_draw >= 0 else draws)
        fp = os.path.join(opts.reasoning_dir, record.embeddings_dir, opts.embedding_coordinates_filename.format("subgraph"))
        stored = int(np.load(fp)["PCA"].shape[1]) if os.path.isfile(fp) else None
        _, _, n = plot_principal_components(patches[fit], "subgraph", n_pcs=opts.n_pcs, n_null=opts.n_null, output_dir=record.plots_dir,
                                            statistics_dir=record.statistics_dir)
        print(f'-> {record.statistics_dir}/subgraph_pca_explained_variance.csv; {n} PCs kept'
              + ('' if stored is None else f' (the saved map: {stored}' + (')' if stored == n else '; DIFFERENT: the map was fitted on other embeddings or settings)')))
        raise SystemExit(0 if stored in (None, n) else 1)

    if opts.pa_check:
        assert not opts.own_cell_umap, '--pa_check: the patch map only'
        draws = np.load(record.subgraph_embedding_file)["draws"]
        fit = draws == (opts.map_draw if opts.map_draw >= 0 else draws)
        fp = os.path.join(opts.reasoning_dir, record.embeddings_dir, opts.embedding_coordinates_filename.format("subgraph"))
        stored = int(np.load(fp)["PCA"].shape[1]) if os.path.isfile(fp) else None
        pa_check(patches[fit], "subgraph", opts.n_null, stored=stored)
        raise SystemExit(0)

    if opts.own_cell_umap: # each its own PCA and UMAPs (the cells: one island per sample, see the module docstring)
        cell_pcs, _, n_cells = plot_principal_components(cells, "cell_niche", n_pcs=opts.n_pcs, n_null=opts.n_null, output_dir=record.plots_dir,
                                                         statistics_dir=record.statistics_dir)
        save("cell_niche", {"PCA": cell_pcs, **{f'UMAP_{k}': v for k, v in plot_umap_embeddings(cell_pcs, "cell_niche", cell_labels, cell_ids, output_dir=record.plots_dir, label_names=names).items()}})
        patch_pcs, _, _ = plot_principal_components(patches, "subgraph", n_pcs=opts.n_pcs, n_null=opts.n_null, output_dir=record.plots_dir,
                                                    statistics_dir=record.statistics_dir)
        save("subgraph", {"PCA": patch_pcs, **{f'UMAP_{k}': v for k, v in plot_umap_embeddings(patch_pcs, "subgraph", patch_labels, patch_ids, output_dir=record.plots_dir, label_names=names).items()}})
    else: # the map of one draw's patches; the other draws' patches and the cells placed onto it
        draws = np.load(record.subgraph_embedding_file)["draws"]
        fit = draws == (opts.map_draw if opts.map_draw >= 0 else draws) # --map_draw -1: every draw
        print(f'the map: the {int(fit.sum())} patches of ' + (f'draw {opts.map_draw}' if opts.map_draw >= 0 else 'every draw') + f' (of {len(patches)})')
        _, pca, n = plot_principal_components(patches[fit], "subgraph", n_pcs=opts.n_pcs, n_null=opts.n_null, output_dir=record.plots_dir,
                                              statistics_dir=record.statistics_dir)
        patch_pcs, cell_pcs = pca.transform(patches)[:, :n], pca.transform(cells)[:, :n]
        sub = np.random.default_rng(0).choice(len(cells), min(len(cells), 20000), replace=False) # (memory: CosMx has 2,880 columns)
        share = 1 - ((cells[sub] - pca.mean_) - cell_pcs[sub] @ pca.components_[:n]).var(0).sum() / cells[sub].var(0).sum()
        print(f'cell rows on the patch PCs: {n} PCs hold {share:.3f} of the cells\' variance')
        fitted, (patch_umap, cell_umap) = plot_umap_embeddings(patch_pcs[fit], "subgraph_map", patch_labels[fit], patch_ids[fit], output_dir=record.plots_dir,
                plot_fit=False, label_names=names, project=[(patch_pcs, "subgraph", patch_labels, patch_ids), (cell_pcs, "cell_niche", cell_labels, cell_ids)])
        for k in patch_umap: patch_umap[k][fit] = fitted[k] # the map's own patches at their fitted positions
        save("subgraph", {"PCA": patch_pcs, **{f'UMAP_{k}': v for k, v in patch_umap.items()}})
        save("cell_niche", {"PCA": cell_pcs, **{f'UMAP_{k}': v for k, v in cell_umap.items()}})
