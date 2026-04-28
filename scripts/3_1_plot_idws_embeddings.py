import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import SORBET.reasoning as reasoning

def _reformat_umap_axis(ax: plt.axis):
    """Removes top and left border + labels axis for UMAP plots.
    """
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([]) 

def plot_umap_embeddings(umap_coords: np.ndarray, idw_scores: dict, 
        output_dir: str = None, umap_parameter_sweep: str = 'idws_umap_sweep', umap_individual_plot: str = 'idws_umap_{0}'):
    """Computes UMAP embeddings, plotted according to IDW score 
    """
    n_params = len(idw_scores)
    
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('bwr_gi', ['#1A99D5','#DCDCDC', '#DCDCDC', '#EE2B5E'])
    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 5)) 
    for i, p in enumerate(sorted(idw_scores.keys())):
        scores = idw_scores[p]

        ax = axes[i]
        scatter = ax.scatter(umap_coords[:,0], umap_coords[:,1], c=scores, cmap=cmap, s=1, norm=matplotlib.colors.Normalize(vmin=-1, vmax=1))
        if i == (n_params-1):
            cbar = fig.colorbar(scatter)
        ax.set_title(f'p={p}')
        _reformat_umap_axis(ax)
   
    if output_dir is not None:
        ofile = os.path.join(output_dir, umap_parameter_sweep)
        fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile, format="png", dpi=720, bbox_inches='tight', transparent=True)
    
    for i, p in enumerate(sorted(idw_scores.keys())):
        scores = idw_scores[p]
        
        fig, ax = plt.subplots(figsize=(5,5))
        scatter = ax.scatter(umap_coords[:,0], umap_coords[:,1], c=scores, cmap=cmap, s=1, norm=matplotlib.colors.Normalize(vmin=-1, vmax=1))
        cbar = fig.colorbar(scatter)
        ax.set_title(f'p={p}')
        _reformat_umap_axis(ax)
        
        if output_dir is not None:
            ofile = os.path.join(output_dir, umap_individual_plot.format(p))
            fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
            fig.savefig(ofile, format="png", dpi=720, bbox_inches='tight', transparent=True)

if __name__=='__main__':
    _default_distance_weights = [0.5,1,2,3,4,5,10]
    _default_distance_weights = [0.5, 2]
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("umap_k", type=int)
    parser.add_argument("-p", "--distance_parameters", type=float, nargs='+', default=_default_distance_weights)
    parser.add_argument("--embedding_coordinates_filename", type=str, default="{0}_embedding_dimred_coords.npz")
    parser.add_argument("--idw_scores_filename", type=str, default="idw_scores.npz")
    parser.add_argument("--idw_chunk_size", type=int, default=None)
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_dir)
    
    cell_niche_coords_ifile = os.path.join(record.embeddings_dir, opts.embedding_coordinates_filename.format("cell_niche"))
    cell_arr = np.load(cell_niche_coords_ifile)
    cell_niche_pcs = cell_arr["PCA"]
    
    subgraph_coords_ifile = os.path.join(record.embeddings_dir, opts.embedding_coordinates_filename.format("subgraph"))
    subgraph_arr = np.load(subgraph_coords_ifile)
    subgraph_pcs = subgraph_arr["PCA"]

    N_pcs = min(subgraph_pcs.shape[1], cell_niche_pcs.shape[1])
    cell_niche_pcs = cell_niche_pcs[:,:N_pcs]
    subgraph_pcs = subgraph_pcs[:,:N_pcs]
    
    _, subgraph_labels, _ = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)

    scores = reasoning.cell_niche_significance_idw(
        cell_niche_pcs,
        subgraph_pcs,
        subgraph_labels,
        distance='euclidean',
        p=opts.distance_parameters,
        chunk_size=opts.idw_chunk_size,
    )
    output_scores = {f'p_{p}':v for p,v in scores.items()}
    idws_output_ofile = os.path.join(record.embeddings_dir, opts.idw_scores_filename)
    np.savez(idws_output_ofile, **output_scores)

    umap_coords = cell_arr[f'UMAP_{opts.umap_k}'] 
    plot_umap_embeddings(umap_coords, scores, record.plots_dir)
