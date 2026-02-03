import os
import re

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import SORBET.reasoning as reasoning

def plot_principal_components(embedding: np.ndarray, embedding_id: str, n_pcs_min: int = 10, explained_variance_min: float = 0.99, num_plotted_components: int = 50, 
        output_dir: str = None,
        explained_variance_fmt: str = '{0}_pca_explained_variance_ratio',
        plot_top_k: int = 5, top_k_fmt: str = '{0}_pca_top_k_components'):
    """Computes the principle components of the input embedding.  
    """
    pca = PCA()
    embedding_pcs = pca.fit_transform(embedding)
    
    fig, axes = plt.subplots(1,2,figsize=(10,5))
    
    _num_plotted_components = min(num_plotted_components, embedding_pcs.shape[1])

    # Plot Explained Variance Ratio
    ax = axes[0]
    ax.plot(pca.explained_variance_ratio_[:_num_plotted_components], c='k')
    ax.set(xlabel="PC", ylabel="log(Explained Variance Ratio)", title="PC Explained Variance Ratio", 
           xticks = list(range(0,_num_plotted_components,5)),yscale='log')
    ax.set_yscale("log")
    ax.grid(True)
    
    # Plot Cumulative Explained Variance
    ax = axes[1]
    ax.plot(np.cumsum(pca.explained_variance_ratio_[:_num_plotted_components]), c='k')
    ax.set(xlabel="PC", ylabel="cum(Explained Variance Ratio)", title="PC Explained Variance Ratio", 
           xticks = list(range(0,_num_plotted_components,5)))
    ax.set_yticks(np.linspace(0.8, 1.0, 21))
    ax.set_ylim(0.8, 1.0)
    ax.grid(True) 

    if output_dir is not None:
        ofile = os.path.join(output_dir, explained_variance_fmt.format(embedding_id))
        fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile, format="png", dpi=720, bbox_inches='tight', transparent=True)
    
    # Plot i vs j components for `plot_top_k` components
    K = plot_top_k
    fig, axes = plt.subplots(K,K,figsize=(5 * K, 5 * K))
    for i in range(K):
        axes[i,i].hist(embedding_pcs[:,i], color='k')
        axes[i,i].set_title(f'PC {i+1}')

    for i in range(K):
        for j in range(i+1, K):
            axes[i,j].set_axis_off()
            axes[j,i].scatter(embedding_pcs[:,i], embedding_pcs[:,j], c='k', s=3)
    
    if output_dir is not None:
        ofile = os.path.join(output_dir, top_k_fmt.format(embedding_id))
        fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile, format="png", dpi=720, bbox_inches='tight', transparent=True)
    
    N_pcs = max(n_pcs_min, next((i for i, evr in enumerate(np.cumsum(pca.explained_variance_ratio_)) if evr >= explained_variance_min), embedding_pcs.shape[1]))
    return embedding_pcs[:,:N_pcs]

def plot_umap_embeddings(embedding_pcs: np.ndarray, embedding_id: str, subgraph_labels: np.ndarray, subgraph_ids: np.ndarray, ks: list = [5, 10, 15, 25, 50],
        format_graph_id = lambda x: x, output_dir: str = None, umap_parameter_sweep: str = '{0}_umap_parameter_sweep', umap_biplot: str = '{0}_umap_k_{1}'):
    """Plots UMAP embeddings across multiple potential neighborhood parameters `k`
    """
    ks = [5,10]
    N_ks = len(ks)
    
    embedding_per_k = dict()

    fig, axes = plt.subplots(1,N_ks,figsize=(N_ks * 5, 5))

    for i, k in enumerate(ks):
        um = umap.UMAP(n_neighbors=k)
        coords = um.fit_transform(embedding_pcs)
        embedding_per_k[k] = coords

        ax = axes[i]
        ax.scatter(coords[:,0], coords[:,1], c='k', s=3)
        ax.set_title(f'k = {k}')

    if output_dir is not None:
        ofile = os.path.join(output_dir, umap_parameter_sweep.format(embedding_id)) 
        fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile, format="png", dpi=360, bbox_inches='tight', transparent=True)

    cmap_labels = matplotlib.colors.LinearSegmentedColormap.from_list('bwr_gi', ['#1A99D5','#DCDCDC','#EE2B5E'])
    
    subgraph_graph_remapped = [re.sub(r'\_sg_\d+$', '', s) for s in subgraph_ids]
    reidxed = {gi:idx for idx, gi in enumerate(set(subgraph_graph_remapped))}
    reidxed_inv = {idx:gi for gi, idx in reidxed.items()}
    subgraph_graph_remapped_idxes = np.array([reidxed[gi] for gi in subgraph_graph_remapped])

    cNorm  = matplotlib.colors.Normalize(vmin=0, vmax=len(reidxed))
    scalarMap = matplotlib.cm.ScalarMappable(norm=cNorm, cmap=plt.get_cmap('viridis'))

    for k, coords in embedding_per_k.items():
        fig, axes = plt.subplots(1,2,figsize=(10,5))

        ax = axes[0]
        scatter = ax.scatter(coords[:,0], coords[:,1], c=subgraph_labels, cmap=cmap_labels, s=1) 
        handles, labels = scatter.legend_elements()
        ax.legend(handles, ["Negative", "Positive"], loc="upper left", title="Labels")
        ax.set_title("Label")
        
        ax = axes[1]
        for idx in set(subgraph_graph_remapped_idxes):
            ni = format_graph_id(reidxed_inv[idx])
            ma = subgraph_graph_remapped_idxes == idx
            ax.scatter(coords[ma][:,0], coords[ma][:,1], color=scalarMap.to_rgba(idx), label=ni, s=1)
        ax.legend(bbox_to_anchor=(2.05, 0.5), loc="center right", title='Sample ID', ncol=3)
        ax.set_title("Sample Index")

        for ax in axes:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(bottom=False, left=False, labelleft=False, labelbottom=False)
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")

        if output_dir is not None:
            ofile = os.path.join(output_dir, umap_biplot.format(embedding_id, k))
            fig.savefig(ofile, format="svg", bbox_inches='tight', transparent=True)
            fig.savefig(ofile, format="png", dpi=360, bbox_inches='tight', transparent=True)
    
    return embedding_per_k

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--embedding_coordinates_filename", type=str, default="{0}_embedding_dimred_coords.npz")
    opts = parser.parse_args()
    
    record = reasoning.create_data_split_record(opts.reasoning_dir)
    plots_dir = os.path.join(opts.reasoning_dir, record.plots_dir)
        
    # Compute embedding for cell niche embeddings
    embedding, subgraph_labels, subgraph_ids, vertices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    embedding = embedding.astype(float)

    embedding_id = "cell_niche"
    embedding_pcs = plot_principal_components(embedding, embedding_id, output_dir = record.plots_dir)
    embedding_umap_dict = plot_umap_embeddings(embedding_pcs, embedding_id, subgraph_labels, subgraph_ids, output_dir = record.plots_dir) 
    
    embedding_coords = {"PCA": embedding_pcs, **{f'UMAP_{k}':v for k,v in embedding_umap_dict.items()}}
    ofile = os.path.join(opts.reasoning_dir, record.embeddings_dir, opts.embedding_coordinates_filename.format(embedding_id)) 
    np.savez(ofile, **embedding_coords)
    
    # Need at least equivalent number of PCs in subgraph embedding space.
    min_subgraph_pcs = embedding_pcs.shape[1] 

    # Repeat for subgraphs
    embedding, subgraph_labels, subgraph_ids = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)
    embedding = embedding.astype(float)

    embedding_id = "subgraph"
    embedding_pcs = plot_principal_components(embedding, embedding_id, n_pcs_min = min_subgraph_pcs, output_dir = record.plots_dir)
    embedding_umap_dict = plot_umap_embeddings(embedding_pcs, embedding_id, subgraph_labels, subgraph_ids, output_dir = record.plots_dir) 
    
    embedding_coords = {"PCA": embedding_pcs, **{f'UMAP_{k}':v for k,v in embedding_umap_dict.items()}}
    ofile = os.path.join(opts.reasoning_dir, record.embeddings_dir, opts.embedding_coordinates_filename.format(embedding_id)) 
    np.savez(ofile, **embedding_coords)
