import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import SORBET.reasoning as reasoning

_cmap_bgr = matplotlib.colors.LinearSegmentedColormap.from_list('bwr_gi', ['#1A99D5','#DCDCDC', '#DCDCDC', '#EE2B5E'])
_cmap_norm = matplotlib.colors.Normalize(vmin=-1, vmax=1)
_default_color = "#DCDCDC"
def _idw_colormapper(score, cmap = _cmap_bgr, norm = _cmap_norm, default_color=_default_color):
    if score is None:
        return default_color
    return cmap(norm(score))

def plot_scatter(coords_dict: dict, ax: plt.axis, cell_ids: list = None, labeled_cells: dict = dict(), 
        colormapper = _idw_colormapper, scatter_kwargs: dict = {'s': 10}):
    """Plots cells as points in a scatter plot (where polygon outlines are unavailable). 
    """
    _cell_list = cell_ids if cell_ids is not None else list(coords_dict.keys())
    
    xs, ys = list(), list()
    colors = list()
    for cell in _cell_list:
        if cell not in coords_dict:
            continue
        xi, yi = coords_dict[cell] 
        colors.append(colormapper(labeled_cells.get(cell, None)))
        xs.append(xi)
        ys.append(yi)

    
    ax.scatter(xs, ys, c=colors, **scatter_kwargs)

def plot_polygon(polygons_dict: dict, ax: plt.axis, cell_ids: list = None, labeled_cells: dict = dict(),  
        colormapper = _idw_colormapper, edge_args = {'edgecolor': 'k', 'linewidth': 1.5}):
    """Plots samples using polygon outlines of cells.
    """
    _cell_list = cell_ids if cell_ids is not None else list(polygons_dict.keys())
    for cell in _cell_list:
        ci = colormapper(labeled_cells.get(cell, None))
        xs, ys = zip(*polygons_dict[cell])
        ax.fill(list(xs), list(ys), ci, **edge_args)

def plot_idw_subgraphs(coords: dict, labeled_cells_per_graph: dict, graph_labels: dict, is_polygon: bool = False,
        ncols = 6, output_directory: str = None, combined_plot_fmt: str = "idw_scores_{0}_subset", graph_subdir: str = "per_graph"
        ):
    """Plots subgraphs, both independently and in combination, for all data.
    """

    positive_subset = [k for k,v in graph_labels.items() if v == 1]
    negative_subset = [k for k,v in graph_labels.items() if v == 0]
    
    print(len(positive_subset), len(negative_subset))

    for label, subset in zip(["positive", "negative"], [positive_subset, negative_subset]):
        nrows = int(np.ceil(len(subset) / ncols))
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
        for idx, gid in enumerate(subset):
            ri, ci = idx // ncols, idx % ncols
            ax = axes[ri, ci]
            if is_polygon: plot_polygon(coords[gid], ax, labeled_cells = labeled_cells_per_graph[gid])
            else: plot_scatter(coords[gid], ax, labeled_cells = labeled_cells_per_graph[gid])
            
            ax.set_title(gid)
        
        for idx in range(nrows * ncols):
            ri, ci = idx // ncols, idx % ncols
            axes[ri, ci].set_axis_off()
        
        if output_directory:
            ofile = os.path.join(output_directory, combined_plot_fmt.format(label))
            fig.savefig(ofile, format='svg', bbox_inches='tight', transparent=True)
            fig.savefig(ofile, format='png', bbox_inches='tight', transparent=True, dpi=720)
        plt.close()

    if not os.path.exists(os.path.join(output_directory, graph_subdir)):
        os.makedirs(os.path.join(output_directory, graph_subdir))

    for gid, labeled_cells in labeled_cells_per_graph.items(): 
        fig, ax = plt.subplots(figsize=(5,5))

        if is_polygon: plot_polygon(coords[gid], ax, labeled_cells = labeled_cells_per_graph[gid])
        else: plot_scatter(coords[gid], ax, labeled_cells = labeled_cells_per_graph[gid])
                
        if output_directory:
            ofile = os.path.join(output_directory, graph_subdir, gid) 
            fig.savefig(ofile, format='svg', bbox_inches='tight', transparent=True)
            fig.savefig(ofile, format='png', bbox_inches='tight', transparent=True, dpi=720)

        plt.close()

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("locations_file", type=str)
    parser.add_argument("-p", "--distance_parameter", type=str, default="2") 
    parser.add_argument("--is_polygons", action='store_true', default=False)
    parser.add_argument("--idw_scores_filename", type=str, default="idw_scores.npz")
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_dir)

    locations_dict = pickle.load(open(opts.locations_file, 'rb'))

    # Compute embedding for cell niche embeddings
    _, subgraph_labels, subgraphs, vertices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    idw_scores = np.load(os.path.join(record.embeddings_dir,opts.idw_scores_filename))[f'p_{opts.distance_parameter}']
    
    labeled_cells_per_graph = defaultdict(dict)
    graph_labels = dict()
    for idw_score, label, sg_id, vi in zip(idw_scores, subgraph_labels, subgraphs, vertices):
        graph_id = sg_id.split("_sg_")[0]
        labeled_cells_per_graph[graph_id][vi] = idw_score
        graph_labels[graph_id] = label
    
    plot_idw_subgraphs(locations_dict, labeled_cells_per_graph, graph_labels, is_polygon=opts.is_polygons, output_directory=record.plots_dir)
