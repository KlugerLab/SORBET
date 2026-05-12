import os
import csv

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import torch

import SORBET.data_handling as data_handling
import SORBET.reasoning as reasoning

def _load_matched_raw_data(cell_embedding: np.ndarray, cell_subgraph_keys: np.ndarray, cell_indices: np.ndarray, 
        graph_data_dirpath: str, processing_key: str):

    cell_graph_keys = np.array([sgi.split("_sg_")[0] for sgi in cell_subgraph_keys])
    cell_subgraph_idx = np.array([int(sgi.split("_sg_")[1]) for sgi in cell_subgraph_keys])

    graph_fnames = os.listdir(graph_data_dirpath)
    nmarkers = len(data_handling.load_omicsgraph(os.path.join(graph_data_dirpath, graph_fnames[0])).markers)

    _raw_data = np.zeros((len(cell_graph_keys), nmarkers), dtype=float)

    graph_fnames_dict = {os.path.splitext(gfname)[0]:gfname for gfname in graph_fnames}
    for gid in set(cell_graph_keys):
        graph = data_handling.load_omicsgraph(os.path.join(graph_data_dirpath, graph_fnames_dict[gid]))
        node_data = graph.get_node_data(processing_key)[1]

        graph_vertices = graph.vertices 

        graph_mask = cell_graph_keys == gid
        for sgi in set(cell_subgraph_idx[graph_mask]):
            combined_mask = np.logical_and(graph_mask, cell_subgraph_idx == sgi)
            
            _cell_indices_subset = cell_indices[combined_mask]
            node_data_reidxed = np.array([np.argwhere(ci == graph_vertices).flatten()[0] for ci in _cell_indices_subset])
    
            _raw_data[combined_mask] = node_data[node_data_reidxed]

    return _raw_data, cell_embedding

if __name__=='__main__':
    _default_regularization = [10**i for i in range(-8, 8, 2)]
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_directory", type=str)
    parser.add_argument("graphs_directory", type=str)
    parser.add_argument("data_key", type=str)
    parser.add_argument("-r", "--regularization_strengths", type=float, nargs='+', default=_default_regularization)
    parser.add_argument("--cv-folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-cells", type=int, default=0)
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_directory)
    
    # Reload previously calculated embeddings 
    cell_embedding, cell_labels, cell_subgraph_keys, cell_indices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    cell_embedding = cell_embedding.astype(float)

    subgraph_embedding, subgraph_labels, subgraph = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)
    subgraph_embedding = subgraph_embedding.astype(float)

    _raw_data, _cell_niche_embeddings  = _load_matched_raw_data(cell_embedding, cell_subgraph_keys, cell_indices, opts.graphs_directory, opts.data_key)
    if opts.max_cells and _raw_data.shape[0] > opts.max_cells:
        rng = np.random.default_rng(opts.seed)
        selected = np.sort(rng.choice(_raw_data.shape[0], size=opts.max_cells, replace=False))
        _raw_data = _raw_data[selected]
        _cell_niche_embeddings = _cell_niche_embeddings[selected]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_regularizer, correlations, norms = reasoning.sparse_cca_kfold_cv(
            _raw_data,
            _cell_niche_embeddings,
            lambdaxs=opts.regularization_strengths,
            lambdays=[0.0],
            K=opts.cv_folds,
            max_iters=opts.max_iters,
            batch_size=opts.batch_size,
            learning_rate=opts.learning_rate,
            seed=opts.seed,
            dev=device,
    )

    output_cv_filepath = os.path.join(record.plots_dir, "kfold_cv.csv")
    with open(output_cv_filepath, 'w+') as ofile:
        writer = csv.writer(ofile, delimiter=',')
        writer.writerow(["LambdaX", "LambdaY", "Correlation", "NNZ"])
        
        dat = list()
        for lambdas in sorted(correlations.keys()):
            dat.append((*lambdas, correlations[lambdas], norms[lambdas])) 
        writer.writerows(dat)

    output_fig_filepath = os.path.join(record.plots_dir, "kfold_cv_plot")
    fig = reasoning.plot_kfold_regularization(correlations, norms, fpath=output_fig_filepath)
