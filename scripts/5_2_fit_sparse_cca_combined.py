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

DEF_C_components = 5

DEF_learning_rate = 1e-2
DEF_iters = 100
DEF_batch_size = 4096

DEF_corr_threshold = 0.0
DEF_tolerance = 1e-20

def fit_model(in_data: np.ndarray, out_data: np.ndarray, C: int = DEF_C_components, chosen_lambda: float = 0.0, 
        learning_rate: float = DEF_learning_rate, max_iters: int = DEF_iters, batch_size: int = DEF_batch_size, 
        correlation_threshold: float = DEF_corr_threshold, tol: float = DEF_tolerance, 
        model_fpath: str = None, model_fit_fpath: str = None):
    
    ds = [in_data.shape[1], out_data.shape[1]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = reasoning.L0SparseCCA(C = C, lambdas = [chosen_lambda, 0.0], ds=ds,
            max_iters = max_iters, batch_size = batch_size, learning_rate = learning_rate,
            dev = device, correlation_threshold = correlation_threshold, tol=tol
            )
    model.fit(in_data.astype(float), out_data.astype(float))

    if model_fpath:
        reasoning.save_cca_model(model, model_fpath)

    if model_fit_fpath:
        fig = model.plot_fit()
        fig.savefig(f'{model_fit_fpath}.svg', format='svg', bbox_inches='tight', transparent=True, dpi=720)
        fig.savefig(f'{model_fit_fpath}.png', format='png', bbox_inches='tight', transparent=True)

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
    _default_regularization = [0.1, 1.0] #[10**i for i in range(-8, 8, 2)]

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_directory", type=str)
    parser.add_argument("graphs_directory", type=str)
    parser.add_argument("data_key", type=str)
    parser.add_argument("chosen_lambda", type=float)
    
    parser.add_argument("-i", "--max_iters", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--max_cells", type=int, default=0)

    parser.add_argument("--model_fpath", type=str, default="sparse_cca_model_hop_{0}.p")
    parser.add_argument("--model_fit_fpath", type=str, default="sparse_cca_model_fit_hop_{0}")
    parser.add_argument("--marker_csvfile", type=str, default="markers.csv")
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_directory)
    
    # Reload previously calculated embeddings
    cell_embedding, cell_labels, cell_subgraph_keys, cell_indices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    cell_embedding = cell_embedding.astype(float)

    subgraph_embedding, subgraph_labels, subgraph = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)
    subgraph_embedding = subgraph_embedding.astype(float)

    _raw_data, _cell_niche_embeddings  = _load_matched_raw_data(cell_embedding, cell_subgraph_keys, cell_indices, opts.graphs_directory, opts.data_key)
    if opts.max_cells and _raw_data.shape[0] > opts.max_cells:
        rng = np.random.default_rng(0)
        selected = np.sort(rng.choice(_raw_data.shape[0], size=opts.max_cells, replace=False))
        _raw_data = _raw_data[selected]
        _cell_niche_embeddings = _cell_niche_embeddings[selected]
    
    fit_model(_raw_data, _cell_niche_embeddings,
            chosen_lambda = opts.chosen_lambda,
            learning_rate = opts.learning_rate,
            max_iters = opts.max_iters,
            batch_size = opts.batch_size,
            model_fpath = os.path.join(record.model_dir, opts.model_fpath.format("0")), 
            model_fit_fpath = os.path.join(record.model_dir, opts.model_fit_fpath.format("0"))) 

    # Iterate over all additional hops:
    for nhops in range(1,4):
        cca_data = reasoning.preprocess_graph_structured_data(opts.graphs_directory, opts.data_key,
                cell_embedding, cell_subgraph_keys, cell_indices, nhops=nhops)
        if opts.max_cells and cca_data.in_array.shape[0] > opts.max_cells:
            rng = np.random.default_rng(nhops)
            selected = np.sort(rng.choice(cca_data.in_array.shape[0], size=opts.max_cells, replace=False))
            cca_data.in_array = cca_data.in_array[selected]
            cca_data.out_array = cca_data.out_array[selected]
            cca_data.indexing.row_indexing = cca_data.indexing.row_indexing[selected]
            cca_data.indexing.subgraph_indexing = cca_data.indexing.subgraph_indexing[selected]
        fit_model(cca_data.in_array, cca_data.out_array,  
                chosen_lambda = opts.chosen_lambda,
                learning_rate = opts.learning_rate,
                max_iters = opts.max_iters,
                batch_size = opts.batch_size,
                model_fpath = os.path.join(record.model_dir, opts.model_fpath.format(str(nhops))), 
                model_fit_fpath = os.path.join(record.model_dir, opts.model_fit_fpath.format(str(nhops)))) 
    
    marker_list = cca_data.indexing.in_col_indexing
    with open(os.path.join(record.model_dir, opts.marker_csvfile), 'w+') as ofile:
        writer = csv.writer(ofile, delimiter=',')
        writer.writerow(marker_list)
