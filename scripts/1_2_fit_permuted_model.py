import os
import json 
from collections import defaultdict
from tqdm import tqdm as tqdm

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import torch
from torch_geometric.data import Data, Dataset

import SORBET.data_handling as data_handling
import SORBET.learning as learning

def extract_model_hyperparam_space(parameters_file):
    """Extracts hyperparameters from specified parameters_file 
    """
    params = json.load(open(parameters_file, 'r'))

    hyperparams = {
            "epochs": params.get('epochs', np.linspace(5,100,20,dtype=int).tolist()),
            "learning_rate": params.get("learning_rate", [1e-3]), 
            "batch_size": params.get("batch_size", [64]),
            "restarts": params.get("restarts", [1]),
            "in_linear_channels": params.get("in_linear_channels", [32]),
            "conv_channels": params.get("conv_channels", [32, 32, 32]),
            "embedding_linear_channels": params.get("embedding_linear_channels", [32]),
            "out_linear_channels": params.get("out_linear_channels", [32]),
            "dropout": params.get("dropout", [0.1, 0.3, 0.5]),
            "l1_penalty": params.get("l1_penalty", [0.0]),
            "topk_pooling": params.get("topk_pooling", [0.0]),
            "pooling_fn": params.get("pooling_fn", ["global_max"]),
            }

    is_set_model = params.get('is_set_model', True)
    input_dims = params["input_dims"]
    random_seed = params.get("random_seed", 42)

    return hyperparams, is_set_model, input_dims, random_seed

def setup_permuted_subgraphs_dir(subgraph_masks_fpath: str, normalization_key: str, graphs_directory: str, permutation_type: str):
    """Output directory containing torch subgraphs
    """
    subgraph_masks = data_handling.load_subgraph_masking_record(subgraph_masks_fpath)
    
    graph_label_mapping = dict()
    for ifile in os.listdir(graphs_directory):
        gid = os.path.splitext(ifile)[0]
        graph = data_handling.load_omicsgraph(os.path.join(graphs_directory, ifile))
        graph_label_mapping[gid] = graph.graph_label

    label_remapping = dict()
    if permutation_type == "graph":
        gids = list(graph_label_mapping)
        perm = np.random.permutation(len(gids))
        
        for gi, pi in zip(gids, perm):
            subgraphs = subgraph_masks.subgraph_mapping[gi] 
            remapped_graph = gids[pi]
            for sgi in subgraphs:
                label_remapping[sgi] = graph_label_mapping[remapped_graph]

    elif permutation_type == "subgraph":
        subgraphs_list, subgraph_labels = list(), list()
        
        for g_id, sg_ids in subgraph_masks.subgraph_mapping.items():
            label = graph_label_mapping[g_id]
            subgraphs_list.extend(sg_ids)
            subgraph_labels.extend(label for _ in range(len(sg_ids)))

        perm = np.random.permutation(len(subgraph_labels))
        for sgi, pi in zip(subgraphs_list, perm):
            label_remapping[sgi] = subgraph_labels[pi]

    output_dir = _preprocess_subgraphs_for_torch_with_perm(graphs_directory, subgraph_masks_fpath, label_remapping, normalization_key=normalization_key, progressbar=True)
    return output_dir

def _preprocess_subgraphs_for_torch_with_perm(graphs_fpath: str, subgraph_masks_fpath: str, label_remapping: dict,
        normalization_key: str = "non_normalized", subgraphs_dirpath: str = None, progressbar: bool = False):
    """Converts OmicsGraph objects into torch files. 
    """
    if subgraphs_dirpath is None:
        import time
        unique = str(time.time()).replace(".", "_")
        subgraphs_dirpath = f'/tmp/{unique}'
        os.makedirs(subgraphs_dirpath)

    subgraph_masks = data_handling.load_subgraph_masking_record(subgraph_masks_fpath)
    
    for graph_id, subgraph_ids in tqdm(subgraph_masks.subgraph_mapping.items(), disable = not progressbar):
        graph_fname = subgraph_masks.graphs[graph_id]
        graph_fpath = os.path.join(graphs_fpath, graph_fname)
        
        igraph = data_handling.load_omicsgraph(graph_fpath)

        for subgraph_id in subgraph_ids:
            mask = subgraph_masks.masks[subgraph_id]
            subgraph = igraph.make_subgraph(mask)
            
            permuted_label = label_remapping[subgraph_id]
            torch_subgraph = _convert_to_torchgraph(subgraph, normalization_key, permuted_label) 
            
            _ofpath = os.path.join(subgraphs_dirpath, f'{subgraph_id}.pt')
            torch.save(torch_subgraph, _ofpath)
    
    return subgraphs_dirpath

def _convert_to_torchgraph(igraph: data_handling.OmicsGraph, normalization_key: str, label: int) -> None:
    """Saves an OmicsGraph object to a torch Data object to the specified filepath.

    Args:
        igraph: input OmicsGraph object
    """
    """
    node_features = np.zeros((len(igraph.vertices), len(igraph.markers)), dtype=np.float64)
    for vidx, vertex in enumerate(igraph.vertices):
        marker_data = np.array([igraph.node_attributes[vertex][mi] for mi in igraph.markers])
        node_features[vidx] = marker_data
    """

    _, node_features = igraph.get_node_data(normalization_key)
    vertex_mapping = {vertex:vidx for vidx, vertex in enumerate(igraph.vertices)}
    
    edges = set(igraph.graph.edges())
    edge_index = np.zeros((2, len(edges) * 2), dtype=int)
    for eidx, (ei, ej) in enumerate(igraph.graph.edges()):
        ei_m, ej_m = vertex_mapping[ei], vertex_mapping[ej]
        edge_index[:, 2 * eidx] = [ei_m, ej_m]
        edge_index[:, 2 * eidx + 1] = [ej_m, ei_m]

    subgraph = Data(x = torch.tensor(node_features.astype(np.float64), dtype=torch.float), 
            edge_index = torch.tensor(edge_index, dtype=torch.long),
            y = torch.tensor(label, dtype=torch.long))
    
    return subgraph

def get_graph_predictions(preds, labs, subgraph_ids):
    """Extracts graph predictions and labels from data
    """
    _preds_dct, _labs_dct = defaultdict(list), dict()
    for sgi, pi, li in zip(subgraph_ids, preds, labs):
        gi = sgi.split("_sg_")[0]
        _preds_dct[gi].append(pi)
        _labs_dct[gi] = li
    
    graph_ids = sorted(_preds_dct.keys())
    preds = [np.mean(_preds_dct[gi]) for gi in graph_ids]
    labs = [_labs_dct[gi] for gi in graph_ids]

    return preds, labs, graph_ids

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("split_record", type=str) 
    parser.add_argument("parameters_file", type=str) 
    parser.add_argument("graphs_dirpath", type=str) 
    parser.add_argument("subgraphs_masks_fpath", type=str) 
    parser.add_argument("normalization_key", type=str) 
    parser.add_argument("output_dirname", type=str) 
    parser.add_argument("-i", "--split_idx", type=int, default=0) 
    parser.add_argument("-n", "--num_evals", type=int, default=25) 
    parser.add_argument("-p", "--num_permutations", type=int, default=10)
    parser.add_argument("-t", "--type_permutation", type=str, default="graph", choices=["graph", "subgraph"])
    opts = parser.parse_args()
    
    split, split_record = learning.load_data_split_record(opts.split_record)

    model_type = learning.GCNSorbetBase

    hyperparam_search_space, is_set_model, input_dims, random_seed = extract_model_hyperparam_space(opts.parameters_file)

    root_fpath = os.path.abspath("./")
    subgraphs_masks_fpath = os.path.abspath(opts.subgraphs_masks_fpath)
    
    _num_gpus = torch.cuda.device_count()
    if _num_gpus == 0: 
        _num_cpus = 8 
        print("WARN: Running without GPUs. Count zero, per torch.cuda.device_count")
    else:
        _num_cpus = _num_gpus * 2
    
    output_plots_dir = os.path.join(split_record.plots_dir, opts.output_dirname)
    ray_results_dir = os.path.join(split_record.ray_dir, opts.output_dirname)
    output_model_dir = os.path.join(split_record.models_dir, opts.output_dirname)
    output_perf_dir = os.path.join(split_record.perf_dir, opts.output_dirname)
    for odir in [output_plots_dir, ray_results_dir, output_model_dir, output_perf_dir]:
        if not os.path.exists(odir): os.makedirs(odir)


    for idx in range(opts.num_permutations):
        subgraphs_dirpath = setup_permuted_subgraphs_dir(opts.subgraphs_masks_fpath, opts.normalization_key, opts.graphs_dirpath, opts.type_permutation)
        subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)

        results = learning.hyperparameter_optimization(
            [split[opts.split_idx]], root_fpath, subgraphs_dirpath, subgraphs_masks_fpath, input_dims,
            model_type, hyperparam_search_space, set_model = is_set_model, num_model_evals=opts.num_evals,
            n_cpus = _num_cpus, n_gpus = _num_gpus, allow_fractional = 1.0, random_seed = random_seed
        )
        results.get_dataframe().to_csv(os.path.join(ray_results_dir, f'perm_{idx}.csv'))
        
        if not is_set_model:
            fig1 = learning.plot_serializable_model_performance(results, 
                    ["in_linear_channels", "conv_channels", "embedding_linear_channels", "out_linear_channels"], 
                    model_type, auroc_cutoff=0.7)
            fig1.savefig(os.path.join(output_plots_dir, f'perm_{idx}_model_structure.png'), dpi=720, bbox_inches='tight', transparent=True)
        
        fig2 = learning.plot_hyperparameter_performance(results, ["learning_rate", "epochs", "dropout", "batch_size"])
        fig2.savefig(os.path.join(output_plots_dir, f'perm_{idx}_hyperparams.png'), dpi=720, bbox_inches='tight', transparent=True)

        train, val, test = split[idx]
        dataset = [
                learning.TorchOmicsDataset(root_fpath, subgraphs_dirpath, subgraphs_masks_fpath, split=train),
                learning.TorchOmicsDataset(root_fpath, subgraphs_dirpath, subgraphs_masks_fpath, split=val),
                learning.TorchOmicsDataset(root_fpath, subgraphs_dirpath, subgraphs_masks_fpath, split=test)
                ]
        
        best_config = results.get_best_result(metric='auroc', mode='max').config
        train_params, model_structure = learning.get_model_and_training_specifications(best_config, model_type, input_dims, random_seed)
        train_params['validate_step'] = train_params['epochs'] - 2 # Set validation to be equivalent with hyperparam_optimization.py
        model, (preds, labels), scores, train_loss, val_loss = learning.train_model(model_type, model_structure, 
                dataset, **train_params, print_lvl=0, random_seed=random_seed, progressbar=True)
        
        subgraph_ids = [sg_fname.split("sg")[0] for sg_fname in dataset[-1].processed_file_names]
        graph_preds, graph_labels, graph_ids = get_graph_predictions(preds, labels, subgraph_ids)
        
        learning.save_model(model, model_structure, os.path.join(output_model_dir, f'perm_{idx}'))
        
        subgraph_ids = [os.path.splitext(sg_fname)[0] for sg_fname in dataset[-1].processed_file_names]
        with open(os.path.join(output_perf_dir, f'perm_{idx}.json'), "w+") as ofile:
            json.dump([
                [list(map(str, graph_ids)), list(map(int, graph_labels)), list(map(float, graph_preds)), roc_auc_score(graph_labels, graph_preds)], 
                [list(map(str, subgraph_ids)), list(map(int, labels)), list(map(float, preds)), roc_auc_score(labels, preds)]], 
                ofile)

