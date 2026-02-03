import os
import json 
from collections import defaultdict

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling
import SORBET.learning as learning


def extract_model_hyperparam_space(parameters_file):
    """Extracts hyperparameters from specified parameters_file 
    """
    params = json.load(open(parameters_file, 'r'))

    hyperparams = {
            "epochs": params.get('epochs', np.linspace(5,100,20,dtype=int).tolist())
            "learning_rate": params.get("learning_rate", [1e-3]), 
            "batch_size": params.get("batch_size", [64]),
            "restarts": params.get("restarts", [1]),
            "in_linear_channels": params.get("restarts", [32]),
            "conv_channels": params.get("restarts", [32, 32, 32]),
            "embedding_linear_channels": params.get("restarts", [32]),
            "out_linear_channels": params.get("restarts", [32]),
            "dropout": params.get("restarts", [0.1, 0.3, 0.5]),
            "l1_penalty": params.get("restarts", [0.0]),
            "topk_pooling": params.get("restarts", [0.0]),
            "pooling_fn": params.get("restarts", ["global_max"]),
            }

    is_set_model = params['is_set_model']
    input_dims = params["input_dims"]
    random_seed = params["random_seed"]

    return hyperparams, is_set_model, input_dims, random_seed

def setup_subgraphs_dir(subgraph_masks_fpath: str, normalization_key: str, graphs_directory: str):
    """Output directory containing torch subgraphs
    """
    output_dir = learning.preprocess_subgraphs_for_torch(graphs_directory, subgraph_masks_fpath, normalization_key=normalization_key, progressbar=True)
    return output_dir

def get_graph_predictions(preds, labs, subgraph_ids):
    """Extracts graph predictions and labels from data
    """
    _preds_dct, _labs_dct = defaultdict(list), dict()
    for sgi, pi, li in zip(subgraph_ids, preds, labs):
        gi = sgi.split("sg")[0]
        _preds_dct[gi].append(pi)
        _labs_dct[gi] = li
    
    graph_ids = sorted(_preds_dct.keys())
    preds = [_preds_dct[gi] for gi in graph_ids]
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
    parser.add_argument("output_dirpath", type=str) 
    parser.add_argument("-i", "--split_idx", type=int, default=None) 
    parser.add_argument("-n", "--num_evals", type=int, default=25) 
    opts = parser.parse_args()
    
    split, split_record = learning.load_data_split_record(opts.split_record)

    model_type = learning.GCNSorbetBase

    hyperparam_search_space, is_set_model, input_dims, random_seed = extract_model_hyperparam_space(opts.parameters_file)

    root_fpath = os.path.abspath("./")
    subgraphs_dirpath = setup_subgraphs_dir(opts.subgraphs_masks_fpath, opts.normalization_key, opts.graphs_dirpath)

    if split_idx is not None:
        split_indices = [opts.split_idx]
    else:
        split_indices = list(range(len(split)))
    
    for idx in split_indices:
        results = learning.hyperparameter_optimization(
            [split[idx]], root_fpath, subgraph_dirpath, opts.subgraph_masks_fpath,  input_dims,
            model_type, hyperparam_search_space, set_model = is_set_model, num_model_evals=opts.num_evals,
            n_cpus = _num_cpus, n_gpus = _num_gpus, allow_fractional = 1.0, random_seed = random_seed
        )
        
        if not is_set_model:
            fig1 = learning.plot_serializable_model_performance(ri, 
                    ["in_linear_channels", "conv_channels", "embedding_linear_channels", "out_linear_channels"], 
                    model_type, auroc_cutoff=0.7)
            fig1.savefig(os.path.join(split_record.plots_dir, f'split_{idx}_model_structure'), format="png", dpi=720, bbox_inches='tight', transparent=True)
        
        fig2 = learning.plot_hyperparameter_performance(ri, ["learning_rate", "epochs", "dropout", "batch_size"])
        fig2.savefig(os.path.join(split_record.plots_dir, f'split_{idx}_hyperparams'), format="png", dpi=720, bbox_inches='tight', transparent=True)
        
        train, val, test = split[idx]
        dataset = [
                learning.TorchOmicsDataset(root_fpath, odir, subgraph_masks_fpath, split=train),
                learning.TorchOmicsDataset(root_fpath, odir, subgraph_masks_fpath, split=val),
                learning.TorchOmicsDataset(root_fpath, odir, subgraph_masks_fpath, split=test)
                ]
        
        train_params, model_structure = learning.get_model_and_training_specifications(best_config, model_type, input_dims, random_seed)
        model, (preds, labels), scores, train_loss, val_loss = learning.train_model(model_type, model_structure, 
                dataset, **train_params, print_lvl=0, random_seed=random_seed, progressbar=True)
        
        subgraph_ids = [sg_fname.split("sg")[0] for sg_fname in dataset[-1].processed_file_names]
        graph_preds, graph_labels, graph_ids = get_graph_predictions(preds, labels, subgraph_ids)
        
