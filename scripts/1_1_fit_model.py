import os
import json 
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import torch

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
    parser.add_argument("-i", "--split_idx", type=int, default=None) 
    parser.add_argument("-n", "--num_evals", type=int, default=25) 
    opts = parser.parse_args()
    
    split, split_record = learning.load_data_split_record(opts.split_record)

    model_type = learning.GCNSorbetBase

    hyperparam_search_space, is_set_model, input_dims, random_seed = extract_model_hyperparam_space(opts.parameters_file)

    root_fpath = os.path.abspath("./")
    subgraphs_dirpath = setup_subgraphs_dir(opts.subgraphs_masks_fpath, opts.normalization_key, opts.graphs_dirpath)
    
    subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)
    subgraphs_masks_fpath = os.path.abspath(opts.subgraphs_masks_fpath)

    if opts.split_idx is not None:
        split_indices = [opts.split_idx]
    else:
        split_indices = list(range(len(split)))
    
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


    for idx in split_indices:
        train, val, test = split[idx]
        results = learning.hyperparameter_optimization(
            [[train, val, test]], root_fpath, subgraphs_dirpath, subgraphs_masks_fpath, input_dims,
            model_type, hyperparam_search_space, set_model = is_set_model, num_model_evals=opts.num_evals,
            n_cpus = _num_cpus, n_gpus = _num_gpus, allow_fractional = 1.0, random_seed = random_seed
        )
        results.get_dataframe().to_csv(os.path.join(ray_results_dir, f'split_{idx}.csv'))
        
        if not is_set_model:
            fig1 = learning.plot_serializable_model_performance(results, 
                    ["in_linear_channels", "conv_channels", "embedding_linear_channels", "out_linear_channels"], 
                    model_type, auroc_cutoff=0.7)
            fig1.savefig(os.path.join(output_plots_dir, f'split_{idx}_model_structure.png'), dpi=720, bbox_inches='tight', transparent=True)
        
        fig2 = learning.plot_hyperparameter_performance(results, ["learning_rate", "epochs", "dropout", "batch_size"])
        fig2.savefig(os.path.join(output_plots_dir, f'split_{idx}_hyperparams.png'), dpi=720, bbox_inches='tight', transparent=True)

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
        
        learning.save_model(model, model_structure, os.path.join(output_model_dir, f'split_{idx}'))
        
        subgraph_ids = [os.path.splitext(sg_fname)[0] for sg_fname in dataset[-1].processed_file_names]
        with open(os.path.join(output_perf_dir, f'split_{idx}.json'), "w+") as ofile:
            json.dump([
                [list(map(str, graph_ids)), list(map(int, graph_labels)), list(map(float, graph_preds)), roc_auc_score(graph_labels, graph_preds)], 
                [list(map(str, subgraph_ids)), list(map(int, labels)), list(map(float, preds)), roc_auc_score(labels, preds)]], 
                ofile)
        print(roc_auc_score(labels, preds))
        print(roc_auc_score(graph_labels, graph_preds))

