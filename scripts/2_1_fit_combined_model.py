import os
import json 

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling
import SORBET.learning as learning
import SORBET.reasoning as reasoning


def extract_model_hyperparam_space(parameters_file):
    """Extracts hyperparameters from specified parameters_file 
    """
    model_structure, params = json.load(open(parameters_file, 'r'))
    return model_structure, params

def setup_subgraphs_dir(subgraph_masks_fpath: str, normalization_key: str, graphs_directory: str):
    """Output directory containing torch subgraphs
    """
    output_dir = learning.preprocess_subgraphs_for_torch(graphs_directory, subgraph_masks_fpath, normalization_key=normalization_key, progressbar=True)
    return output_dir

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("parameters_file", type=str) 
    parser.add_argument("graphs_dirpath", type=str) 
    parser.add_argument("subgraphs_masks_fpath", type=str) 
    parser.add_argument("normalization_key", type=str) 
    parser.add_argument("output_dirpath", type=str) 
    parser.add_argument("-r", "--random_seed", type=int, default=42) 
    opts = parser.parse_args()
    
    model_type = learning.GCNSorbetBase
    model_structure, params = extract_model_hyperparam_space(opts.parameters_file)
    
    graph_ids = [os.path.splitext(fname)[0] for fname in os.listdir(opts.graphs_dirpath)]
   
    root_fpath = os.path.abspath("./")
    subgraphs_dirpath = setup_subgraphs_dir(opts.subgraphs_masks_fpath, opts.normalization_key, opts.graphs_dirpath)
    train_ds = learning.TorchOmicsDataset(root_fpath, subgraphs_dirpath, opts.subgraphs_masks_fpath, graph_ids)
    test_ds = learning.TorchOmicsDataset(root_fpath, subgraphs_dirpath, opts.subgraphs_masks_fpath, graph_ids)

    model, (preds, labels), scores, train_loss, val_loss = learning.train_model(model_type, model_structure, 
            [train_ds, test_ds], **params, print_lvl=0, random_seed=opts.random_seed, progressbar=True)

    record = reasoning.create_data_split_record(opts.output_dirpath)
    
    model_fpath_rt = os.path.join(record.model_dir, f'combined')
    learning.save_model(model, model_structure, model_fpath_rt)
    
    reasoning.load_model_subgraph_embeddings(model, train_ds, ofpath = record.subgraph_embedding_file, batch_size=params["batch_size"])
    reasoning.load_model_cell_embeddings(model, train_ds, opts.graphs_dirpath, opts.subgraphs_masks_fpath, ofpath = record.cell_embedding_file, batch_size=params["batch_size"])
