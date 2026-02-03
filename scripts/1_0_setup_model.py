import os
import csv

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling
import SORBET.learning as learning

def setup_folds(graphs_dirpath: str, output_dirpath: str, n_folds: int = 5, n_repeats: int = 10):
    
    graph_label_map = dict()
    for ifile in os.listdir(graphs_dirpath):
        graph_id = os.path.splitext(ifile)[0]
        
        igraph = data_handling.load_omicsgraph(os.path.join(graphs_dirpath, ifile))
        graph_label_map[graph_id] = igraph.graph_label

    for repeat in range(n_repeats):
        split = list()
        for train, val, test in learning.stratified_kfold_split(graph_label_map, n_folds, include_validation=True):
            split.append([train, val, test])

        output_repeat_dirpath = os.path.join(output_dirpath, f'repeat_{repeat}')
        if not os.path.exists(output_repeat_dirpath):
            os.makedirs(output_repeat_dirpath)
        learning.create_data_split_record(split, output_repeat_dirpath)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("graphs_dirpath", type=str) 
    parser.add_argument("output_dirpath", type=str) 
    parser.add_argument("--n_folds", type=int, default=5) 
    parser.add_argument("--n_repeats", type=int, default=10) 
    opts = parser.parse_args()

    setup_folds(opts.graphs_dirpath, opts.output_dirpath, opts.n_folds, opts.n_repeats)
