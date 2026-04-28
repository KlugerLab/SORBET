import os
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--skip_imc", action='store_true', default=False)
parser.add_argument("--skip_codex", action='store_true', default=False)
parser.add_argument("--skip_cosmx", action='store_true', default=False)
parser.add_argument("--imc_graphs_dir", default="data/IMC/graphs/")
parser.add_argument("--imc_masks_dir", default="data/IMC/subgraph_masks")
parser.add_argument("--codex_graphs_dir", default="data/CODEX/graphs/")
parser.add_argument("--codex_masks_dir", default="data/CODEX/subgraph_masks")
parser.add_argument("--cosmx_graphs_dir", default="data/CosMx/graphs/")
parser.add_argument("--cosmx_masks_dir", default="data/CosMx/subgraph_masks")
opts = parser.parse_args()

K = 10
MS = 50 
O = 0

## IMC Subgraphs
if not opts.skip_imc:
    output_directory = opts.imc_masks_dir
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    
    marker = "Cell_148Nd_PANCK"
    extraction_args = {
                "marker": marker,
                "k": K, 
                "minimum_size": MS, 
                "overlap": O 
            }
    f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment", extraction_args=extraction_args)
    smap = data_handling.get_subgraphs_from_dataset(opts.imc_graphs_dir, f)
    
    ofile = os.path.join(output_directory, f'microenvironment_{marker}_{K}_{MS}_{O}.p')
    data_handling.dump_subgraph_masking_record(smap, ofile)
    
    print("Calculated subgraphs for IMC data")

## CODEX Subgraphs
if not opts.skip_codex:
    output_directory = opts.codex_masks_dir
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    
    marker = "Cytokeratin"
    extraction_args = {
                "marker": marker,
                "k": K, 
                "minimum_size": MS, 
                "overlap": O 
            }
    f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment", extraction_args=extraction_args)
    smap = data_handling.get_subgraphs_from_dataset(opts.codex_graphs_dir, f)
    
    ofile = os.path.join(output_directory, f'microenvironment_{marker}_{K}_{MS}_{O}.p')
    data_handling.dump_subgraph_masking_record(smap, ofile)
    
    print("Calculated subgraphs for CODEX data")

## CosMx 
if not opts.skip_cosmx:
    output_directory = opts.cosmx_masks_dir
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    

    for marker in {"PTPRC", "PDCD1", "CTNNB1", "CCND1", "Mean.S100B"}:
        extraction_args = {
                    "marker": marker, 
                    "k": K, 
                    "minimum_size": MS, 
                    "overlap": O 
                }
        f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment", extraction_args=extraction_args)
        smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
        
        ofile = os.path.join(output_directory, f'microenvironment_{marker}_{K}_{MS}_{O}.p')
        data_handling.dump_subgraph_masking_record(smap, ofile)

    # Weighted sampling by S100B: 20 subgraphs per tissue, P(seed) proportional to Mean.S100B
    N_SUBGRAPHS = 20
    extraction_args = {
        "marker": "Mean.S100B",
        "k": K,
        "minimum_size": MS,
        "overlap": O,
        "n_subgraphs": N_SUBGRAPHS,
    }
    f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment_weighted", extraction_args=extraction_args)
    smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
    ofile = os.path.join(output_directory, f'microenvironment_weighted_Mean.S100B_{K}_{MS}_{O}_{N_SUBGRAPHS}.p')
    data_handling.dump_subgraph_masking_record(smap, ofile)
    print("Calculated CosMx subgraphs (weighted S100B, 20 per tissue)")

    print("Calculated subgraphs for CosMx Marker data")
    
    marker = "Mean.S100B"
    for overlap in [-2, -1, 1, 2]: # 0 already handled above.
        extraction_args = {
            "marker": marker,
            "k": K,
            "minimum_size": MS,
            "overlap": overlap
        }
        f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment", extraction_args=extraction_args)
        smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
        
        ofile = os.path.join(output_directory, f'microenvironment_{marker}_{K}_{MS}_{overlap}.p')
        data_handling.dump_subgraph_masking_record(smap, ofile)

    print("Calculated subgraphs for CosMx Overlap data")
    
    marker = "Mean.S100B"
    for overlap, min_size in product([-2, -1, 0], [0, 50, 100]):  
        extraction_args = {
            "marker": marker,
            "k": K,
            "minimum_size": min_size,
            "overlap": overlap
        }
        f = partial(data_handling.subgraph_extraction, extraction_method="microenvironment", extraction_args=extraction_args)
        smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
        
        ofile = os.path.join(output_directory, f'microenvironment_{marker}_{K}_{min_size}_{overlap}.p')
        data_handling.dump_subgraph_masking_record(smap, ofile)
    
    print("Calculated subgraphs for CosMx variable density data")
    
    # Subgraphs extracted via arbitrary cells
    extraction_args = {
            "k": K, 
            "minimum_size": MS, 
            "overlap": O
            }
    
    f = partial(data_handling.subgraph_extraction, extraction_method="arbitrary", extraction_args=extraction_args)
    smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
    
    ofile = os.path.join(output_directory, f'microenvironment_random_{K}_{MS}_{O}.p')
    data_handling.dump_subgraph_masking_record(smap, ofile)
    
    # Subgraphs extracted by cell quality (read counts)
    def rank_graph_by_counts(igraph):
        _, node_data = igraph.get_node_data()
        vertices = igraph.get_vertices()

        return list(vertices[np.argsort(np.sum(node_data, axis=1))[::-1]])
    extraction_args = {
            "k": K, 
            "minimum_size": MS, 
            "overlap": O,
            "prioritize_nodes": rank_graph_by_counts
            }
    
    f = partial(data_handling.subgraph_extraction, extraction_method="arbitrary_ranking", extraction_args=extraction_args)
    smap = data_handling.get_subgraphs_from_dataset(opts.cosmx_graphs_dir, f)
    
    ofile = os.path.join(output_directory, f'microenvironment_quality_{K}_{MS}_{O}.p')
    data_handling.dump_subgraph_masking_record(smap, ofile)

    print("Calculated subgraphs for all CosMx") 
