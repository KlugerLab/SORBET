from typing import List, Dict, Callable, Union
import os, sys
import pickle
import csv
from dataclasses import dataclass

import numpy as np

from .graph_model import OmicsGraph, load_omicsgraph, dump_omicsgraph
from .subgraph_extraction import subgraph_extraction


def compute_overlap_edges(subgraph_masking: "SubgraphMasking") -> Dict[str, np.ndarray]:
    """Compute overlap edges for SubgraphGNN: two subgraphs are connected if they share at least one node.

    Returns:
        overlap_edges: dict mapping graph_id -> edge_index (2, E) in local subgraph indices (0..n_subgraphs-1).
    """
    overlap_edges = {}
    for graph_id, subgraph_ids in subgraph_masking.subgraph_mapping.items():
        if not subgraph_ids:
            overlap_edges[graph_id] = np.zeros((2, 0), dtype=np.int64)
            continue
        n = len(subgraph_ids)
        masks = []
        for sid in subgraph_ids:
            m = subgraph_masking.masks.get(sid)
            if m is None:
                masks.append(np.zeros(1, dtype=bool))  # placeholder if missing
            else:
                masks.append(np.asarray(m, dtype=bool))
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if (masks[i] & masks[j]).any():
                    edges.append((i, j))
                    edges.append((j, i))
        if edges:
            overlap_edges[graph_id] = np.array(edges, dtype=np.int64).T  # (2, E)
        else:
            overlap_edges[graph_id] = np.zeros((2, 0), dtype=np.int64)
    return overlap_edges
        
class SubgraphMasking:
    """
    Subgraph masks corresponding to a specific algorithm. 
    
    Attributes:
        graphs: a list of strings identifying graphs
        subgraph_mapping: a dictionary mapping graph ids to lists of subgraphs ids
        masks: a dictionary mapping subgraph ids to boolean masks
    """

    def __init__(self, graphs: Dict[str, str], subgraph_mapping: Dict[str, List[str]], masks: Dict[str, List[str]]):
        """Initializes a SubgraphMasking object.

        Args:
            graphs:
            subgraph_mapping:
            masks: 
        """
        
        self.graphs = graphs
        self.subgraph_mapping = subgraph_mapping
        self.masks = masks

    def join(self, other: "SubgraphMasking") -> "SubgraphMasking":
        """Creates a joint SubgraphMasking object by combining with the other object.

        Args:
            other: second masking object to join with the current object

        Returns:
            A new SubgraphMasking object with joined masks.
        """
        # TODO: Assert no overlap prior to joining.

        _graphs = {**self.graphs, **other.graphs}
        _subgraph_mapping = {**self.subgraph_mapping, **other.subgraph_mapping}
        _masks = {**self.masks, **other.masks} 

        return SubgraphMasking(_graphs, _subgraph_mapping, _masks)

    def get_subgraph(self, subgraph_id: str) -> np.ndarray:
        """Returns 

        Args:
            subgraph_id: A string defining the  

        Returns:
            A boolean mask on the vertices of the given subgraph_id
        """
        return self.subgraph_mapping[subgraph_id]

def get_subgraphs_from_omics_graph(input_graph: OmicsGraph, graph_name: str, graph_fname: str, subgraph_extraction_fn: Callable[[OmicsGraph], List[List[int]]]) -> SubgraphMasking:
    """Helper function to convert extracted subgraphs to masks

    Args:
        input_graph: the OmicsGraph object to examine
        subgraph_extraction_fn: function applied to OmicsGraph object to identify subgraphs; see subgraph_extraction

    Returns:
        A SubgraphMasking object containing the appropriate masks
    """
    all_graph_vertices = input_graph.get_vertices()
    subgraph_vertices = subgraph_extraction_fn(input_graph)
    
    mask_mapping_dct = dict()
    for idx, vertex_set in enumerate(subgraph_vertices):
        mask = np.array([vi in vertex_set for vi in all_graph_vertices])
        
        subgraph_identifier = f'{graph_name}_sg_{idx}'
        mask_mapping_dct[subgraph_identifier] = mask


    return SubgraphMasking(
            graphs = {graph_name: graph_fname},
            subgraph_mapping = {graph_name: list(mask_mapping_dct)},
            masks = mask_mapping_dct
            )

def get_multiscale_subgraph_masking(
    complete_graphs_dirpath: str,
    extraction_configs: List[Dict],
) -> SubgraphMasking:
    """Produce SubgraphMasking with two (or more) scales. Subgraph IDs get _s0_, _s1_, ... in the id for scale.

    extraction_configs: list of dicts, each with "method" and extraction args (e.g. marker, k, n_subgraphs).
    """
    from .subgraph_extraction import subgraph_extraction
    merged_graphs = {}
    merged_mapping = {}
    merged_masks = {}
    for scale, cfg in enumerate(extraction_configs):
        method = cfg.get("method", "microenvironment_weighted_unrestricted")
        args = {k: v for k, v in cfg.items() if k != "method"}
        extraction_fn = lambda g, m=method, a=args: subgraph_extraction(g, m, a)
        masking = get_subgraphs_from_dataset(complete_graphs_dirpath, extraction_fn)
        merged_graphs.update(masking.graphs)
        for graph_id, subgraph_ids in masking.subgraph_mapping.items():
            new_ids = []
            for sid in subgraph_ids:
                # e.g. graph_sg_0 -> graph_sg_s0_0
                new_id = sid.replace("_sg_", "_sg_s{}_".format(scale), 1)
                new_ids.append(new_id)
                merged_masks[new_id] = masking.masks[sid]
            merged_mapping[graph_id] = merged_mapping.get(graph_id, []) + new_ids
    return SubgraphMasking(graphs=merged_graphs, subgraph_mapping=merged_mapping, masks=merged_masks)


def get_subgraphs_from_dataset(complete_graphs_dirpath: str, subgraph_extraction_fn: Callable[[OmicsGraph], List[List[int]]]) -> SubgraphMasking:
    """Converts OmicsGraph objects into subgraphs using a specified subgraph extraction algorithm.
    
    Args:
        complete_graphs_dirpath: directory containing the input OmicsGraph files 
        subgraph_extraction_fn: function applied to OmicsGraph object to identify subgraphs; see subgraph_extraction

    Returns:
        A SubgraphMasking object containing the appropriate masks
    """

    subgraph_masking = SubgraphMasking(graphs = dict(), subgraph_mapping = dict(), masks = dict())

    for ifile in os.listdir(complete_graphs_dirpath):
        graph_name, _ = os.path.splitext(ifile)
        
        fpath = os.path.join(complete_graphs_dirpath, ifile)
        igraph = load_omicsgraph(fpath)
        
        new_masks = get_subgraphs_from_omics_graph(igraph, graph_name, ifile, subgraph_extraction_fn)
        subgraph_masking = subgraph_masking.join(new_masks)
    
    return subgraph_masking

def dump_subgraph_masking_record(subgraph_masking: SubgraphMasking, ofpath: str):
    """Dump a SubgraphMasking object into a pre-specified filepath.

    Args:
        subgraph_masking: the SubgraphMasking object to save files to
        ofpath: output filepath
    """
    with open(ofpath, 'wb+') as ofile:
        output_dict = {
                "graphs": subgraph_masking.graphs,
                "subgraph_mapping": subgraph_masking.subgraph_mapping,
                "masks": subgraph_masking.masks
                }
        pickle.dump(output_dict, ofile)

def load_subgraph_masking_record(ifpath: str) -> SubgraphMasking:
    """Dump a SubgraphMasking object into a pre-specified filepath.

    Args:
        ifpath: input filepath where a SubgraphMasking object has been saved 

    Returns:
        A SubgraphMasking object saved at the input filepath. 
    """
    with open(ifpath, 'rb') as ifile:
        subgraph_masking_dct = pickle.load(ifile)
        subgraph_masking = SubgraphMasking(
                subgraph_masking_dct["graphs"], 
                subgraph_masking_dct["subgraph_mapping"], 
                subgraph_masking_dct["masks"]
                )

    return subgraph_masking
