from typing import List, Dict, Callable
import os, sys
import pickle
import csv
from dataclasses import dataclass

import numpy as np

from .graph_model import OmicsGraph, load_omicsgraph, dump_omicsgraph
from .subgraph_extraction import subgraph_extraction
        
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

def get_subgraphs_from_dataset(complete_graphs_dirpath: str, subgraph_extraction_fn: Callable[[OmicsGraph], List[List[int]]]) -> SubgraphMasking:
    pass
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
