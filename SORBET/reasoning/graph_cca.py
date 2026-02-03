import os
import re
from typing import Optional, Dict, List, Union, Tuple
from dataclasses import dataclass

import numpy as np
from sklearn.cross_decomposition import CCA

from ..data_handling import load_omicsgraph
from .cca_model import L0SparseCCA
from .cca_model import sparse_cca_kfold_cv 

_default_lambda = 1
_default_lambdas = np.logspace(-6, -1, 6) 

@dataclass
class CCADataIndexing:
    row_indexing: np.ndarray
    graph_indexing: Dict[int, str]
    subgraph_indexing: np.ndarray 
    in_col_indexing: list

@dataclass
class CCAData:
    in_array: np.ndarray
    out_array: np.ndarray
    indexing: CCADataIndexing

def preprocess_graph_structured_data(input_data_dir: str, data_key: str, output_data: np.ndarray, output_labels: list, output_vertex_indices: list, 
        nhops: Optional[int] = 1, exact_hops: Optional[bool] = True) -> CCAData:
    """Creates a CCAData object from input data corresponding to graph-aware CCA. 
    Pairs all input data values with the appropriate graph-structured pairings.

    Args:
        input_data_dir: a data directory including OmicsGraph graphs; typically, extracted subgraphs.
        output_data: an (n x d) array of each vertex's embedding 
        output_labels: a length n list of graph labels
        output_vertex_indices: a length n list of vertex indices
        nhops: number of hops to consider. Default: 1.
        exact_hops: whether to treat hop distance (nhops) as exact or include distances less than nhops. Default: True

    Returns:
        CCAData object mapping input data array to output data array.
    """
    graph_labels = np.array([sgi.split("_sg_")[0] for sgi in output_labels])
    subgraph_indices = np.array([int(sgi.split("_sg_")[1]) for sgi in output_labels])

    in_data = list()
    out_data = list()

    graph_indexing = dict()
    subgraph_indexing, row_indexing = list(), list()
    marker_labels = None
    for idx, ifile in enumerate(os.listdir(input_data_dir)):
        graph_id = os.path.splitext(ifile)[0]
        graph_indexing[graph_id] = idx

        embedding_mask = graph_labels == graph_id
        _vertices = output_vertex_indices[embedding_mask]
        _embedding = output_data[embedding_mask]

        igraph = load_omicsgraph(os.path.join(input_data_dir, ifile))
        input_data_dict = {vi:di for vi, di in zip(igraph.vertices, igraph.get_node_data(data_key)[1])}
        
        for vi, ei, sg_idx in zip(_vertices, _embedding, subgraph_indices[embedding_mask]):
            neighborhood = set(igraph.get_khop_neighborhood(vi, nhops))
            if exact_hops and nhops > 1:
                neighborhood_k_minus_1 = igraph.get_khop_neighborhood(vi, nhops-1)
                neighborhood = neighborhood.difference(neighborhood_k_minus_1)
            neighborhood.discard(vi)
            neighborhood = list(neighborhood)

            in_data.extend(input_data_dict[vj] for vj in neighborhood)
            out_data.extend(ei for _ in range(len(neighborhood)))
            
            row_indexing.extend([vi, vj, idx, sg_idx] for vj in neighborhood) 
            subgraph_indexing.extend(sg_idx for _ in range(len(neighborhood)))
        
        marker_labels = igraph.markers
 
    indexing = CCADataIndexing(
                row_indexing = np.array(row_indexing),
                graph_indexing = graph_indexing,
                subgraph_indexing = np.array(subgraph_indexing),
                in_col_indexing = marker_labels
            )

    return CCAData(
                in_array = np.vstack(in_data),
                out_array = np.vstack(out_data),
                indexing = indexing
            )


def dump_cca_data(data: CCAData, ofile: str):
    """Save a CCAData Object. Formatted in a numpy array (.npz)

    Args:
        data: a CCAData object to save
        ofile: output filepath.
    """
    output_data = {
            "in_array": data.in_array,
            "out_array": data.out_array
            }
    output_data.update(_dump_indexing(data.indexing))
    
    np.savez(ofile, **output_data)

def load_cca_data(ifile: str) -> CCAData:
    """Returns a previously saved CCAData object

    Args:
        ifile: input filepath.

    Returns:
        Saved CCAData Objecct
    """
    data_file = np.load(ifile)
    
    indexing = _load_indexing(data_file)
    return CCADataIndexing(
                in_array = data_file['in_array'],
                out_array = data_file['out_array'],
                indexing = indexing
            )

def _dump_indexing(indexing: CCADataIndexing) -> Dict[str, np.ndarray]:
    """Helper function to save indexing data to .npz file.
    Called by dump_cca_data function above.

    Args:
        indexing: a CCADataIndexing object

    Returns:
        A dictionary serializing the CCADataIndexing object
    """
    indexing_dct = {
            "row_indexing": indexing.row_indexing,
            "in_col_indexing": np.array(indexing.in_col_indexing),
            "subgraph_indexing": indexing.subgraph_indexing
            }
    
    _k, _v = map(list, *indexing.graph_indexing) 
    indexing_dct.update({"graph_indexing_keys": _k, "graph_indexing_values": _v})

    return indexing_dct

def _load_indexing(npz_filehandle) -> CCADataIndexing:
    """Helper function to lload indexing data from .npz file

    Args:
        npz_filehandle: a loaded numpy array serialized in the format of _dump_indexing

    Returns:
        A CCADataIndexing object.
    """
    return {
            "row_indexing": npz_filehandle['row_indexing'],
            "graph_indexing": {int(ki):str(vi) for ki, vi in zip(npz_filehandle['graph_indexing_keys'], npz_filehandle['graph_indexing_values'])}, 
            "subgraph_indexing": npz_filehandle['subgraph_indexing'], 
            "in_col_indexing": npz_filehandle['in_col_indexing'].tolist()
            }
