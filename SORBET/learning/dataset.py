"""OmicsGraph -> torch_geometric conversion: a graph's cells as node features (one node data key), its edges in both
directions and its label.

omicsgraph_to_torch converts one graph in memory; preprocess_subgraphs_for_torch converts a directory of OmicsGraph files
to .pt files (kept for scripts that read torch graphs from disk). Node order = OmicsGraph.vertices; edge order = the
networkx edge order, each edge as (i, j) then (j, i) (the partition-bank fingerprints hash the edges in this order).
The paper's subgraph dataset (TorchOmicsDataset) is in archive/sorbet_legacy/.
"""
import os
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from ..data_handling import OmicsGraph, load_omicsgraph

def omicsgraph_to_torch(igraph: OmicsGraph, normalization_key: Optional[str] = "non_normalized") -> Data:
    """A torch_geometric Data of one OmicsGraph: x (cells x markers, float32) from the node data key, edge_index (2 x 2E,
    both directions) and y (the graph label, as stored)

    Args:
        igraph: the input OmicsGraph
        normalization_key: the node data key of the features (None: the raw data)
    """
    _, node_features = igraph.get_node_data(normalization_key)
    vertex_mapping = {vertex: vidx for vidx, vertex in enumerate(igraph.vertices)}
    pairs = np.array([[vertex_mapping[ei], vertex_mapping[ej]] for ei, ej in igraph.graph.edges()], dtype=int).reshape(-1, 2)
    edge_index = np.zeros((2, 2 * len(pairs)), dtype=int)
    edge_index[:, 0::2] = pairs.T # (i, j) then (j, i) per edge
    edge_index[:, 1::2] = pairs[:, ::-1].T
    return Data(x=torch.tensor(np.asarray(node_features).astype(np.float64), dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                y=torch.tensor(igraph.graph_label, dtype=torch.long))

def preprocess_subgraphs_for_torch(graphs_fpath: str, normalization_key: str = "non_normalized", graphs_dirpath: Optional[str] = None,
        progressbar: bool = False) -> str:
    """Converts every OmicsGraph file of a directory to a torch graph file (omicsgraph_to_torch), <graph id>.pt

    Args:
        graphs_fpath: the directory of OmicsGraph files
        normalization_key: node data key of the features
        graphs_dirpath: output directory (None: a new temporary directory, created atomically, so parallel jobs never
            share one; the caller removes it)
        progressbar: show progress

    Returns:
        The output directory
    """
    if graphs_dirpath is None:
        import time, tempfile
        graphs_dirpath = tempfile.mkdtemp(prefix=str(time.time()).replace(".", "_") + '_', dir='/tmp')
    os.makedirs(graphs_dirpath, exist_ok=True)
    fnames = sorted(os.listdir(graphs_fpath))
    if progressbar:
        from tqdm import tqdm
        fnames = tqdm(fnames)
    for graph_fname in fnames:
        igraph = load_omicsgraph(os.path.join(graphs_fpath, graph_fname))
        torch.save(omicsgraph_to_torch(igraph, normalization_key), os.path.join(graphs_dirpath, f'{os.path.splitext(graph_fname)[0]}.pt'))
    return graphs_dirpath
