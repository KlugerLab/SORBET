"""Convert OmicsGraph objects to torch_geometric graphs.

omicsgraph_to_torch converts one graph in memory. The cells become the rows
of x (one node data key), the edges are stored in both directions, and the
graph label becomes y.

Cell order is that of OmicsGraph.vertices. Edge order is the networkx edge
order, with each edge stored as (i, j) then (j, i). The partition bank
fingerprints (HierarchicalGraphs.fingerprint) hash the edges in this order.
"""
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from ..data_handling import OmicsGraph

def omicsgraph_to_torch(igraph: OmicsGraph, normalization_key: Optional[str] = "non_normalized") -> Data:
    """Return a torch_geometric Data object for one OmicsGraph.

    Args:
        igraph: Input OmicsGraph.
        normalization_key: Node data key of the features. None uses the
            raw data.

    Returns:
        Data with x (float32, shape (n_cells, n_markers)) from the node data
        key, edge_index (int64, shape (2, 2 * n_edges), each edge as (i, j)
        then (j, i)) and y (int64, the graph label as stored).

    Raises:
        AssertionError: If the graph has no node data under
            normalization_key.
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
