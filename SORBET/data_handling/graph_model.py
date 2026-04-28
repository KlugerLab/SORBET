"""A data class encoding a spatial 'omics sample in an object with useful helper functions.
"""
from dataclasses import dataclass
from typing import Union
import pickle
import h5py

import numpy as np
import networkx as nx
import torch
from torch_geometric.data import Data

KEY_unnormalized_data = "non_normalized"
KEY_metadata = "metadata"

class OmicsGraph:
    """
    Base class encoding a spatial graph representation of a profiled sample. 
    
    Facilitates two major graph operations: get_khop_neighborhood and make_subgraph. 
        get_khop_neighborhood: a function to extract the k-hop neighborhood around a chosen node
        make_subgraph: makes a subgraph out of a specified list of nodes

    Attributes:
        graph: a networkx graph encoding the spatial relationships of cells
        node_attributes: a dictionary mapping nodes to marker values
        markers: markers profiled in the sample
        vertices: list of vertices (or nodes) in the sample.
        graph_label: integer encoding the attributed label of the graph
    """

    def __init__(self, vertex_lst: list, edge_lst: list, data: np.ndarray, markers: list, graph_label: int, meta_markers: Union[list, dict] = None):
        """Intializes the OmicsGraph object.

        Args:
            vertex_lst: list of vertices included in the sample
            edge_lst: list of vertex tuples encoding (graph) relationships between vertices 
            data: NumPy array encoding (vertex_lst) x (markers) data 
            markers: list of markers measured in the sample
            graph_label: integer encoding the relevant value associated with the
            meta_markers: list of meta-markers and dictionary of vertex association, as described in the class definition 
        """
        self.graph = nx.Graph()

        self.node_attributes = dict()
        for vi, vertex in enumerate(vertex_lst):
            self.graph.add_node(vertex) 
            self.node_attributes[KEY_unnormalized_data] = (markers, data)

        self.graph.add_edges_from(edge_lst)
        
        self.markers = markers
        self.vertices = vertex_lst
        self._vertex_indexing = {vi:idx for idx, vi in enumerate(self.vertices)}
        self.graph_label = graph_label

        if meta_markers is not None:
            assert len(meta_markers) == 2
            self.node_attributes[KEY_metadata] = meta_markers
        else:
            self.node_attributes[KEY_metadata] = None

    def get_vertices(self) -> np.ndarray:
        """Getter method to get the markers included in the graph.

        Returns:
            A NumPy array of the vertices in the graph.
        """
        return self.vertices

    def get_marker(self, marker: str, nodes: list = None, node_mask_key: str = None) -> np.ndarray:
        """Getter method to extract the marker expression for a single marker.

        Can be either across all nodes or for a specified subset of nodes.

        Args:
            marker: a chosen to extract data
            nodes: an optional list of nodes for which data is extracted
            node_mask_key: a string identifying which marker mask to use. By default, checks if marker is in either the unnormalized or metadata. 

        Returns:
            A NumPy array of the specified marker expression across either (a) all nodes
            or (b) a subset of nodes. Data are returned either in originally defined order
            (vertex_lst, (a)) or the passed orders of nodes (b). 
        """
        if node_mask_key is None:
            if marker in self.node_attributes[KEY_unnormalized_data][0]:
                _marker_list, _marker_data = self.node_attributes[KEY_unnormalized_data]
            elif self.node_attributes[KEY_metadata] is not None and marker in self.node_attributes[KEY_metadata][0]:
                _marker_list, _marker_data = self.node_attributes[KEY_metadata]
            else:
                raise ValueError("Cannot match marker to either metadata or unnormalized inputs")
        else:
            assert node_mask_key in self.node_attributes
            _marker_list, _marker_data = self.node_attributes[node_mask_key]

        if nodes is not None:
            assert all(ni in self._vertex_indexing for ni in nodes)
            nodes_mask = np.array([self._vertex_indexing[vi] for vi in nodes])
        else:
            nodes = self.vertices
            nodes_mask = np.array([self._vertex_indexing[vi] for vi in nodes])

        marker_idx = next(i for i, mi in enumerate(_marker_list) if mi == marker)
        marker_vals = _marker_data[nodes_mask][:,marker_idx]
        return nodes, marker_vals
    
    def get_khop_neighborhood(self, vertex: int, k: int) -> list:
        """Extracts a k-hop neighborhood around a chosen vertex.

        Args:
            vertex: chosen vertex around which a neighborhood is extracted
            k: chosen neighborhood size

        Returns:
            A list of neighboring vertices in the k-hop neighborhood of the defined vertex. 
        """
        neighbors = set(self.graph.neighbors(vertex))
        
        new_neighbors = set(neighbors)
        for kh in range(k - 1):
            if len(new_neighbors) == 0: break

            next_hop = set.union(*(set(self.graph.neighbors(vi)) for vi in new_neighbors))
            new_neighbors = next_hop.difference(neighbors)
            neighbors |= next_hop 

        return list(neighbors)
    
    def make_subgraph(self, vertex_lst: list) -> 'OmicsGraph':
        """Makes a subgraph from the subset of vertices included 

        Args:
            vertex_lst: a list of vertices that define the desired subgraph or a boolean mask
                (numpy array of length len(self.vertices)). Masks must have been computed on
                this same graph; do not use masks from another graph set (e.g. use masks from
                graphs_scvi when loading graphs from graphs_scvi).

        Returns:
            A new OmicsGraph object defined on the subset of passed vertices.
        """
        if isinstance(vertex_lst, np.ndarray) and vertex_lst.dtype.kind == "b":
            _mask = np.asarray(vertex_lst, dtype=bool)
            if len(_mask) != len(self.vertices):
                raise ValueError(
                    f"Mask length ({len(_mask)}) does not match graph vertex count ({len(self.vertices)}). "
                    "Masks must be computed on this same graph set (e.g. for graphs_scvi, recompute masks from graphs_scvi)."
                )
            vertex_lst = [vi for vi, bi in zip(self.vertices, _mask) if bi]

        subgraph = self.graph.subgraph(vertex_lst)
        
        V = list(subgraph.nodes())
        E = list(subgraph.edges())
        
        markers_list, X = self.node_attributes[KEY_unnormalized_data]
        node_mask = np.array([self._vertex_indexing[vi] for vi in V])

        X = X[node_mask]

        if self.node_attributes[KEY_metadata] is not None:
            meta_markers, M = self.node_attributes[KEY_metadata] 
            meta_marker_data = [meta_markers, M[node_mask]] 
        else:
            meta_marker_data = None

        omics_graph = OmicsGraph(V, E, X, markers_list, self.graph_label, meta_marker_data)
        for ki, attr in self.node_attributes.items():
            if ki in {KEY_metadata, KEY_unnormalized_data}:
                continue
            if attr is None:
                continue
            _markers, _data = attr
            
            omics_graph.set_node_data(np.copy(_data[node_mask]), ki, _markers)

        return omics_graph

    def get_node_data(self, node_data_key: str = None) -> [list, np.ndarray]:
        """Getter method to extract node data for all vertices in the sample.
        
        Args:
            node_data_key: key specifying data to return. Returns un-normalized data by default. 

        Returns:
            A list of markers indexing the columns of the NumPy array of node data 
            A NumPy array returning all of the node data associated with the graph
        """
        if node_data_key is None:
            node_data_key = KEY_unnormalized_data
        else:
            assert node_data_key in self.node_attributes
        return self.node_attributes[node_data_key]

    def set_node_data(self, node_data: np.ndarray, node_data_key: str, markers: list = None) -> None:
        """Setter method to re-set node data. Can be used to change the number of markers

        Useful for methods that, for example, change the normalization of nodes in a graph.

        Args:
            node_data: updated data of form (vertex_list) x (marker_lst | marker_update)
            node_data_key: string descriptor used to describe the data update. 
            markers: passed if the node_data includes a different set of markers than initially defined
        """
        assert len(self.vertices) == node_data.shape[0]
        if markers is None:
            markers = self.node_attributes[KEY_unnormalized_data][0]
            assert len(markers) == node_data.shape[1]
        
        self.node_attributes[node_data_key] = [markers, node_data]

    def get_node_data_types(self) -> list:
        """Getter method to extract node data types stored in this OmicsGraph instance
        
        Returns:
            A list of strings with all included data types
        """
        return list(self.node_attributes)

def load_omicsgraph(fpath: str) -> OmicsGraph:
    """Loads an OmicsGraph object saved to the specified filepath. 

    To save an OmicsGraph, see dump_omicsgraph.

    Args:
        fpath: a file path where the object is saved (as a pickle object)

    Returns:
        The OmicsGraph object saved at fpath. 
    """
    convert_to_strings = lambda a: [ai.decode('ascii') for ai in a]
    with h5py.File(fpath, 'r') as ifile:
        vertex_lst = ifile["vertices"][:] 
        edge_lst = ifile["edges"][:] 
        graph_label = ifile["graph_label"][:] 
        
        _data = ifile[f'/node_data/{KEY_unnormalized_data}/data'][:] 
        _markers = convert_to_strings(ifile[f'/node_data/{KEY_unnormalized_data}/markers'][:])
        
        if f'node_data/{KEY_metadata}' in ifile:
            _meta_data = ifile[f'/node_data/{KEY_metadata}/data'][:] 
            _meta_markers = convert_to_strings(ifile[f'/node_data/{KEY_metadata}/markers'][:])
            _metadata = [_meta_markers, _meta_data]
        else:
            _metadata = None

        omics_graph = OmicsGraph(vertex_lst, edge_lst, _data, _markers, graph_label, _metadata)
        
        for key in ifile['/node_data'].keys():
            if key in {KEY_unnormalized_data, KEY_metadata}: 
                continue
            _data = ifile[f'/node_data/{key}/data'][:] 
            _markers = convert_to_strings(ifile[f'/node_data/{key}/markers'][:])
            omics_graph.set_node_data(_data, key, _markers) 

    return omics_graph 

def dump_omicsgraph(input_graph: OmicsGraph, fpath: str) -> None:
    """Saves an OmicsGraph object to the specified filepath. 

    Objects are de-serialized into a pickle object. To reload, see load_omicsgraph.

    Args:
        input_graph: an OmicsGraph object to be saved
        fpath: a file path where the object is saved (as a pickle object)
    """
    vertex_lst = input_graph.vertices
    marker_lst = input_graph.markers
    edge_lst = list(input_graph.graph.edges())
    
    graph_label = np.array([input_graph.graph_label])
    
    with h5py.File(fpath, 'w') as ofile:
        ofile.create_dataset("vertices", data=np.array(vertex_lst))
        ofile.create_dataset("edges", data=edge_lst)
        ofile.create_dataset("graph_label", data=graph_label)
        
        node_data_group = ofile.create_group("node_data")
        for key in input_graph.get_node_data_types():
            if input_graph.get_node_data(key) is None: continue

            node_data_subgroup = node_data_group.create_group(key)
            _markers, _data = input_graph.get_node_data(key)
            node_data_subgroup.create_dataset("markers", data=list(_markers))
            node_data_subgroup.create_dataset("data", data=_data)

# TODO: Move over to learning...
def dump_torchgraph(igraph: OmicsGraph, ofpath: str) -> None:
    """Saves an OmicsGraph object to a torch Data object to the specified filepath.

    Args:
        igraph: input OmicsGraph object
        ofpath: output filepath where the resulting torch graph is saved.
    """
    node_features = np.zeros((len(igraph.vertices), len(igraph.markers)), dtype=np.float64)
    for vidx, vertex in enumerate(igraph.vertices):
        marker_data = np.array([igraph.node_attributes[vertex][mi] for mi in igraph.markers])
        node_features[vidx] = marker_data

    vertex_mapping = {vertex:vidx for vidx, vertex in enumerate(igraph.vertices)}
    
    edges = set(igraph.graph.edges())
    edge_index = np.zeros((2, len(edges) * 2), dtype=int)
    for eidx, (ei, ej) in enumerate(igraph.graph.edges()):
        ei_m, ej_m = vertex_mapping[ei], vertex_mapping[ej]
        edge_index[:, 2 * eidx] = [ei_m, ej_m]
        edge_index[:, 2 * eidx + 1] = [ej_m, ei_m]
    
    label = igraph.graph_label

    subgraph = Data(x = torch.tensor(node_features, dtype=torch.float), 
            edge_index = torch.tensor(edge_index, dtype=torch.long),
            y = torch.tensor([label], dtype=torch.long))
    torch.save(subgraph, ofpath)
