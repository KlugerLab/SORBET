"""OmicsGraph: one spatial 'omics sample (a tissue section / ROI / FOV) as a cell graph with per-cell data, and its
HDF5 serialization (dump_omicsgraph / load_omicsgraph).

An OmicsGraph holds
    - the cell graph (networkx; vertices = cell ids, edges = spatial neighbours; see graph_construction.py),
    - node data under named keys (node_attributes: key -> (markers, cells x markers array)): the raw data under
      "non_normalized" (KEY_unnormalized_data), optional per-cell metadata under "metadata" (KEY_metadata; e.g. CosMx
      cell-level stains such as Mean.S100B), and any normalizations added by normalize.py,
    - the graph label (the sample's binary outcome).
Cells without any edge are removed at construction (_remove_singletons), so a graph's cell set is defined by its edges.

Files (.h5py / .hdf5): datasets vertices, edges (one row per undirected edge), graph_label, and a node_data group with
markers / data per key. Vertex ids must be integers (h5py stores numpy arrays; strings come back as bytes).
"""
from typing import Union
import h5py

import numpy as np
import networkx as nx

KEY_unnormalized_data = "non_normalized"
KEY_metadata = "metadata"

class OmicsGraph:
    """A spatial graph of one profiled sample (see module docstring)

    Graph operation: get_khop_neighborhood (the k-hop neighbourhood of a vertex; see its contract).

    Attributes:
        graph: the networkx cell graph (vertices: cell ids)
        node_attributes: node data key -> (markers, cells x markers array, rows in the order of vertices); the
            "metadata" key: (metadata markers, cells x metadata array) or None
        vertices: the cell ids, in node-data row order (singletons removed)
        graph_label: the sample's label as passed (the preprocessing scripts: [label]); a (1, 1) array after
            load_omicsgraph. Read it as int(np.ravel(graph_label)[0])
    """

    def __init__(self, vertex_lst: list, edge_lst: list, data: np.ndarray, markers: list, graph_label: int, meta_markers: Union[list, dict] = None):
        """Initializes the OmicsGraph object.

        Args:
            vertex_lst: list of vertices included in the sample
            edge_lst: list of vertex tuples encoding (graph) relationships between vertices 
            data: NumPy array encoding (vertex_lst) x (markers) data 
            markers: list of markers measured in the sample
            graph_label: the sample's label (the preprocessing scripts pass [label]; stored as a (1, 1) array, see
                dump_omicsgraph)
            meta_markers: list of meta-markers and dictionary of vertex association, as described in the class definition 
        """
        self.graph = nx.Graph()
        
        # Create graph. Uses networkx backend.
        for vi, vertex in enumerate(vertex_lst):
            self.graph.add_node(vertex) 

        self.vertices = vertex_lst
        self._vertex_indexing = {vi:idx for idx, vi in enumerate(self.vertices)}

        edge_lst = list(edge_lst)
        known = set(vertex_lst)
        unknown = [e for e in edge_lst if e[0] not in known or e[1] not in known]
        assert not unknown, f'{len(unknown)} edges with vertices not in vertex_lst (e.g. {unknown[:3]})'
        self.graph.add_edges_from(edge_lst)
        
        self.node_attributes = dict()
        self.node_attributes[KEY_unnormalized_data] = (markers, data)

        if meta_markers is not None:
            assert len(meta_markers) == 2
            self.node_attributes[KEY_metadata] = meta_markers
        else:
            self.node_attributes[KEY_metadata] = None
        
        self.graph_label = graph_label
        
        self._remove_singletons()

    def get_vertices(self) -> list:
        """Getter method for the vertices (cell ids) of the graph, in node-data row order.

        Returns:
            The list of vertices.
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
            The nodes (all vertices, or the passed nodes) and a NumPy array of the marker's values for them, in the
            vertex order (all nodes) or the passed order (nodes).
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

        marker_idx = next((i for i, mi in enumerate(_marker_list) if mi == marker), None)
        if marker_idx is None: raise ValueError(f'marker {marker} not in node data {node_mask_key}')
        marker_vals = _marker_data[nodes_mask][:,marker_idx]
        return nodes, marker_vals
    
    def get_khop_neighborhood(self, vertex: int, k: int) -> list:
        """Extracts a k-hop neighborhood around a chosen vertex.

        Contract (kept as is; the subgraph extraction and the archived TCN analysis relied on it): for k = 1 the
        neighbours of vertex, without vertex; for k >= 2 every vertex within k hops, which then includes vertex itself
        (it is a neighbour of its neighbours); k <= 0 behaves as k = 1. Callers that need a fixed convention add or
        discard vertex explicitly.

        Args:
            vertex: chosen vertex around which a neighborhood is extracted
            k: chosen neighborhood size (hops)

        Returns:
            A list of the vertices in the k-hop neighborhood (unordered).
        """
        neighbors = set(self.graph.neighbors(vertex))
        
        new_neighbors = set(neighbors)
        for kh in range(k - 1):
            if len(new_neighbors) == 0: break

            next_hop = set.union(*(set(self.graph.neighbors(vi)) for vi in new_neighbors))
            new_neighbors = next_hop.difference(neighbors)
            neighbors |= next_hop 

        return list(neighbors)
    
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
    
    def _remove_singletons(self):
        """Removes isolated nodes in the underlying data struct (nodes without connection in the graph)
        """
        singleton_nodes = set(nx.isolates(self.graph))
        singleton_vlst_idxes = set(self._vertex_indexing[vi] for vi in singleton_nodes)
        assert len(singleton_nodes) == len(singleton_vlst_idxes)

        non_singleton_mask = np.array([idx not in singleton_vlst_idxes for idx in sorted(self._vertex_indexing.values())])
        assert np.count_nonzero(non_singleton_mask == False) == len(singleton_nodes)
        
        for key, dat in self.node_attributes.items():
            if key == KEY_metadata and dat is None: continue
            
            _markers, _node_data = dat
            self.node_attributes[key] = (_markers, _node_data[non_singleton_mask])

        self.graph.remove_nodes_from(singleton_nodes)
        self.vertices = [vi for vi, non_singleton in zip(self.vertices, non_singleton_mask) if non_singleton]
        self._vertex_indexing = {vi:idx for idx, vi in enumerate(self.vertices)}

        # Sanity checks for graph re-construction
        assert len(self.vertices) == len(self._vertex_indexing) == nx.number_of_nodes(self.graph)
        nvertices = nx.number_of_nodes(self.graph)
        assert all(v[1].shape[0] == nvertices for k,v in self.node_attributes.items() if v is not None) 

def load_omicsgraph(fpath: str) -> OmicsGraph:
    """Loads an OmicsGraph object saved to the specified filepath (HDF5; any extension).

    To save an OmicsGraph, see dump_omicsgraph.

    Args:
        fpath: a file path where the object is saved (HDF5, written by dump_omicsgraph)

    Returns:
        The OmicsGraph object saved at fpath. 
    """
    convert_to_strings = lambda a: [ai.decode('utf-8') for ai in a]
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
    """Saves an OmicsGraph object to the specified filepath (HDF5). To reload, see load_omicsgraph.

    The label is stored as a (1, 1) array, as the preprocessing scripts have always written it ([label] wrapped once
    more); a loaded graph's label is that (1, 1) array, and saving it again keeps the shape (round trips are stable).

    Args:
        input_graph: an OmicsGraph object to be saved
        fpath: a file path where the object is saved
    """
    vertex_lst = input_graph.vertices
    edge_lst = list(input_graph.graph.edges())
    
    graph_label = np.asarray(input_graph.graph_label).reshape(1, 1)
    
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
