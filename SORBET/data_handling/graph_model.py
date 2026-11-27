"""Represent one spatial omics graph and serialize it to HDF5.

An OmicsGraph describes one profiled region (for example a tissue section, a
region of interest or a field of view) as a graph of cells with per-cell data.
It holds:

- The cell graph (networkx). Vertices are cell IDs and edges join spatial
  neighbors (see SORBET.data_handling.graph_construction).
- Node data under named keys. Each key maps to a pair (markers, array of shape
  (n_cells, n_markers)). The raw data are stored under "non_normalized"
  (KEY_unnormalized_data). Optional per-cell metadata, for example cell-level
  stain intensities, are stored under "metadata" (KEY_metadata).
  SORBET.data_handling.normalize adds further keys.
- The graph label (the binary outcome of the graph).

Cells without any edge are removed at construction, so the cell set of a graph
is defined by its edges.

dump_omicsgraph and load_omicsgraph write and read HDF5 files (extensions
.h5py, .hdf5 or .h5). A file holds the datasets vertices, edges (one row per
undirected edge) and graph_label, and a node_data group with markers and data
per key. Vertex IDs must be integers, because h5py stores NumPy arrays and
strings would come back as bytes.
"""
from typing import List, Optional, Sequence, Tuple, Union
import os
import h5py

import numpy as np
import networkx as nx

KEY_unnormalized_data = "non_normalized"
KEY_metadata = "metadata"
GRAPH_EXTENSIONS = ('.h5py', '.hdf5', '.h5')

def graph_files(directory: str) -> List[str]:
    """Return the sorted OmicsGraph file names in a directory.

    Files are recognized by the extensions in GRAPH_EXTENSIONS (.h5py, .hdf5,
    .h5). Other files are skipped, and so are files whose names start with a
    dot. The graph ID is the file name without its extension.

    Args:
        directory: Directory to list. Subdirectories are not searched.

    Returns:
        File names (not full paths) in sorted order.

    Raises:
        AssertionError: If the directory holds no OmicsGraph file, or if two
            files differ only in their extension and so share a graph ID.
    """
    fnames = sorted(f for f in os.listdir(directory) if f.endswith(GRAPH_EXTENSIONS) and not f.startswith('.'))
    assert fnames, f'no OmicsGraph files ({" / ".join(GRAPH_EXTENSIONS)}) in {directory}'
    stems = [os.path.splitext(f)[0] for f in fnames]
    assert len(set(stems)) == len(stems), f'graph ids repeated across file extensions in {directory}'
    return fnames

class OmicsGraph:
    """A graph of cells with per-cell data and a graph label.

    See the module docstring for the data model. Cells without any edge are
    removed at construction from the graph, from vertices and from all node
    data. get_khop_neighborhood returns the cells within k hops of a cell.

    Args:
        vertex_lst: Flat list of unique integer cell IDs.
        edge_lst: Pairs of cell IDs, one per undirected edge. Both IDs of a
            pair must be in vertex_lst.
        data: Array of shape (n_cells, n_markers) with rows in vertex_lst
            order. It is stored under "non_normalized".
        markers: Marker names, one per column of data.
        graph_label: Label of the graph, kept as passed (a scalar or a
            one-element sequence). dump_omicsgraph writes it to the file as a
            (1, 1) array.
        meta_markers: Optional per-cell metadata as a pair (metadata names,
            array of shape (n_cells, n_metadata) with rows in vertex_lst
            order), stored under "metadata". None means no metadata.

    Attributes:
        graph: The networkx cell graph. Its nodes are the cell IDs.
        node_attributes: Dictionary from node data key to a pair (markers,
            array of shape (n_cells, n_markers)), with rows in the order of
            vertices. The "metadata" key is always present and holds None when
            there is no metadata.
        vertices: Cell IDs in node data row order, after removal of the cells
            without edges.
        graph_label: Label as passed to the constructor, or a (1, 1) array
            after load_omicsgraph. Read it as int(np.ravel(graph_label)[0]).

    Raises:
        AssertionError: If vertex_lst is not a flat list of unique integers, if
            data or the metadata array does not have one row per cell, if data
            does not have one column per marker, or if an edge names a cell
            that is not in vertex_lst.
    """

    def __init__(self, vertex_lst: list, edge_lst: list, data: np.ndarray, markers: list, graph_label: Union[int, Sequence[int], np.ndarray], meta_markers: Optional[Tuple[list, np.ndarray]] = None):
        ids = np.asarray(vertex_lst)
        assert ids.ndim == 1, f'vertex_lst: a flat list of cell ids (got shape {ids.shape})'
        assert ids.size == 0 or np.issubdtype(ids.dtype, np.integer), \
            f'vertex_lst: integer cell ids (got {ids.dtype}; the HDF5 file stores integer ids only)'
        assert len(np.unique(ids)) == len(ids), f'vertex_lst: {len(ids) - len(np.unique(ids))} duplicate cell ids'
        assert np.ndim(data) == 2 and np.shape(data)[0] == len(ids), \
            f'data: one row per vertex ({np.shape(data)} for {len(ids)} vertices)'
        assert np.shape(data)[1] == len(markers), f'data: {np.shape(data)[1]} columns for {len(markers)} markers'
        if meta_markers is not None:
            assert len(meta_markers) == 2, 'meta_markers: a pair (metadata marker names, cells x metadata array)'
            assert np.shape(meta_markers[1])[0] == len(ids), \
                f'meta_markers: one row per vertex ({np.shape(meta_markers[1])} for {len(ids)} vertices)'

        self.graph = nx.Graph()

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
            self.node_attributes[KEY_metadata] = meta_markers
        else:
            self.node_attributes[KEY_metadata] = None

        self.graph_label = graph_label

        self._remove_singletons()

    def get_vertices(self) -> list:
        """Return cell IDs in node-data row order."""
        return self.vertices

    def get_marker(self, marker: str, nodes: Optional[list] = None, node_mask_key: Optional[str] = None) -> Tuple[list, np.ndarray]:
        """Return the values of one marker for all or selected cells.

        Args:
            marker: Name of the marker.
            nodes: Optional non-empty list of cell IDs. By default, all cells.
            node_mask_key: Node data key to read the marker from. By default,
                the unnormalized data are searched first, then the metadata.

        Returns:
            A pair (nodes, values). nodes is the passed list, or all vertices.
            values is an array of shape (n_nodes,) in the same order.

        Raises:
            ValueError: If the marker is not found.
            AssertionError: If node_mask_key is not a node data key or a
                requested cell is not in the graph.
            TypeError: If node_mask_key is "metadata" and the graph has no
                metadata.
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
        """Return the cells within k hops of a chosen cell.

        For k <= 1, return the immediate neighbors. For k >= 2, the result
        includes the starting cell if it has a neighbor. Callers that need the
        starting cell included or excluded for every k should add or discard it
        explicitly.

        Args:
            vertex: Cell ID around which the neighborhood is extracted.
            k: Neighborhood size in hops.

        Returns:
            Unordered list of the cell IDs in the k-hop neighborhood.
        """
        neighbors = set(self.graph.neighbors(vertex))

        new_neighbors = set(neighbors)
        for kh in range(k - 1):
            if len(new_neighbors) == 0: break

            next_hop = set.union(*(set(self.graph.neighbors(vi)) for vi in new_neighbors))
            new_neighbors = next_hop.difference(neighbors)
            neighbors |= next_hop

        return list(neighbors)

    def get_node_data(self, node_data_key: Optional[str] = None) -> Optional[Tuple[list, np.ndarray]]:
        """Return the markers and data stored under a node data key.

        Args:
            node_data_key: Node data key. By default, the unnormalized data.

        Returns:
            A pair (markers, data). markers lists the column names. data is an
            array of shape (n_cells, n_markers) with rows in the order of
            vertices. Both are the stored objects, not copies. For "metadata"
            on a graph without metadata, None is returned instead of a pair.

        Raises:
            AssertionError: If node_data_key is not a node data key.
        """
        if node_data_key is None:
            node_data_key = KEY_unnormalized_data
        else:
            assert node_data_key in self.node_attributes
        return self.node_attributes[node_data_key]

    def set_node_data(self, node_data: np.ndarray, node_data_key: str, markers: Optional[list] = None) -> None:
        """Store node data under a key, replacing any existing entry.

        Use this to add a transform of the node data, for example a
        normalization. The number of markers may differ from the raw data.

        Args:
            node_data: Array of shape (n_cells, n_markers) with rows in the
                order of vertices.
            node_data_key: Key under which the data are stored.
            markers: Column names of node_data. By default, the markers of the
                unnormalized data, which requires the same number of columns.

        Raises:
            AssertionError: If node_data does not have one row per cell and one
                column per marker.
        """
        assert len(self.vertices) == node_data.shape[0]
        if markers is None:
            markers = self.node_attributes[KEY_unnormalized_data][0]
        assert len(markers) == node_data.shape[1], \
            f'{node_data_key}: {node_data.shape[1]} columns for {len(markers)} markers'

        self.node_attributes[node_data_key] = (markers, node_data)

    def get_node_data_types(self) -> list:
        """Return the node data keys of this graph.

        Returns:
            List of keys in insertion order. It always contains
            "non_normalized" and "metadata". "metadata" is listed even when the
            graph has no metadata (its value is then None).
        """
        return list(self.node_attributes)

    def _remove_singletons(self):
        """Remove cells without any edge from the graph and node data."""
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
    """Load an OmicsGraph from an HDF5 file written by dump_omicsgraph.

    Args:
        fpath: Path of the file. Any extension is accepted.

    Returns:
        The stored OmicsGraph with all its node data keys. Its graph_label is a
        (1, 1) array.
    """
    convert_to_strings = lambda a: [ai.decode('utf-8') for ai in a]
    with h5py.File(fpath, 'r') as ifile:
        vertex_lst = ifile["vertices"][:]
        edge_lst = ifile["edges"][:]
        graph_label = ifile["graph_label"][:]
        if len(vertex_lst) and len(edge_lst) == 0:
            raise ValueError(f"{fpath}: {len(vertex_lst)} cells and no edge. Cells without an edge are dropped, "
                             f"so the graph would be empty; rebuild it or leave the file out.")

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
    """Save an OmicsGraph to an HDF5 file readable by load_omicsgraph.

    The label is stored as a (1, 1) array. A loaded graph carries that (1, 1)
    array as its label, and saving it again keeps the shape, so round trips are
    stable. Node data keys whose value is None (the metadata of a graph without
    metadata) are not written.

    Args:
        input_graph: OmicsGraph to save.
        fpath: Path of the output file. An existing file is overwritten.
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

def file_digest(path: str) -> str:
    """Return the SHA-256 hex digest of a file's content.

    The file is read in chunks of 1 MB, so large files are not loaded into
    memory. Two files with the same digest have the same content, whatever
    their names or modification times.

    Args:
        path: File to hash.

    Returns:
        Hex digest of 64 characters.
    """
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
