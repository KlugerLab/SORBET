"""Shared utilities for baselines: extract graph data from SORBET-style h5 graph files."""
import os
from typing import List, Tuple, Optional

import numpy as np
import h5py


# Extensions used by SORBET for graph files (OmicsGraph save format)
GRAPH_EXTENSIONS = (".h5", ".h5py")


def extract_graph_data(
    data_dirpath: str, data_key: str
) -> Tuple[List[str], List[int], Tuple[List, List], List[np.ndarray], Optional[List[str]]]:
    """Extracts data from the raw graph directories.
    Explicitly depends on the structure of the stored graph files. Compatible with
    SORBET.data_handling.graph_model.OmicsGraph save format.

    Args:
        data_dirpath: filepath to the directory containing the saved (full graph) OmicsGraph objects
        data_key: the specified data key used for node data (e.g. 'log_normalize', 'non_normalized').

    Returns:
        graph_ids: list of graph ids (filename without extension).
        graph_labels: list of graph labels (binary).
        (vertices, edges): list of vertex arrays and list of edge arrays per graph.
        data_arrs: list of node feature arrays per graph.
        markers: list of marker names, or None if no graphs loaded.

    Raises:
        FileNotFoundError: if data_dirpath is not a directory or no graph files found.
        KeyError: if a graph file does not contain node_data/<data_key>.
    """
    if not os.path.isdir(data_dirpath):
        raise FileNotFoundError(f"Data directory is not a directory or does not exist: {data_dirpath}")

    graph_files = [
        f for f in os.listdir(data_dirpath)
        if os.path.splitext(f)[1].lower() in GRAPH_EXTENSIONS
    ]
    if not graph_files:
        raise FileNotFoundError(
            f"No graph files (extension in {GRAPH_EXTENSIONS}) found in {data_dirpath}"
        )

    graph_ids = []
    graph_labels = []
    vertices = []
    edges = []
    data_arrs = []
    markers = None

    node_data_prefix = f"/node_data/{data_key}"

    for graph_fname in sorted(graph_files):
        fpath = os.path.join(data_dirpath, graph_fname)
        _graph_id = os.path.splitext(graph_fname)[0]
        try:
            with h5py.File(fpath, "r") as ifile:
                if node_data_prefix not in ifile:
                    raise KeyError(
                        f"Graph {graph_fname} has no node_data key '{data_key}'. "
                        f"Available: {list(ifile.get('node_data', {}).keys())}"
                    )
                _vertex_lst = np.asarray(ifile["vertices"][:])
                _edge_lst = np.asarray(ifile["edges"][:])
                _graph_label = np.asarray(ifile["graph_label"][:])
                _markers = ifile[f"{node_data_prefix}/markers"][:]
                _data = ifile[f"{node_data_prefix}/data"][:]
        except Exception as e:
            raise RuntimeError(f"Failed to read graph file {fpath}: {e}") from e

        markers = [mi.decode("ascii") if isinstance(mi, bytes) else str(mi) for mi in _markers]
        graph_ids.append(_graph_id)
        graph_labels.append(int(_graph_label.flat[0]))
        vertices.append(_vertex_lst)
        edges.append(_edge_lst)
        data_arrs.append(_data)

    return graph_ids, graph_labels, (vertices, edges), data_arrs, markers
