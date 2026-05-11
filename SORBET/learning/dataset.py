"""Dataset objects for use with torch / torch_geometric in training models.
"""
import os
import pickle
import csv
from dataclasses import dataclass
from typing import List, Union, Tuple, Dict, Any, Optional

from tqdm import tqdm as tqdm

import numpy as np

import torch
from torch_geometric.data import Data, Dataset, Batch
from torch_geometric.utils import k_hop_subgraph

from ..data_handling.graph_model import OmicsGraph, load_omicsgraph
from ..data_handling.subgraph_extraction_utils import load_subgraph_masking_record

class TorchOmicsDataset(Dataset):
    """The base torch_geometric dataset use for feeding data in to model training procedures

    Attributes:
        _processed_dir: Directory path for loaction of processed files.
        _processed_files: List of processed files. Used in conjunction w/ _processed_dir.

    """
    def __init__(self, root: str, processed_dirpath: str, subgraph_masks_fpath: str, split: List[str] = None, transform=None, pre_transform=None, pre_filter=None):
        """Initializes a TorchOmicsDataset.

        Largely follows the standard format (similar to tutorials) prescribed by the torch_geometric package.

        Args:
            root: root directory. All filepaths are relative to this path.
            processed_dirpath: directory path containing processed graph files.
            subgraph_masks_fpath: filepath to the SubgraphMasks object. 
            split: list of graph ids. Used to select a subset of files to include (e.g., for cross validation) 
            transform: torch_geomtric data standard. Not used.
            pre_transform: torch_geomtric data standard. Not used.
            pre_filter: torch_geomtric data standard. Not used.
        """
        super().__init__(root, transform, pre_transform, pre_filter)

        self._processed_dir = processed_dirpath
        self._processed_files, self._graph_ids = _convert_masks(subgraph_masks_fpath, split) 

    @property
    def processed_dir(self) -> str:
        """Getter function for the location of processed torch graphs

        Returns:
            Processed file directory path.
        """
        return self._processed_dir 
    
    @property
    def processed_file_names(self) -> List[str]:
        """Getter function for the processed torch graph files.

        Returns:
            Processed torch file names.
        """
        return self._processed_files

    def len(self) -> int:
        """Function computing the number of subgraphs included in this dataset.

        Note, this can vary depending on the specific graphs identified using the `split` initialization argument.

        Returns:
            Number of graphs included in this dataset. 
        """
        return len(self.processed_file_names)

    def get(self, idx: int) -> Data:
        """Get a specific subgraph based on indexing in the _processed_files list.

        Args:
            idx: index in the list of processed files returned by processed_file_names
        
        Returns:
            A torch_geomtric Data object representing a specific subgraph.    
        """
        subgraph_fname = self.processed_file_names[idx]
        subgraph_fpath = os.path.join(self._processed_dir, subgraph_fname)
        # weights_only=False needed for PyTorch 2.6+ when loading torch_geometric Data objects
        data = torch.load(subgraph_fpath, weights_only=False)
        data.graph_id = self._graph_ids[idx]
        # Multi-scale: parse scale from subgraph id (e.g. ..._s0_... -> 0, ..._s1_... -> 1)
        subgraph_id = os.path.splitext(subgraph_fname)[0]
        data.scale_id = 1 if "_s1_" in subgraph_id else 0
        return data


class DynamicResamplingTorchOmicsDataset(Dataset):
    """Torch dataset that samples k-hop subgraphs from full graph tensors on demand.

    This preserves the historical IMC/CODEX training behavior where anchor cells are
    re-sampled before each training/evaluation pass instead of using a fixed
    precomputed mask file. It is opt-in and does not affect the fixed-mask
    submission path.
    """

    def __init__(
        self,
        root: str,
        processed_dirpath: str,
        cell_distributions_fpath: str,
        split: List[str] = None,
        subgraphs_per_graph: int = 20,
        n_hops: int = 10,
        replace: bool = False,
        cache_graphs: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        super().__init__(root, transform, pre_transform, pre_filter)
        self._processed_dir = processed_dirpath
        self._cell_distributions_fpath = cell_distributions_fpath
        self.split = split
        self.n_samples_per_graph = subgraphs_per_graph
        self.n_hops_per_subgraph = n_hops
        self.replace = replace
        self.cache_graphs = cache_graphs
        self._graph_cache: Dict[str, Data] = {}
        with open(cell_distributions_fpath, "rb") as ifile:
            self._cell_distributions = pickle.load(ifile)
        self._processed_files: List[str] = []
        self._cell_idx_mapping: List[Tuple[str, str, int]] = []
        self.resample()

    @property
    def processed_dir(self) -> str:
        return self._processed_dir

    @property
    def processed_file_names(self) -> List[str]:
        return self._processed_files

    def len(self) -> int:
        return len(self.processed_file_names)

    def get(self, idx: int) -> Data:
        graph_id, graph_fname, anchor_idx = self._cell_idx_mapping[idx]
        if self.cache_graphs and graph_fname in self._graph_cache:
            torch_graph = self._graph_cache[graph_fname]
        else:
            graph_fpath = os.path.join(self._processed_dir, graph_fname)
            torch_graph = torch.load(graph_fpath, weights_only=False)
            if self.cache_graphs:
                self._graph_cache[graph_fname] = torch_graph
        node_subset, edge_subset, _, _ = k_hop_subgraph(
            node_idx=torch.tensor([anchor_idx], dtype=torch.long),
            num_hops=self.n_hops_per_subgraph,
            edge_index=torch_graph.edge_index,
            relabel_nodes=True,
            num_nodes=torch_graph.num_nodes,
        )
        subgraph = Data(
            x=torch_graph.x[node_subset],
            edge_index=edge_subset,
            y=torch_graph.y,
        )
        subgraph.graph_id = graph_id
        subgraph.scale_id = 0
        return subgraph

    def resample(self) -> None:
        graph_ids = list(self._cell_distributions) if self.split is None else list(self.split)
        missing = sorted(gi for gi in graph_ids if gi not in self._cell_distributions)
        if missing:
            raise KeyError(f"Missing cell sampling distributions for graph ids: {missing[:5]}")

        processed_files: List[str] = []
        cell_idx_mapping: List[Tuple[str, str, int]] = []
        for graph_id in graph_ids:
            cells, dist = self._cell_distributions[graph_id]
            cells = np.asarray(cells, dtype=int)
            dist = np.asarray(dist, dtype=np.float64)
            if cells.size == 0:
                raise ValueError(f"Graph '{graph_id}' has no candidate anchor cells.")
            if not np.all(np.isfinite(dist)) or float(dist.sum()) <= 0:
                dist = np.ones(cells.size, dtype=np.float64) / float(cells.size)
            else:
                dist = dist / dist.sum()
            replace = self.replace or cells.size < self.n_samples_per_graph
            anchors = np.random.choice(cells, size=self.n_samples_per_graph, p=dist, replace=replace)
            for local_idx, anchor_idx in enumerate(anchors):
                processed_files.append(f"{graph_id}_sg_{local_idx}.pt")
                cell_idx_mapping.append((graph_id, f"{graph_id}.pt", int(anchor_idx)))

        self._processed_files = processed_files
        self._cell_idx_mapping = cell_idx_mapping

def preprocess_subgraphs_for_torch(graphs_fpath: str, subgraph_masks_fpath: str, 
        normalization_key: str = "non_normalized", subgraphs_dirpath: str = None, progressbar: bool = False):
    """Converts OmicsGraph objects into torch files. 
    """
    if subgraphs_dirpath is None:
        import time
        unique = str(time.time()).replace(".", "_")
        subgraphs_dirpath = f'/tmp/{unique}'
        os.makedirs(subgraphs_dirpath)

    subgraph_masks = load_subgraph_masking_record(subgraph_masks_fpath)
    
    for graph_id, subgraph_ids in tqdm(subgraph_masks.subgraph_mapping.items(), disable = not progressbar):
        graph_fname = subgraph_masks.graphs[graph_id]
        graph_fpath = os.path.join(graphs_fpath, graph_fname)
        
        igraph = load_omicsgraph(graph_fpath)

        for subgraph_id in subgraph_ids:
            mask = np.asarray(subgraph_masks.masks[subgraph_id], dtype=bool)
            if len(mask) != len(igraph.vertices):
                raise ValueError(
                    f"Subgraph mask '{subgraph_id}' length ({len(mask)}) does not match graph '{graph_fname}' "
                    f"vertex count ({len(igraph.vertices)}). Use masks computed on this graph set "
                    "(e.g. for graphs_scvi, recompute masks from graphs_scvi)."
                )
            subgraph = igraph.make_subgraph(mask)
            
            torch_subgraph = _convert_to_torchgraph(subgraph, normalization_key) 
            
            _ofpath = os.path.join(subgraphs_dirpath, f'{subgraph_id}.pt')
            torch.save(torch_subgraph, _ofpath)
    
    return subgraphs_dirpath


def preprocess_graphs_for_torch(
    graphs_fpath: str,
    normalization_key: str = "non_normalized",
    graphs_dirpath: str = None,
    progressbar: bool = False,
) -> str:
    """Convert complete OmicsGraph files into torch graph tensors."""
    if graphs_dirpath is None:
        import time
        unique = str(time.time()).replace(".", "_")
        graphs_dirpath = f"/tmp/{unique}"
        os.makedirs(graphs_dirpath)

    for graph_fname in tqdm(os.listdir(graphs_fpath), disable=not progressbar):
        if not graph_fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(graph_fname)[0]
        graph_fpath = os.path.join(graphs_fpath, graph_fname)
        igraph = load_omicsgraph(graph_fpath)
        torch_graph = _convert_to_torchgraph(igraph, normalization_key)
        torch.save(torch_graph, os.path.join(graphs_dirpath, f"{graph_id}.pt"))

    return graphs_dirpath


def define_cell_sampling_distribution(
    graphs_dirpath: str,
    marker: str,
    marker_mask: str = None,
    ofpath: str = None,
    abs_weights: bool = False,
) -> str:
    """Build per-graph anchor sampling distributions from a marker channel.

    Historical IMC used absolute marker weights because z-normalized values can
    be negative. CODEX to-range inputs are nonnegative, so abs_weights can stay
    false there.
    """
    if ofpath is None:
        import time
        unique = str(time.time()).replace(".", "_")
        ofpath = f"/tmp/{unique}.p"

    per_graph = {}
    for graph_fname in tqdm(sorted(os.listdir(graphs_dirpath)), disable=True):
        if not graph_fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(graph_fname)[0]
        igraph = load_omicsgraph(os.path.join(graphs_dirpath, graph_fname))
        try:
            vertices, expression = igraph.get_marker(marker, node_mask_key=marker_mask)
        except Exception:
            vertices, expression = igraph.get_marker(marker, node_mask_key=None)
        expression = np.asarray(expression, dtype=np.float64)
        if abs_weights:
            expression = np.abs(expression)
        expression = np.nan_to_num(expression, nan=0.0, posinf=0.0, neginf=0.0)
        expression = np.clip(expression, 0.0, None)
        if expression.sum() <= 0:
            dist = np.ones(len(vertices), dtype=np.float64) / float(len(vertices))
        else:
            dist = expression / expression.sum()
        per_graph[graph_id] = (list(range(len(vertices))), dist)

    with open(ofpath, "wb+") as ofile:
        pickle.dump(per_graph, ofile)
    return ofpath

def _convert_to_torchgraph(igraph: OmicsGraph, normalization_key: str) -> None:
    """Saves an OmicsGraph object to a torch Data object to the specified filepath.

    Args:
        igraph: input OmicsGraph object
    """
    """
    node_features = np.zeros((len(igraph.vertices), len(igraph.markers)), dtype=np.float64)
    for vidx, vertex in enumerate(igraph.vertices):
        marker_data = np.array([igraph.node_attributes[vertex][mi] for mi in igraph.markers])
        node_features[vidx] = marker_data
    """

    _, node_features = igraph.get_node_data(normalization_key)
    vertex_mapping = {vertex:vidx for vidx, vertex in enumerate(igraph.vertices)}
    
    edges = set(igraph.graph.edges())
    edge_index = np.zeros((2, len(edges) * 2), dtype=int)
    for eidx, (ei, ej) in enumerate(igraph.graph.edges()):
        ei_m, ej_m = vertex_mapping[ei], vertex_mapping[ej]
        edge_index[:, 2 * eidx] = [ei_m, ej_m]
        edge_index[:, 2 * eidx + 1] = [ej_m, ei_m]
    
    label = igraph.graph_label

    subgraph = Data(x = torch.tensor(node_features.astype(np.float64), dtype=torch.float), 
            edge_index = torch.tensor(edge_index, dtype=torch.long),
            y = torch.tensor(label, dtype=torch.long))
    
    return subgraph

def _convert_masks(subgraph_masks_fpath: str, split: List[str] = None) -> Tuple[List[str], List[str]]:
    """Converts a SubgraphMasks object to a list of subgraph file names and parallel list of graph IDs.

    Returns:
        (subgraph_fnames, graph_ids): same length; graph_ids[i] is the graph (tissue) ID for the i-th subgraph file.
    """
    subgraph_masks = load_subgraph_masking_record(subgraph_masks_fpath)
    if split is None:
        split = list(subgraph_masks.graphs.keys())

    subgraph_fnames = list()
    graph_ids = list()
    for graph_id in split:
        _subgraph_ids = subgraph_masks.subgraph_mapping.get(graph_id, list())
        subgraph_fnames.extend(f'{subgraph_id}.pt' for subgraph_id in _subgraph_ids)
        graph_ids.extend([graph_id] * len(_subgraph_ids))

    return subgraph_fnames, graph_ids


def make_batch_collate(overlap_edges_dict: Optional[Dict[str, np.ndarray]] = None):
    """Return a collate_fn that adds graph_index, scale_index, and optionally meta_edge_index.

    Sets batch.graph_index (subgraph -> graph id index) and batch.scale_index (0 or 1 for multi-scale).
    overlap_edges_dict: graph_id -> edge_index (2, E) in local subgraph indices. If None, only graph_index and scale_index are set.
    """
    def collate_fn(batch_list: List[Data]) -> Batch:
        batch = Batch.from_data_list(batch_list)
        # Get graph_id per subgraph from batch_list (PyG may not preserve custom attrs on Batch)
        graph_ids = [getattr(d, "graph_id", None) for d in batch_list]
        if all(g is None for g in graph_ids):
            graph_ids = list(range(len(batch_list)))  # fallback: one graph per subgraph
        unique_gids = list(dict.fromkeys(graph_ids))
        gid_to_idx = {g: i for i, g in enumerate(unique_gids)}
        graph_index = torch.tensor([gid_to_idx[g] for g in graph_ids], dtype=torch.long)
        batch.graph_index = graph_index
        batch.unique_graph_ids = unique_gids  # order matches graph_index 0, 1, ...
        scale_ids = [getattr(d, "scale_id", 0) for d in batch_list]
        batch.scale_index = torch.tensor(scale_ids, dtype=torch.long)

        if overlap_edges_dict is not None:
            meta_edges = []
            for g in unique_gids:
                edges = overlap_edges_dict.get(g)
                if edges is None or (hasattr(edges, "size") and edges.size == 0):
                    continue
                indices = [i for i, gid in enumerate(graph_ids) if gid == g]
                start_idx = indices[0]
                if isinstance(edges, np.ndarray):
                    edges = torch.from_numpy(edges).long()
                meta_edges.append(edges + start_idx)
            if meta_edges:
                batch.meta_edge_index = torch.cat(meta_edges, dim=1)
            else:
                batch.meta_edge_index = torch.zeros(2, 0, dtype=torch.long)
        return batch

    return collate_fn


def load_overlap_edges_for_masks(subgraph_masks_fpath: str, overlap_dir: Optional[str] = None) -> Optional[Dict[str, np.ndarray]]:
    """Load precomputed overlap edges. Path is overlap_dir/overlap_edges_<basename(masks)>.p or next to masks file."""
    base = os.path.splitext(os.path.basename(subgraph_masks_fpath))[0]
    if overlap_dir:
        path = os.path.join(overlap_dir, f"overlap_edges_{base}.p")
    else:
        path = os.path.join(os.path.dirname(subgraph_masks_fpath), f"overlap_edges_{base}.p")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
