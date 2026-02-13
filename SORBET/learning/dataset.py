"""Dataset objects for use with torch / torch_geometric in training models.
"""
import os
import csv
from dataclasses import dataclass
from typing import List, Union, Tuple

from tqdm import tqdm as tqdm

import numpy as np

import torch
from torch_geometric.data import Data, Dataset

from ..data_handling import OmicsGraph 
from ..data_handling import load_omicsgraph, load_subgraph_masking_record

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
        self._processed_files = _convert_masks(subgraph_masks_fpath, split) 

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
        return torch.load(subgraph_fpath, weights_only=False)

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
            mask = subgraph_masks.masks[subgraph_id]
            subgraph = igraph.make_subgraph(mask)
            
            torch_subgraph = _convert_to_torchgraph(subgraph, normalization_key) 
            
            _ofpath = os.path.join(subgraphs_dirpath, f'{subgraph_id}.pt')
            torch.save(torch_subgraph, _ofpath)
    
    return subgraphs_dirpath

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

def _convert_masks(subgraph_masks_fpath: str, split: List[str] = None) -> List[Tuple[str, np.ndarray]]:
    """Converts a SubgraphMasks object to a list of graph files and associated masks.
    """
    subgraph_masks = load_subgraph_masking_record(subgraph_masks_fpath) 
    _id_to_mask_map = subgraph_masks.masks
    
    if split is None:
        split = list(subgraph_masks.graphs.keys())

    subgraph_fnames = list()
    for graph_id in split:
        _subgraph_ids = subgraph_masks.subgraph_mapping.get(graph_id, list())
        subgraph_fnames.extend(f'{subgraph_id}.pt' for subgraph_id in _subgraph_ids)

    return subgraph_fnames 
