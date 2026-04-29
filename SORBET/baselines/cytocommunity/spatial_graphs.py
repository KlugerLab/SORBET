"""This file replaces Step1_ConstructCellularSpatialGraphs.py
"""
from sklearn.neighbors import kneighbors_graph
import numpy as np
import pandas as pd
import math
import datetime
import os
import shutil
import torch
import torch_geometric.transforms as T
from torch_geometric.data import Data, InMemoryDataset

#from torch_geometric.data.data import DataEdgeAttr
# Allowlist the specific class/function
#torch.serialization.add_safe_globals([DataEdgeAttr])

def create_spatial_omics_image_dataset(vertices, edge_indices, node_features, labels, data_dirpath):
    """Wraps the properties in the original data into a single function.
    """
    n_nodes_per_graph = list()

    data_list = list()
    for vi, ei, ni, li in zip(vertices, edge_indices, node_features, labels):
        vi_reidxed = {vi:idx for idx, vi in enumerate(vi)}
        ei_reidxed = [[vi_reidxed[ej], vi_reidxed[ek]] for ej, ek in ei]

        edge_index = torch.from_numpy(np.array(ei_reidxed))
        x = torch.from_numpy(ni)
        y = torch.from_numpy(np.array([li]))

        data_list.append(Data(x = x, edge_index = edge_index.t().contiguous(), y=y))
        assert data_list[-1].validate()

        n_nodes_per_graph.append(ni.shape[0])

    class SpatialOmicsImageDataset(InMemoryDataset):
        def __init__(self, root, transform=None, pre_transform=None):
            super(SpatialOmicsImageDataset, self).__init__(root, transform, pre_transform)
            self.data, self.slices = torch.load(self.processed_paths[0],  weights_only=False)

        @property
        def raw_file_names(self):
            return []

        @property
        def processed_file_names(self):
            return ["SpatialOmicsImageDataset.pt"]

        def download(self):
            pass

        def process(self):
            # Read data_list into huge `Data` list.
            data, slices = self.collate(data_list)
            torch.save((data, slices), self.processed_paths[0])

    return SpatialOmicsImageDataset(data_dirpath, transform = T.ToDense(max(n_nodes_per_graph)))
