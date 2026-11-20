import numpy as np
import torch
from torch_geometric.data import Data

from SORBET.learning.dataset_hierarchical import HierarchicalGraphs


CPU = torch.device("cpu")


def training_graphs():
    graphs, coords = {}, {}
    for i in range(6):
        key = f"g{i}.pt"
        graphs[key] = Data(
            x=torch.tensor([[i, 1.0], [i + 1, 1.0], [i + 2, 1.0], [i + 3, 1.0]]),
            edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
            y=torch.tensor([i % 2]),
        )
        coords[key] = np.array([[0, 0], [1, 0], [3, 0], [7, 0]], dtype=float)
    return HierarchicalGraphs(graphs, coords, [2.5], min_fragment=0, bank_size=2)
