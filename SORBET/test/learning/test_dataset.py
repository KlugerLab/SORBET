import unittest

import numpy as np
import torch

from SORBET.data_handling import OmicsGraph
from SORBET.learning.dataset import omicsgraph_to_torch


class TestOmicsGraphConversion(unittest.TestCase):
    def test_conversion_preserves_row_order_and_interleaves_edge_directions(self):
        graph = OmicsGraph([90, 20, 30], [(90, 30), (20, 30)], np.array([[9], [2], [3]]), ["a"], [1])
        graph.set_node_data(np.array([[0.9], [0.2], [0.3]]), "scaled")

        data = omicsgraph_to_torch(graph, "scaled")

        torch.testing.assert_close(data.x, torch.tensor([[0.9], [0.2], [0.3]]))
        torch.testing.assert_close(data.edge_index, torch.tensor([[0, 2, 1, 2], [2, 0, 2, 1]]))
        torch.testing.assert_close(data.y, torch.tensor([1]))
        torch.testing.assert_close(omicsgraph_to_torch(graph).x, torch.tensor([[9.0], [2.0], [3.0]]))

    def test_conversion_supports_a_graph_with_no_edges_after_an_edit(self):
        graph = OmicsGraph([3, 9], [(3, 9)], np.ones((2, 1)), ["a"], 0)
        graph.graph.clear_edges()

        data = omicsgraph_to_torch(graph)

        torch.testing.assert_close(data.edge_index, torch.empty((2, 0), dtype=torch.long))
        self.assertEqual(data.num_nodes, 2)
