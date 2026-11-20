import unittest

import torch
from torch.nn.functional import gelu
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GINConv, SAGEConv

from SORBET.learning.models import (
    ConvSorbet, GATPatchSorbet, GATv2PatchSorbet, GCNPatchSorbet, GINPatchSorbet, SAGEPatchSorbet,
)


class TestConvSorbet(unittest.TestCase):
    def test_fixed_convolutions_append_each_hidden_layer_to_standardized_inputs(self):
        cases = [
            (SAGEPatchSorbet, "sage", SAGEConv),
            (GCNPatchSorbet, "gcn", GCNConv),
            (GINPatchSorbet, "gin", GINConv),
            (GATPatchSorbet, "gat", GATConv),
            (GATv2PatchSorbet, "gatv2", GATv2Conv),
        ]
        x = torch.tensor([[2., 3.], [6., 7.], [10., 5.]])
        edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        standardized = torch.tensor([[0., 0.], [2., 1.], [4., 0.5]])
        for cls, name, layer_type in cases:
            with self.subTest(conv=name), torch.random.fork_rng(devices=[]):
                model = cls(2, layers=2, hidden=4, heads=2, input_mean=[2, 3], input_sd=[2, 4], random_seed=5)
                self.assertEqual(model.config()[2], name)
                for layer in model.convs:
                    self.assertIsInstance(layer, layer_type)
                first = gelu(model.convs[0](standardized, edges))
                second = gelu(model.convs[1](first, edges))
                columns = model.cell_columns(x, edges)
                torch.testing.assert_close(columns, torch.cat([standardized, first, second], dim=1))
                torch.testing.assert_close(model.graph_mask, torch.tensor([False, False] + [True] * 8))
                columns.sum().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.convs.parameters()))

    def test_edge_dropout_changes_training_edges_only(self):
        x = torch.tensor([[1.], [3.]])
        edges = torch.tensor([[0, 1], [1, 0]])
        with torch.random.fork_rng(devices=[]):
            model = ConvSorbet(1, layers=1, hidden=1, edge_dropout=1.)
        with torch.no_grad():
            model.convs[0].lin_l.weight.fill_(1)
            model.convs[0].lin_l.bias.zero_()
            model.convs[0].lin_r.weight.zero_()

        with torch.random.fork_rng(devices=[]):
            torch.testing.assert_close(model.cell_columns(x, edges), torch.cat([x, torch.zeros_like(x)], dim=1))
        torch.testing.assert_close(model.eval().cell_columns(x, edges), torch.cat([x, gelu(x.flip(0))], dim=1))

    def test_l2_separates_own_and_convolution_weights_and_ignores_bias(self):
        with torch.random.fork_rng(devices=[]):
            model = ConvSorbet(1, layers=1, hidden=1, l2_penalty=0.25, conv_l2=0.5)
        with torch.no_grad():
            for p in model.convs[0].parameters():
                p.fill_(2 if p.dim() >= 2 else 10)
            model.head.weight.copy_(torch.tensor([[2., 3.]]))
            model.head.bias.fill_(10)
        self.assertAlmostEqual(model.penalty().item(), 0.25 * 4 + 0.5 * (9 + 4 + 4))
        model.conv_l2 = None
        self.assertAlmostEqual(model.penalty().item(), 0.25 * (4 + 9 + 4 + 4))

    def test_invalid_convolution_and_attention_widths_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown conv"):
            ConvSorbet(1, conv="unsupported", layers=1)
        with self.assertRaisesRegex(AssertionError, "must be a multiple of heads"):
            GATPatchSorbet(1, layers=1, hidden=3, heads=2)
        with self.assertRaisesRegex(AssertionError, "conv = sage"):
            SAGEPatchSorbet(1, conv="gcn")
