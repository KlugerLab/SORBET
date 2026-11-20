import unittest
from unittest.mock import patch

import torch

from SORBET.learning.models import PatchSorbet, SGCSorbet
from SORBET.learning.models.sorbet_sgc import (
    khop_pairs, operator, propagate, readout_statistics, weighted_quantile,
)


class TestSGCPropagation(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[2., -1., -3.], [4., -5., 8.], [8., -2., 1.], [-3., 7., 9.]])
        self.edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        self.mean = torch.stack([self.x[1], (self.x[0] + self.x[2]) / 2, self.x[1], self.x[3]])

    def test_mean_uses_neighbor_values_and_keeps_isolates_with_or_without_column_blocks(self):
        direct = operator(self.x, self.edges)
        torch.testing.assert_close(direct(self.x), self.mean)
        with patch("SORBET.learning.models.sorbet_sgc._GATHER_LIMIT", 4):
            blocked = operator(self.x, self.edges)
            torch.testing.assert_close(blocked(self.x), self.mean)

    def test_sgconv_matches_dense_symmetric_normalization_and_supports_multiple_hops(self):
        adjacency = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.]])
        degree = adjacency.sum(1).rsqrt()
        dense = adjacency * degree[:, None] * degree[None, :]
        expected = torch.cat([self.x, dense @ self.x, dense @ dense @ self.x], dim=1)
        torch.testing.assert_close(propagate(self.x, self.edges, hops=2, propagation="sgconv"), expected)
        with self.assertRaisesRegex(ValueError, "Unknown propagation"):
            operator(self.x, self.edges, "unsupported")

    def test_personalized_pagerank_and_aggregators_match_dense_calculation(self):
        mean_operator = torch.tensor([[0., 1., 0., 0.], [0.5, 0., 0.5, 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])
        alpha = 0.25
        once = (1 - alpha) * mean_operator @ self.x + alpha * self.x
        twice = (1 - alpha) * mean_operator @ once + alpha * self.x
        high = torch.stack([self.x[1], self.x[[0, 2]].max(0).values, self.x[1], self.x[3]])
        low = torch.stack([self.x[1], self.x[[0, 2]].min(0).values, self.x[1], self.x[3]])
        spread = torch.stack([torch.full((3,), 1e-4), (high[1] - low[1]) / 2, torch.full((3,), 1e-4), torch.zeros(3)])
        result = propagate(self.x, self.edges, hops=1, ppr=True, alpha=alpha, ppr_steps=2, aggregators=["max", "min", "std"])

        torch.testing.assert_close(result, torch.cat([self.x, self.mean, twice, high, low, spread], dim=1))
        with self.assertRaisesRegex(ValueError, "Unknown aggregator"):
            propagate(self.x, self.edges, hops=0, aggregators=["median"])

    def test_two_hop_memberships_exclude_centers_and_leave_isolates_empty(self):
        centers, members = khop_pairs(self.edges, n=4, hops=2, exclude_center=True)
        self.assertCountEqual(list(zip(centers.tolist(), members.tolist())), [
            (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1),
        ])


class TestSGCReadout(unittest.TestCase):
    def test_weighted_quantiles_interpolate_at_weight_midpoints_and_clamp_endpoints(self):
        values = torch.tensor([8., 0., 4.])
        weights = torch.tensor([0.2, 0.2, 0.6])
        for q, expected in [(0, 0), (0.3, 2), (0.5, 4), (0.7, 6), (1, 8)]:
            with self.subTest(q=q):
                self.assertAlmostEqual(weighted_quantile(values, weights, q).item(), expected, places=5)

    def test_readout_groups_interleaved_patches_and_normalizes_quantile_weights(self):
        logits = torch.tensor([1., -2., 5.])
        weights = torch.tensor([1., 7., 3.])
        graph = torch.tensor([0, 1, 0])

        result = readout_statistics(logits, weights, graph, 2, ["q50", "max"])

        torch.testing.assert_close(result, torch.tensor([[4., 5.], [-2., -2.]]))
        with self.assertRaisesRegex(ValueError, "Unknown readout statistic"):
            readout_statistics(logits, weights, graph, 2, ["sd"])

    def test_forward_combines_calibrated_readout_while_loss_balances_graphs(self):
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(
                1, hops=1, stats=["mean"], pool_stats=["mean", "max", "q50"], readout="marker",
                instance_weight="graph", l2_penalty=0.2, head_clip=0,
            ).eval()
        with torch.no_grad():
            model.norm.running_var.fill_(1 - model.norm.eps)
            model.head.weight.copy_(torch.tensor([[2., -1.]]))
            model.head.bias.zero_()
        model.set_calibration(alpha=3, beta=-1, scale=2, pool_weights=[0.25, 0.5, 0.25])
        x = torch.tensor([[1.], [5.], [-2.]])
        edges = torch.empty((2, 0), dtype=torch.long)
        graphs = torch.tensor([0, 0, 1])
        hierarchy = {"assign_1": torch.arange(3), "patch_mass": torch.tensor([1., 3., 7.])}
        out = model.forward_full(x, edges, graphs, **hierarchy)

        torch.testing.assert_close(out["instance"], x[:, 0])
        torch.testing.assert_close(out["attention"], torch.tensor([0.25, 0.75, 1.]))
        torch.testing.assert_close(out["instance_weight"], torch.tensor([0.5, 0.5, 1.]))
        torch.testing.assert_close(out["readout_stats"], torch.tensor([[4., 5., 4.], [-2., -2., -2.]]))
        expected_logits = torch.tensor([5.75, -4.])
        torch.testing.assert_close(model(x, edges, graphs, **hierarchy), expected_logits)
        torch.testing.assert_close(model.graph_probabilities(out), expected_logits.sigmoid())
        patch_probs = x[:, 0].sigmoid()
        mean_probs = torch.stack([0.25 * patch_probs[0] + 0.75 * patch_probs[1], patch_probs[2]])
        torch.testing.assert_close(model.mean_patch_probabilities(out), mean_probs)
        ablated = model.forward_full(x, edges, graphs, ablate=True, **hierarchy)
        torch.testing.assert_close(ablated["instance"], 2 * x[:, 0])
        expected_loss = (torch.nn.functional.softplus(torch.tensor([1., 5.])).mean()
                         + torch.nn.functional.softplus(torch.tensor(2.))) / 2
        torch.testing.assert_close(model.loss(out, torch.tensor([0, 1])), expected_loss + 1)

    def test_base_requires_an_architecture_and_rejects_noncontiguous_patches(self):
        base = PatchSorbet()
        x = torch.ones(2, 1)
        edges = torch.empty((2, 0), dtype=torch.long)
        with self.assertRaises(NotImplementedError):
            base.config()
        with self.assertRaises(NotImplementedError):
            base.cell_columns(x, edges)
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(1)
        with self.assertRaisesRegex(AssertionError, "patch ids must be contiguous"):
            model(x, edges, torch.zeros(2, dtype=torch.long), assign_1=torch.tensor([0, 2]))


class TestPatchEmbeddings(unittest.TestCase):
    def test_embeddings_use_running_statistics_and_restore_training_mode(self):
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(1, hops=0, stats=["mean", "max"], head_clip=0).train()
        with torch.no_grad():
            model.norm.running_var.fill_(4 - model.norm.eps)
            model.norm.running_mean.fill_(2)
            model.head.weight.fill_(3)
            model.head.bias.fill_(0.5)
        x = torch.tensor([[2.], [6.], [10.]])
        edges = torch.tensor([[0, 1], [1, 0]])
        batch = torch.tensor([0, 0, 1])
        mass = torch.tensor([0.5, 0.5])

        patch_out = model.patch_embedding(x, edges, batch, assign_1=torch.tensor([0, 0, 1]), patch_mass=mass)

        # Patch 0 mixes the mean of 4 and the maximum of 6 before normalization.
        torch.testing.assert_close(patch_out["standardized"], torch.tensor([[1.5], [4.]]))
        torch.testing.assert_close(patch_out["weighted"], torch.tensor([[4.5], [12.]]))
        torch.testing.assert_close(patch_out["logit"], torch.tensor([5., 12.5]))
        torch.testing.assert_close(patch_out["patch_graph"], torch.tensor([0, 1]))
        torch.testing.assert_close(patch_out["mass"], mass)
        self.assertTrue(model.training)

        niche_out = model.cell_niche_embedding(x, edges, batch, hops=1, exclude_center=True, chunk=1)
        torch.testing.assert_close(niche_out["empty"], torch.tensor([False, False, True]))
        torch.testing.assert_close(niche_out["standardized"], torch.tensor([[2.], [0.], [0.]]))
        torch.testing.assert_close(niche_out["logit"], torch.tensor([6.5, 0.5, 0.5]))
        self.assertTrue(model.training)
        torch.testing.assert_close(model.norm.running_mean, torch.tensor([2.]))
        with self.assertRaises(KeyError):
            model.patch_embedding(x, edges, batch)
        self.assertTrue(model.training)
