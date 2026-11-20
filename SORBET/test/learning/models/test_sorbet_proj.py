import unittest

import torch

from SORBET.learning.models import SGCProjSorbet, SGCSorbet


class TestSGCProjSorbet(unittest.TestCase):
    def test_frozen_identity_projection_matches_fixed_propagation(self):
        with torch.random.fork_rng(devices=[]):
            opts = dict(in_channel=2, hops=2, stats=["mean"], l2_penalty=0.1, random_seed=3)
            projection = SGCProjSorbet(**opts, proj_init="identity", freeze_proj=True)
            fixed = SGCSorbet(**opts)
        x = torch.tensor([[1., 5.], [3., 4.], [2., -1.]])
        edges = torch.tensor([[0, 1], [1, 0]])
        self.assertEqual(projection.hidden, 2)
        self.assertTrue(all(not p.requires_grad for p in projection.proj.parameters()))
        torch.testing.assert_close(projection.cell_columns(x, edges), fixed.cell_columns(x, edges))
        torch.testing.assert_close(projection.head.state_dict(), fixed.head.state_dict())
        torch.testing.assert_close(projection.penalty(), fixed.penalty())

    def test_each_hop_projects_the_unprojected_propagation_and_optional_own_block(self):
        with torch.random.fork_rng(devices=[]):
            model = SGCProjSorbet(2, hops=2, hidden=1, project_input=True, input_mean=[1, 1], input_sd=[2, 1])
        with torch.no_grad():
            for projection, weight in zip(model.proj, [[1., 0.], [0., 1.], [2., -1.]]):
                projection.weight.copy_(torch.tensor([weight]))
        x = torch.tensor([[3., 4.], [5., 7.], [7., 1.]])
        edges = torch.tensor([[0, 1], [1, 0]])

        self.assertEqual(model.config(), ("sgcproj", 2, 2, 1, "mean", True))
        torch.testing.assert_close(model.cell_columns(x, edges), torch.tensor([[1., 6., -1.], [2., 3., -2.], [3., 0., 6.]]))
        torch.testing.assert_close(model.graph_mask, torch.tensor([False, True, True]))

    def test_penalty_includes_only_trainable_projection_weights(self):
        with torch.random.fork_rng(devices=[]):
            model = SGCProjSorbet(2, hops=1, hidden=1, project_input=True, l2_penalty=0.25, conv_l2=0.5)
        with torch.no_grad():
            model.head.weight.copy_(torch.tensor([[2., 3.]]))
            model.proj[0].weight.copy_(torch.tensor([[1., 2.]]))
            model.proj[1].weight.copy_(torch.tensor([[3., 4.]]))
        model.proj[0].weight.requires_grad_(False)

        self.assertAlmostEqual(model.penalty().item(), 0.25 * 4 + 0.5 * (9 + 25))
        with self.assertRaisesRegex(AssertionError, "proj_init"):
            SGCProjSorbet(1, proj_init="unsupported")
