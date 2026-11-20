import unittest

import torch

from SORBET.learning.models import KernelSorbet
from SORBET.learning.models.sorbet_kernel import kernel_columns


class TestKernelSorbet(unittest.TestCase):
    def test_gaussian_columns_match_dense_reference_with_batch_isolation_and_cutoff(self):
        x = torch.tensor([[0., 1.], [2., 3.], [4., 0.], [30., 6.], [40., 7.], [50., 8.]], dtype=torch.float64)
        pos = torch.tensor([[0., 0.], [1., 0.], [3., 0.], [0., 0.], [1., 0.], [10., 0.]], dtype=torch.float64)
        batch = torch.tensor([0, 0, 0, 1, 1, 1])
        with torch.random.fork_rng(devices=[]):
            model = KernelSorbet(
                2, bandwidths=[0.75, 2.], radius=2., input_mean=[1, 1], input_sd=[2, 3], random_seed=3,
            ).double()
        edges = torch.empty((2, 0), dtype=torch.long)
        distance = torch.cdist(pos, pos)
        mask = ((batch[:, None] == batch[None, :]) & (distance <= 2)) & ~torch.eye(len(pos), dtype=torch.bool)
        standardized = (x - torch.tensor([1, 1])) / torch.tensor([2, 3])
        expected = [standardized]
        for bandwidth in (0.75, 2.):
            gaussian = torch.exp(-distance.square() / (2 * bandwidth ** 2)) * mask
            total = gaussian.sum(1, keepdim=True)
            expected.append(torch.where(total > 0, gaussian @ standardized / total.clamp(min=1e-100), standardized))

        actual = model.cell_columns(x, edges, batch=batch, pos=pos)

        torch.testing.assert_close(actual, torch.cat(expected, dim=1))
        self.assertEqual(model.config(), ("kernel", 2, (0.75, 2.), 2.))
        with self.assertRaisesRegex(AssertionError, "needs the cell coordinates"):
            model.cell_columns(x, edges, batch=batch)

    def test_single_graph_defaults_to_one_batch_and_underflow_uses_own_value(self):
        z = torch.tensor([[1.], [9.]])
        pos = torch.tensor([[0., 0.], [3., 0.]])
        actual = kernel_columns(z, pos, None, [1e-3, 1.], radius=3.)
        torch.testing.assert_close(actual, torch.cat([z, z, z.flip(0)], dim=1))
        with torch.random.fork_rng(devices=[]):
            self.assertEqual(KernelSorbet(1, bandwidths=[2., 4.]).radius, 8.)
        with self.assertRaisesRegex(AssertionError, "bandwidths"):
            KernelSorbet(1, bandwidths=[0.])
