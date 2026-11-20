import math
import unittest

import torch

from SORBET.learning.models._pooling import group_pool, group_quantile


class TestGroupPooling(unittest.TestCase):
    def test_max_and_mean_pool_interleaved_rows_with_negative_values(self):
        features = torch.tensor([[-5.0, 2.0], [-3.0, 8.0], [-1.0, 4.0]])
        groups = torch.tensor([0, 1, 0])

        pooled = group_pool(features, groups, 2, ["max", "mean"])

        torch.testing.assert_close(pooled, torch.tensor([[-1.0, 4.0, -3.0, 3.0], [-3.0, 8.0, -3.0, 8.0]]))

    def test_blocked_quantiles_interpolate_within_each_group_and_column(self):
        features = torch.tensor([[4.0, 0.0], [9.0, 7.0], [0.0, 8.0], [8.0, 4.0]])
        groups = torch.tensor([0, 1, 0, 0])

        pooled = group_quantile(features, groups, 2, 0.25, column_block=1)

        torch.testing.assert_close(pooled, torch.tensor([[2.0, 2.0], [9.0, 7.0]]))

    def test_sd_and_quantile_pooling_match_population_spread_and_linear_quantile(self):
        features = torch.tensor([[2., 5.], [-3., 1.], [6., 9.]])
        groups = torch.tensor([0, 1, 0])

        pooled = group_pool(features, groups, 2, ["sd", "q25"])

        torch.testing.assert_close(pooled, torch.tensor([[2., 2., 3., 6.], [1e-4, 1e-4, -3., 1.]]))

    def test_log_mean_exp_is_stable_for_large_inputs_and_supports_gradients(self):
        features = torch.tensor([[1000., -1000.], [0., 7.], [1001., -1002.]], dtype=torch.float64, requires_grad=True)
        groups = torch.tensor([0, 1, 0])
        beta = torch.tensor([2., 0.5], dtype=torch.float64)

        pooled = group_pool(features, groups, 2, ["lse"], beta=beta)
        expected = torch.stack([
            (torch.logsumexp(features[[0, 2]] * beta, dim=0) - math.log(2)) / beta, features[1],
        ])
        torch.testing.assert_close(pooled, expected)
        pooled.sum().backward()
        expected_gradient = torch.ones_like(features)
        expected_gradient[[0, 2]] = torch.softmax(features.detach()[[0, 2]] * beta, dim=0)
        torch.testing.assert_close(features.grad, expected_gradient)

    def test_pooling_rejects_unknown_statistics_and_missing_temperature(self):
        x = torch.tensor([[1.]])
        group = torch.tensor([0])
        with self.assertRaisesRegex(AssertionError, "needs beta"):
            group_pool(x, group, 1, ["lse"])
        with self.assertRaisesRegex(ValueError, "Unknown pooling"):
            group_pool(x, group, 1, ["unsupported"])
