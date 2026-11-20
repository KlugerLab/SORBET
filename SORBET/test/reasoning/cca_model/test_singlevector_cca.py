import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr
import torch

from SORBET.reasoning.cca_model._singlevector_cca import SparseCCAComponentModel


class TestSparseCCAComponent(unittest.TestCase):
    def test_gate_clamping_correlation_and_sparsity_penalty(self):
        priors = (np.array([1.5, -0.25]), np.array([0.5, 1.5]))
        model = SparseCCAComponentModel(
            (0.2, 0.3), (np.array([2., 3.]), np.array([2., 1.])), priors, sigma=0.5,
        )
        x = torch.tensor([[3., 2.], [4., 1.]], dtype=torch.float64)
        y = torch.tensor([[1., 0.], [1., 1.]], dtype=torch.float64)

        with patch("torch.normal", side_effect=lambda mean, std: torch.zeros_like(mean)):
            corr, a, b = model(x, y)
        np.testing.assert_allclose(a.detach(), [2, 0])
        np.testing.assert_allclose(b.detach(), [1, 1])
        expected = 11 / (5 * np.sqrt(5))
        self.assertAlmostEqual(corr.item(), expected)
        penalty = 0.2 * ndtr(priors[0] / 0.5).sum() + 0.3 * ndtr(priors[1] / 0.5).sum()
        self.assertAlmostEqual(model.get_loss_function(corr, a, b).item(), penalty - expected)
        for actual, saved in zip((a, b), model.get_canonical_weight_vectors()):
            np.testing.assert_allclose(actual.detach(), saved)

    def test_single_feature_keeps_its_vector_axis(self):
        model = SparseCCAComponentModel((0, 0), (np.array([2.]), np.array([1.])),
                                        (np.ones(1), np.ones(1)), sigma=0.25)
        x = torch.tensor([[1.], [-1.]], dtype=torch.float64)
        with patch("torch.normal", side_effect=lambda mean, std: torch.zeros_like(mean)):
            corr, a, b = model(x, -x)
        self.assertEqual((a.shape, b.shape), ((1,), (1,)))
        self.assertAlmostEqual(corr.item(), -1)
