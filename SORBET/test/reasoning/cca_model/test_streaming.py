from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
import torch

from SORBET.reasoning.cca_model import (
    CCASufficientStatistics, StreamingL0SparseCCA, kfold_cv_from_statistics, select_regularization,
    structure_correlations,
)
from SORBET.reasoning.cca_model.streaming import CovarianceSparseCCAComponentModel


CPU = torch.device("cpu")


class TestCovarianceComponent(unittest.TestCase):
    def test_orthogonality_penalty_uses_normalized_variates(self):
        covariance = torch.diag(torch.tensor([4., 9.], dtype=torch.float64))
        previous = (np.array([[2., 0.]]), np.array([[0., -3.]]))
        model = CovarianceSparseCCAComponentModel(
            (0, 0), (np.array([1., 0.]), np.array([0., 1.])), (np.ones(2), np.ones(2)), 0.25,
            covariance, covariance, previous=previous, dtype=torch.float64,
        )
        cross = torch.tensor([[0., 3.], [0., 0.]], dtype=torch.float64)

        with patch.object(model, "sample_bernoulli", return_value=(torch.ones(2), torch.ones(2))):
            corr, a, b = model(covariance, covariance, cross)
        self.assertAlmostEqual(corr.item(), 0.5)
        self.assertAlmostEqual(model.get_loss_function(corr, a, b).item(), 1.5)


class TestStreamingCCA(unittest.TestCase):
    def make_model(self, dims=(2, 2), **options):
        config = dict(C=1, lambdas=(0, 0), ds=dims, display=False, dev=CPU,
                      max_iters=3, steps_per_epoch=2, learning_rate=0)
        return StreamingL0SparseCCA(**{**config, **options})

    def test_two_components_match_dense_variate_correlations(self):
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        y = np.column_stack([x[:, 0], x[:, 1] + x[:, 0] * x[:, 1]])
        stats = CCASufficientStatistics.from_arrays(x, y)
        model = self.make_model(C=2, priors=(np.ones(2), np.ones(2)))

        with self.assertRaisesRegex(ValueError, "prior to fitting"):
            model.correlation(stats)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            model.fit_statistics(stats)

        xt, yt = model.transform(x, y)
        np.testing.assert_allclose(model.correlation(stats), [1, 1 / np.sqrt(2)])
        np.testing.assert_allclose(
            model.correlation(stats), [np.corrcoef(xt[:, i], yt[:, i])[0, 1] for i in range(2)],
        )
        np.testing.assert_allclose(model.component_correlations, [1, 1 / np.sqrt(2)])
        np.testing.assert_allclose(np.corrcoef(xt.T), np.eye(2), atol=1e-12)
        self.assertEqual(set(model.losses), {0, 1})

    def test_second_fit_on_the_same_object_replaces_the_first(self):
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        y = np.column_stack([x[:, 0], x[:, 1] + x[:, 0] * x[:, 1]])
        stats = CCASufficientStatistics.from_arrays(x, y)
        model = self.make_model(C=2, priors=(np.ones(2), np.ones(2)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            model.fit_statistics(stats)
            first = (model.canonical_weight_vectors[0].copy(), list(model.component_correlations))
            torch.manual_seed(5)
            model.fit_statistics(stats)

        self.assertEqual(model.canonical_weight_vectors[0].shape, (2, 2))
        np.testing.assert_allclose(model.canonical_weight_vectors[0], first[0])
        np.testing.assert_allclose(model.component_correlations, first[1])
        self.assertEqual(set(model.losses), {0, 1})
        # A refit that finds nothing leaves no component from the earlier fit.
        with torch.random.fork_rng(devices=[]):
            model.fit_statistics(CCASufficientStatistics.empty(2, 2))
        self.assertIsNone(model.canonical_weight_vectors)
        self.assertEqual((model.component_correlations, model.losses), ([], {}))

    def test_fit_supports_a_single_feature_and_stops_at_tolerance(self):
        x = np.array([[-2.], [0.], [2.]])
        stats = CCASufficientStatistics.from_arrays(x, -3 * x)
        model = self.make_model((1, 1), C=2, tol=1e-6, priors=(np.ones(1), np.ones(1)))

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            model.fit_statistics(stats)

        np.testing.assert_allclose(model.correlation(stats), [1])
        self.assertEqual(model.canonical_weight_vectors[0].shape, (1, 1))
        self.assertEqual(len(model.losses[0]), 2)

    def test_fit_without_a_gate_clamp_gives_the_same_single_feature_solution(self):
        x = np.array([[-2.], [0.], [2.]])
        stats = CCASufficientStatistics.from_arrays(x, -3 * x)
        for mu_max in (None, 1.0):
            with self.subTest(mu_max=mu_max):
                model = self.make_model((1, 1), tol=1e-6, priors=(np.ones(1), np.ones(1)), mu_max=mu_max, learning_rate=1e-2)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(8)
                    model.fit_statistics(stats)
                np.testing.assert_allclose(model.correlation(stats), [1])

    def test_fit_rejects_nan_loss_and_leaves_no_component_on_empty_variance(self):
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        stats = CCASufficientStatistics.from_arrays(x, x)
        bad = self.make_model(priors=(np.full(2, np.nan), np.ones(2)))
        above_perfect = self.make_model(correlation_threshold=1.1)
        empty = self.make_model()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            with self.assertRaisesRegex(ValueError, "Invalid hyperparameter"):
                bad.fit_statistics(stats)
            above_perfect.fit_statistics(stats)
            empty.fit_statistics(CCASufficientStatistics.empty(2, 2))
        self.assertIsNone(above_perfect.canonical_weight_vectors)
        self.assertIsNone(empty.canonical_weight_vectors)

    def test_sparse_svd_prior_is_positive_for_dominant_marker(self):
        model = self.make_model((3, 3), r=0.25)
        for prior in model._estimate_priors(np.diag([3.0, 0.2, 0.1])):
            np.testing.assert_allclose(prior, [1.5, 0.5, 0.5])

    def test_structure_coefficients_equal_correlations_with_direct_projections(self):
        x = np.array([[1., 2.], [4., 5.], [2., -1.], [7., 0.]])
        y = x[:, ::-1]
        weights = (np.array([[2., -1.]]), np.array([[0., 1.]]))
        stats = CCASufficientStatistics.from_arrays(x, y)
        actual = structure_correlations(weights, stats)

        for matrix, vector, side in zip((x, y), weights, actual):
            expected = np.corrcoef(np.column_stack((matrix, matrix @ vector.T)).T)[-1, :2]
            np.testing.assert_allclose(side, expected[None, :])


class TestAgainstExactCCA(unittest.TestCase):
    """Without a sparsity penalty and with open gates, the fit is ordinary CCA."""

    @staticmethod
    def data(n=400, mix=True):
        """Paired data with three shared factors. mix rotates the columns, which makes them strongly collinear."""
        rng = np.random.default_rng(3)
        z = rng.normal(size=(n, 3))  # three shared factors of decreasing strength
        noise = lambda scale: scale * rng.normal(size=n)
        x = np.column_stack([z[:, 0] + noise(0.6), z[:, 1] + noise(1.0), z[:, 2] + noise(2.5), noise(1), noise(1)])
        y = np.column_stack([z[:, 0] + noise(0.6), z[:, 1] + noise(1.0), z[:, 2] + noise(2.5), noise(1)])
        mix_x, mix_y = rng.normal(size=(5, 5)), rng.normal(size=(4, 4))
        return (x @ mix_x, y @ mix_y) if mix else (x, y)

    @staticmethod
    def exact_correlations(x, y):
        """Canonical correlations as the singular values of Qx^T Qy (orthonormal bases of the centered data)."""
        qx, _ = np.linalg.qr(x - x.mean(0))
        qy, _ = np.linalg.qr(y - y.mean(0))
        return np.linalg.svd(qx.T @ qy, compute_uv=False)

    @staticmethod
    def column_correlations(a, b, covariances):
        cxx, cyy, cxy = covariances
        return [a[:, k] @ cxy @ b[:, k] / np.sqrt((a[:, k] @ cxx @ a[:, k]) * (b[:, k] @ cyy @ b[:, k]))
                for k in range(a.shape[1])]

    def model(self, dims=(5, 4), **options):
        config = dict(C=4, lambdas=(0, 0), ds=dims, display=False, dev=CPU, max_iters=20, steps_per_epoch=25,
                      priors=(np.ones(dims[0]), np.ones(dims[1])))
        return StreamingL0SparseCCA(**{**config, **options})

    def test_initialization_gives_all_canonical_correlations_in_order(self):
        x, y = self.data()
        covariances = CCASufficientStatistics.from_arrays(x, y).covariances(center=True)
        a, b = self.model()._cca_initialization(*covariances)

        self.assertEqual((a.shape, b.shape), ((5, 4), (4, 4)))
        np.testing.assert_allclose(np.linalg.norm(a, axis=0), 1)
        np.testing.assert_allclose(np.linalg.norm(b, axis=0), 1)
        np.testing.assert_allclose(self.column_correlations(a, b, covariances), self.exact_correlations(x, y),
                                   atol=1e-6)
        np.testing.assert_allclose(a.T @ covariances[2] @ b, np.diag(np.diag(a.T @ covariances[2] @ b)), atol=1e-6)

    def test_ridge_makes_collinear_inputs_solvable_without_changing_the_correlations(self):
        x, y = self.data()
        doubled = np.column_stack([x, x[:, 0]])
        covariances = CCASufficientStatistics.from_arrays(doubled, y).covariances(center=True)
        model = self.model((6, 4))

        a, b = model._cca_initialization(*covariances)
        np.testing.assert_allclose(self.column_correlations(a, b, covariances), self.exact_correlations(x, y),
                                   atol=1e-5)
        # without the ridge Cxx is singular; whether Cholesky raises on it depends on rounding (it does on some
        # LAPACK builds, not others), so check the singularity itself
        self.assertEqual(np.linalg.matrix_rank(covariances[0]), 5)

    def test_fit_with_near_deterministic_gates_matches_exact_cca(self):
        x, y = self.data()
        stats = CCASufficientStatistics.from_arrays(x, y)
        model = self.model(sigma=1e-3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model.fit_statistics(stats)

        exact = self.exact_correlations(x, y)
        np.testing.assert_allclose(model.component_correlations, exact, atol=1e-3)
        np.testing.assert_allclose(model.correlation(stats), exact, atol=1e-3)
        xt, yt = model.transform(x, y)
        np.testing.assert_allclose(np.corrcoef(xt.T), np.eye(4), atol=0.02)       # deflation: uncorrelated variates
        np.testing.assert_allclose(np.corrcoef(xt.T, yt.T)[:4, 4:], np.diag(exact), atol=0.02)

    def fitted_correlations(self, x, y, **options):
        stats = CCASufficientStatistics.from_arrays(x, y)
        model = self.model(C=2, **options)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model.fit_statistics(stats)
        return model.correlation(stats)

    def test_default_gate_noise_matches_exact_cca_on_well_conditioned_inputs(self):
        x, y = self.data(mix=False)
        np.testing.assert_allclose(self.fitted_correlations(x, y), self.exact_correlations(x, y)[:2], atol=1e-3)

    def test_gate_noise_regularizes_collinear_inputs_and_vanishes_with_sigma(self):
        # The mixed columns are strongly collinear (correlation matrix condition number above 1000). Exact CCA
        # then needs large cancelling weights, which the noise on the gates penalizes even at zero penalty.
        x, y = self.data()
        exact = self.exact_correlations(x, y)[:2]
        default = self.fitted_correlations(x, y)
        small_noise = self.fitted_correlations(x, y, sigma=0.01)

        self.assertGreater(np.linalg.cond(np.corrcoef(x.T)), 1000)
        self.assertTrue(np.all(default < exact - 0.05))        # exact CCA is the upper bound, not reached
        self.assertTrue(np.all(default < small_noise))
        np.testing.assert_allclose(small_noise, exact, atol=5e-3)

    def test_priors_threshold_the_cross_covariance_and_its_singular_vectors(self):
        # r = 0.75: entries below the 75th percentile of Cxy (0.57 here) are zeroed, which leaves the top-left
        # 2 x 2 block, 6 * outer([0.6, 0.8], [0.8, 0.6]). Its leading pair is (0.6, 0.8, 0, 0), (0.8, 0.6, 0, 0).
        # Entries of each vector below its own 75th percentile (0.65) are then zeroed, and 0.5 is added.
        cxy = np.full((4, 4), 0.01)
        cxy[:2, :2] = 6 * np.outer([0.6, 0.8], [0.8, 0.6])
        cxy[2:, 2:] = 0.02
        cxy[0, 2:] = cxy[1, 2:] = 0.03
        cxy[2:, :2] = 0.04
        model = self.model((4, 4), r=0.75, priors=None)
        u, v = model._estimate_priors(cxy)

        np.testing.assert_allclose(u, [0.5, 1.3, 0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(v, [1.3, 0.5, 0.5, 0.5], atol=1e-6)


class TestCCACrossValidation(unittest.TestCase):
    def test_cv_records_held_out_correlations_and_omits_invalid_pairs(self):
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        folds = [CCASufficientStatistics.from_arrays(x, x), CCASufficientStatistics.from_arrays(x, -x)]
        params = dict(dev=CPU, max_iters=1, steps_per_epoch=1, learning_rate=0)
        with torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()) as log:
            torch.manual_seed(4)
            result = kfold_cv_from_statistics(folds, [0], priors=(np.ones(2), np.ones(2)), **params)
            empty = CCASufficientStatistics.empty(2, 2)
            self.assertEqual(kfold_cv_from_statistics([folds[0], empty], [0], **params), {})
            self.assertEqual(kfold_cv_from_statistics(folds, [0], priors=(np.full(2, np.nan), np.ones(2)), **params), {})
        self.assertIn("invalid on a fold", log.getvalue())
        self.assertEqual(set(result), {(0, 0)})
        entry = result[(0, 0)]
        np.testing.assert_allclose(entry["corr"], [[-1], [-1]])
        self.assertEqual(entry["a"].shape, (2, 1, 2))
        self.assertEqual(entry["b"].shape, (2, 1, 2))
        np.testing.assert_array_equal(entry["nnz"], [2, 2])
        with self.assertRaisesRegex(ValueError, "at least two folds"):
            kfold_cv_from_statistics(folds[:1], [0], **params)

    def test_one_standard_error_rule_prefers_larger_penalty_within_the_band(self):
        results = {
            (0, 0): {"corr": np.array([[0.8], [1.0]])},
            (1, 0): {"corr": np.array([[0.84], [0.84]])},
            (1, 2): {"corr": np.array([[0.82], [0.82]])},
            (2, 0): {"corr": np.array([[0.75], [0.75]])},
        }
        self.assertEqual(select_regularization(results, "max"), (0, 0))
        self.assertEqual(select_regularization(results), (1, 2))
