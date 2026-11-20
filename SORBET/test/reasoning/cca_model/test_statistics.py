from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from SORBET.reasoning.cca_model import (
    CCASufficientStatistics, combine_statistics, load_statistics, merge_statistics, pool_within, save_statistics,
)


class TestCCAStatistics(unittest.TestCase):
    def assert_statistics_equal(self, actual, expected):
        self.assertEqual(actual.n, expected.n)
        for name in ("mean_x", "mean_y", "Mxx", "Myy", "Mxy"):
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), atol=1e-12)

    def test_sparse_pair_weights_equal_explicitly_repeated_observations(self):
        x = np.array([[1, 3], [7, -1], [0, 0]])
        y = np.array([[4], [-2]])
        weights = csr_matrix([[2, 1, 0], [0, 0, 1]])
        stats = CCASufficientStatistics.from_pairs(x, y, weights)
        paired_x, paired_y = x[[0, 0, 1, 2]], y[[0, 0, 0, 1]]
        joint = np.column_stack([paired_x, paired_y])
        self.assertEqual(stats.n, 4)
        np.testing.assert_allclose(stats.mean_x, paired_x.mean(0))
        np.testing.assert_allclose(stats.mean_y, paired_y.mean(0))
        for center, expected in [(True, np.cov(joint.T)), (False, joint.T @ joint / 3)]:
            xx, yy, xy = stats.covariances(center)
            np.testing.assert_allclose(np.block([[xx, xy], [xy.T, yy]]), expected)
        self.assert_statistics_equal(
            stats.select_x([False, True]),
            CCASufficientStatistics.from_arrays(paired_x[:, [1]], paired_y),
        )

    def test_merging_and_pooling_differ_only_by_between_group_variation(self):
        x = np.array([[0, 1], [2, 3], [10, 1], [12, 3]])
        y = np.array([[0], [2], [20], [22]])
        a = CCASufficientStatistics.from_arrays(x[:2], y[:2])
        b = CCASufficientStatistics.from_arrays(x[2:], y[2:])
        empty = CCASufficientStatistics.from_pairs(x, y, csr_matrix((4, 4)))
        self.assert_statistics_equal(empty, CCASufficientStatistics.empty(2, 1))
        global_stats = combine_statistics([empty, a, b, empty], "global")
        self.assert_statistics_equal(global_stats, CCASufficientStatistics.from_arrays(x, y))
        self.assert_statistics_equal(merge_statistics([a]), a)

        within = combine_statistics([a, empty, b])
        np.testing.assert_allclose(within.covariances()[2], [[4 / 3], [4 / 3]])
        self.assert_statistics_equal(pool_within([pool_within([a, empty]), b]), within)
        self.assert_statistics_equal(pool_within([empty, empty]), empty)
        with self.assertRaisesRegex(ValueError, "use graph or global"):
            combine_statistics([a], "unsupported")

    def test_statistics_round_trip_preserves_fold_order_and_metadata(self):
        a = CCASufficientStatistics.from_arrays(np.array([[0], [4]]), np.array([[1], [2]]))
        b = CCASufficientStatistics.empty(1, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "folds.npz"
            save_statistics([a, b], path, markers=["gene"], count=2)
            loaded, metadata = load_statistics(path)

        self.assertEqual(len(loaded), 2)
        for restored, expected in zip(loaded, [a, b]):
            self.assert_statistics_equal(restored, expected)
        self.assertCountEqual(metadata, ["markers", "count"])
        np.testing.assert_array_equal(metadata["markers"], ["gene"])
        self.assertEqual(metadata["count"].item(), 2)
