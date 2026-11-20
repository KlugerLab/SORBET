import unittest

import numpy as np

from SORBET.baselines import CellularNeighborhoods, ClusterComposition, to_sample
from SORBET.test.baselines._fixtures import chain_graph, signal_graphs


class TestClusterComposition(unittest.TestCase):
    def test_cell_cap_is_per_graph_and_cluster_fractions_ignore_cell_order(self):
        graphs = signal_graphs()
        model = ClusterComposition(n_clusters=2, cells_per_graph=3, random_state=4).fit(graphs)
        samples = [to_sample(graph, None) for graph in graphs]
        expected_fit = np.vstack([
            sample.x if sample.n_cells <= 3 else sample.x[
                np.random.default_rng([4, sample.key, 2]).choice(sample.n_cells, size=3, replace=False)
            ]
            for sample in samples
        ])

        np.testing.assert_allclose(model.clusters_.mean_, expected_fit.mean(0))
        np.testing.assert_allclose(model.clusters_.scale_, [expected_fit[:, 0].std(), 1])
        low_cluster = model.clusters_.predict(np.array([[1, 4]]))[0]
        high_cluster = 1 - low_cluster
        np.testing.assert_array_equal(model.features(samples), np.eye(2)[[low_cluster, high_cluster] * 2])
        np.testing.assert_array_equal(model.predict(graphs), [0, 1, 0, 1])

        permuted = chain_graph(samples[1].x[::-1], 0)
        np.testing.assert_allclose(model.predict_proba([permuted]), model.predict_proba([graphs[1]]))

    def test_profiles_use_graph_means_and_training_centroids_for_missing_clusters(self):
        model = ClusterComposition(n_clusters=2, profiles=True).fit(signal_graphs())
        graph = chain_graph([[2, 5], [3, 7]], 0)
        sample = to_sample(graph, None)
        low = model.clusters_.predict(np.array([[1, 4]]))[0]
        centers = model.clusters_.kmeans_.cluster_centers_.copy()
        expected = centers.copy()
        expected[low] = (np.array([2.5, 6]) - model.clusters_.mean_) / model.clusters_.scale_

        fractions_and_profiles = model.features([sample])[0]

        np.testing.assert_array_equal(fractions_and_profiles[:2], np.eye(2)[low])
        np.testing.assert_allclose(fractions_and_profiles[2:].reshape(2, 2), expected)
        np.testing.assert_array_equal(model.clusters_.kmeans_.cluster_centers_, centers)


class TestCellularNeighborhoods(unittest.TestCase):
    def test_window_fractions_include_center_and_follow_graph_edges(self):
        graphs = signal_graphs()
        model = CellularNeighborhoods(n_cell_clusters=2, n_neighborhoods=2, window_hops=1).fit(graphs)
        sample = to_sample(chain_graph([[1, 4], [1, 4], [8, 4], [8, 4]], 0), None)
        low_cluster = model.clusters_.predict(np.array([[1, 4]]))[0]
        windows = model.windows(sample)

        np.testing.assert_allclose(windows[:, low_cluster], [1, 2 / 3, 1 / 3, 0])
        np.testing.assert_allclose(windows.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(graphs), [0, 1, 0, 1])

    def test_window_clusters_can_distinguish_arrangements_with_same_composition(self):
        ordered = chain_graph([[1, 4], [1, 4], [8, 4], [8, 4]], 0)
        alternating = chain_graph([[1, 4], [8, 4], [1, 4], [8, 4]], 1)
        # The five distinct window compositions each get their own centroid.
        model = CellularNeighborhoods(n_cell_clusters=2, n_neighborhoods=5, C=1).fit([ordered, alternating])
        features = model.features([to_sample(ordered, None), to_sample(alternating, None)])

        np.testing.assert_allclose(features.sum(axis=1), [1, 1])
        self.assertFalse(np.array_equal(features[0], features[1]))
        np.testing.assert_array_equal(model.predict([ordered, alternating]), [0, 1])
