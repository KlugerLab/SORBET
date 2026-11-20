import unittest

import numpy as np

from SORBET.baselines import SubgraphLinear, to_sample
from SORBET.test.baselines._fixtures import chain_graph, signal_graphs


class TestSubgraphLinear(unittest.TestCase):
    def test_subgraphs_pool_center_and_neighbors_in_anchor_order(self):
        sample = to_sample(chain_graph([[1, 4], [3, 2], [8, 10]], 0), None)
        model = SubgraphLinear(n_hops=1, pooling=["mean", "max"])
        np.testing.assert_allclose(model.features(sample, np.array([2, 0])), [[5.5, 6, 8, 10], [2, 3, 3, 4]])

    def test_anchor_draws_cap_at_graph_size_and_use_independent_streams(self):
        sample = to_sample(signal_graphs()[1], None)
        model = SubgraphLinear(n_subgraphs=8, random_state=9)
        a = model.anchors(sample, n_draws=3, stream=0)
        for draw in a.reshape(3, -1):
            self.assertCountEqual(draw, range(sample.n_cells))
        np.testing.assert_array_equal(a, model.anchors(sample, n_draws=3, stream=0))
        self.assertFalse(np.array_equal(a, model.anchors(sample, n_draws=3, stream=1)))

    def test_graph_predictions_average_instances_and_do_not_depend_on_graph_order(self):
        graphs = signal_graphs()
        model = SubgraphLinear(n_hops=1, n_subgraphs=2, train_draws=2, test_draws=3, random_state=4).fit(graphs)

        instances = model.predict_instances(graphs)
        expected = np.array([probs.mean() for _, probs in instances])
        np.testing.assert_allclose(model.predict_proba(graphs), np.column_stack([1 - expected, expected]))
        np.testing.assert_allclose(model.predict_proba(graphs[::-1])[:, 1], expected[::-1])
        np.testing.assert_array_equal(model.predict(graphs), [0, 1, 0, 1])
        for graph, (anchors, probs) in zip(graphs, instances):
            self.assertEqual(len(anchors), 6)
            self.assertEqual(len(probs), len(anchors))
            self.assertTrue(np.all((anchors >= 0) & (anchors < len(graph.vertices))))
            for draw in anchors.reshape(3, 2):
                self.assertEqual(len(set(draw)), 2)
