import unittest

import numpy as np

from SORBET.baselines import Prior, Pseudobulk, ShuffledCells, SubgraphLinear, to_sample
from SORBET.test.baselines._fixtures import signal_graphs


class TestBaselineControls(unittest.TestCase):
    def test_prior_uses_training_prevalence_on_graphs_of_any_label(self):
        graphs = signal_graphs()
        model = Prior().fit(graphs[:3])
        np.testing.assert_allclose(model.predict_proba(graphs[::-1]), np.tile([2 / 3, 1 / 3], (4, 1)))

    def test_shuffling_is_per_graph_and_keeps_edges_labels_and_feature_rows(self):
        graphs = signal_graphs()
        samples = [to_sample(graph, None) for graph in graphs]
        baseline = SubgraphLinear(n_hops=1, n_subgraphs=2, test_draws=2)
        wrapper = ShuffledCells(baseline, shuffle_seed=6)
        wrapper.fit(graphs)

        shuffled = wrapper._shuffle(samples)
        reordered = wrapper._shuffle(samples[::-1])[::-1]
        for original, actual, repeated in zip(samples, shuffled, reordered):
            self.assertCountEqual(actual.x.tolist(), original.x.tolist())
            np.testing.assert_array_equal(actual.x, repeated.x)
            np.testing.assert_array_equal(actual.edge_index, original.edge_index)
            self.assertEqual((actual.key, actual.label), (original.key, original.label))
        self.assertTrue(any(not np.array_equal(a.x, b.x) for a, b in zip(samples, shuffled)))
        self.assertIsNot(wrapper.baseline_, baseline)
        self.assertFalse(hasattr(baseline, "model_"))

        reference = SubgraphLinear(n_hops=1, n_subgraphs=2, test_draws=2).fit_samples(shuffled)
        np.testing.assert_allclose(wrapper.predict_proba(graphs), reference.predict_proba_samples(shuffled))
        for (anchors, probs), (expected_anchors, expected_probs) in zip(
            wrapper.predict_instances_samples(samples), reference.predict_instances_samples(shuffled),
        ):
            np.testing.assert_array_equal(anchors, expected_anchors)
            np.testing.assert_allclose(probs, expected_probs)

    def test_wrapper_uses_underlying_normalization_and_exposes_instance_support_only_when_available(self):
        graphs = signal_graphs()
        baseline = Pseudobulk(normalization_key=lambda graph: graph.get_node_data()[1] + 2)
        wrapper = ShuffledCells(baseline)
        self.assertIs(wrapper.normalization_key, baseline.normalization_key)
        wrapper.fit(graphs)
        np.testing.assert_allclose(wrapper.predict_proba(graphs), baseline.fit(graphs).predict_proba(graphs))
        with self.assertRaisesRegex(AttributeError, "no instance predictions"):
            _ = wrapper.predict_instances_samples
