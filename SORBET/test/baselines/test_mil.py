import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from SORBET.baselines import AttentionMIL, CellMIL, to_sample
from SORBET.test.baselines._fixtures import chain_graph, signal_graphs


class TestCellMIL(unittest.TestCase):
    def test_sampled_weighted_fit_and_prediction_match_reference_cell_model(self):
        graphs = signal_graphs()
        samples = [to_sample(graph, None) for graph in graphs]
        labels = [s.label for s in samples]
        model = CellMIL(max_cells_per_graph=4, C=1, random_state=8).fit(graphs)
        training_rows = [
            s.x if s.n_cells <= 4 else s.x[np.random.default_rng([8, s.key, 0]).choice(s.n_cells, 4, replace=False)]
            for s in samples
        ]
        sizes = [len(rows) for rows in training_rows]
        rows = np.vstack(training_rows)
        scaler = StandardScaler().fit(rows)
        expected = LogisticRegression(C=1).fit(
            scaler.transform(rows), np.repeat(labels, sizes),
            sample_weight=np.repeat(np.sum(sizes) / (len(sizes) * np.asarray(sizes)), sizes),
        )

        graph_probs = model.predict_proba(graphs)
        expected_prob = [expected.predict_proba(scaler.transform(s.x))[:, 1].mean() for s in samples]
        np.testing.assert_allclose(graph_probs, np.column_stack([1 - np.asarray(expected_prob), expected_prob]))
        np.testing.assert_array_equal(model.predict(graphs), labels)

    def test_no_cap_uses_all_cells_in_feature_scaling(self):
        graphs = signal_graphs()
        model = CellMIL(max_cells_per_graph=None).fit(graphs)
        expected = np.vstack([graph.get_node_data()[1] for graph in graphs]).mean(0)
        np.testing.assert_allclose(model.model_.steps[0][1].mean_, expected)


class TestAttentionMIL(unittest.TestCase):
    def test_training_caps_bags_but_predicts_on_all_cells_with_normalized_attention(self):
        graphs = signal_graphs()
        model = AttentionMIL(hidden=4, attention_dim=3, dropout=0.1, n_epochs=2, max_cells=4, random_state=3)
        visits = []
        create_network = model._network

        def record_network(in_channels):
            network = create_network(in_channels)
            network.register_forward_pre_hook(
                lambda module, args: visits.append((module.training, torch.is_grad_enabled(), len(args[0]))),
            )
            return network

        with torch.random.fork_rng(devices=[]), patch.object(model, "_network", side_effect=record_network):
            model.fit(graphs)

        self.assertCountEqual(visits, [(True, True, n) for n in [3, 4, 4, 4]] * 2)
        self.assertFalse(model.network_.training)
        observed = np.vstack([graph.get_node_data()[1] for graph in graphs])
        np.testing.assert_allclose(model.mean_, observed.mean(0))
        np.testing.assert_allclose(model.scale_, [observed[:, 0].std(), 1])

        visits.clear()
        graph_probs = model.predict_proba(graphs)
        attention = model.attention(graphs)
        self.assertEqual(visits, [(False, False, len(graph.vertices)) for graph in graphs] * 2)
        for weights, graph, probability in zip(attention, graphs, graph_probs[:, 1]):
            self.assertEqual(len(weights), len(graph.vertices))
            self.assertTrue(np.all(weights > 0))
            np.testing.assert_allclose(weights.sum(), 1, atol=1e-7)
            x = torch.tensor((graph.get_node_data()[1] - model.mean_) / model.scale_, dtype=torch.float32)
            with torch.no_grad():
                pooled = torch.from_numpy(weights) @ model.network_.embed(x)
                expected = expit(model.network_.classifier(pooled).item())
            self.assertAlmostEqual(probability, expected, places=6)
        np.testing.assert_allclose(graph_probs.sum(1), 1)

        graph = graphs[1]
        reversed_cells = chain_graph(graph.get_node_data()[1][::-1], graph.graph_label[0])
        np.testing.assert_allclose(model.predict_proba([reversed_cells]), graph_probs[[1]], atol=1e-7)
        np.testing.assert_allclose(model.attention([reversed_cells])[0], attention[1][::-1], atol=1e-7)
