import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch_geometric.data import Data

from SORBET.baselines import GraphBaseline, GraphSample, Prior, to_sample
from SORBET.baselines._base import (
    adjacency, fit_pipeline, graph_balanced_weights, graph_rng, khop_balls, pool_rows, standardized_logistic,
)
from SORBET.test.baselines._fixtures import chain_graph


class TestGraphSamples(unittest.TestCase):
    def test_omics_graph_accepts_named_and_callable_features_in_vertex_order(self):
        graph = chain_graph([[3, 4], [2, 4], [1, 4]], 1, first_id=90)
        graph.set_node_data(np.array([[30], [20], [10]]), "scaled", ["signal"])

        named = to_sample(graph, "scaled")
        transformed = to_sample(graph, lambda g: g.get_node_data()[1][:, :1] * -1)

        np.testing.assert_array_equal(named.x, [[30], [20], [10]])
        np.testing.assert_array_equal(transformed.x, [[-3], [-2], [-1]])
        np.testing.assert_array_equal(named.edge_index, [[0, 1, 1, 2], [1, 2, 0, 1]])
        np.testing.assert_array_equal(transformed.edge_index, named.edge_index)
        self.assertEqual((named.n_cells, named.label), (3, 1))
        self.assertEqual(named.key, transformed.key)
        self.assertEqual(named.x.dtype, np.float64)
        np.testing.assert_array_equal(graph_rng(4, named).integers(0, 100, 8), graph_rng(4, transformed).integers(0, 100, 8))

    def test_pyg_graph_has_fixed_features_and_uses_stored_label(self):
        graph = Data(x=torch.tensor([[2, 3], [4, 5]]), edge_index=torch.tensor([[0, 1], [1, 0]]), y=torch.tensor([[1]]))

        sample = to_sample(graph, None)

        np.testing.assert_array_equal(sample.x, [[2, 3], [4, 5]])
        np.testing.assert_array_equal(sample.edge_index, [[0, 1], [1, 0]])
        self.assertEqual(sample.label, 1)
        self.assertEqual(to_sample(graph.clone(), None).key, sample.key)
        with self.assertRaisesRegex(AssertionError, "fixed normalization"):
            to_sample(graph, "scaled")
        graph.x = torch.empty((0, 2))
        with self.assertRaisesRegex(AssertionError, "cells x markers"):
            to_sample(graph, None)


class TestNeighborhoodPooling(unittest.TestCase):
    def test_adjacency_collapses_repeated_edges_and_balls_include_the_center(self):
        edges = np.array([[0, 1, 1, 2, 1, 0], [1, 0, 2, 1, 1, 1]])
        sample = GraphSample(np.array([[1], [3], [5], [9]]), edges, label=0, key=7)
        adj = adjacency(sample)
        np.testing.assert_array_equal(adj.toarray(), [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
        np.testing.assert_array_equal(khop_balls(sample, np.array([2, 3, 2]), 0).toarray(), np.eye(4)[[2, 3, 2]])
        np.testing.assert_array_equal(
            khop_balls(sample, np.array([2, 3, 2]), 2, adj).toarray(),
            [[1, 1, 1, 0], [0, 0, 0, 1], [1, 1, 1, 0]],
        )

    def test_row_pooling_keeps_statistic_and_center_order(self):
        sample = to_sample(chain_graph([[1, 8], [3, 4], [5, 0]], 0), None)
        balls = khop_balls(sample, np.array([2, 0]), 1)
        pooled = pool_rows(sample.x, balls, ["max", "mean", "sd", "q10", "q50", "q90"])

        np.testing.assert_allclose(pooled, [
            [5, 4, 4, 2, 1, 2, 3.2, 0.4, 4, 2, 4.8, 3.6],
            [3, 8, 2, 6, 1, 2, 1.2, 4.4, 2, 6, 2.8, 7.6],
        ])


class TestEstimatorContract(unittest.TestCase):
    def test_weights_equalize_graph_totals_and_reach_final_estimator(self):
        x = np.array([[0], [1], [2], [6], [7]], dtype=float)
        y = np.array([0, 0, 0, 1, 1])
        groups = np.array(["a", "a", "a", "b", "b"])
        weights = graph_balanced_weights(groups)
        np.testing.assert_allclose(weights, [5 / 6] * 3 + [5 / 4] * 2)
        scaled = StandardScaler().fit_transform(x)
        for sample_weight in (None, weights):
            with self.subTest(weighted=sample_weight is not None):
                model = fit_pipeline(standardized_logistic(0.5), x, y, sample_weight)
                expected = LogisticRegression(C=0.5).fit(scaled, y, sample_weight=sample_weight)
                np.testing.assert_allclose(model.predict_proba(x), expected.predict_proba(scaled))

    def test_explicit_labels_override_graph_labels_and_predictions_use_class_order(self):
        graphs = [chain_graph([[1, 4], [2, 4]], 0), chain_graph([[3, 4], [4, 4]], 0)]
        model = Prior()
        self.assertIs(model.fit(graphs, y=[0, 1]), model)
        np.testing.assert_array_equal(model.classes_, [0, 1])
        np.testing.assert_allclose(model.predict_proba(graphs), [[0.5, 0.5], [0.5, 0.5]])
        np.testing.assert_array_equal(model.predict(graphs), [1, 1])
        with self.assertRaisesRegex(AssertionError, "Binary labels"):
            model.fit(graphs, y=[0, 2])

    def test_base_requires_fitting_and_prediction_implementations(self):
        with self.assertRaises(NotImplementedError):
            GraphBaseline().fit_samples([])
        with self.assertRaises(NotImplementedError):
            GraphBaseline().predict_proba_samples([])
