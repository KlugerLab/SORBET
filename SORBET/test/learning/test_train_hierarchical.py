from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import torch

from SORBET.learning.models import SGCSorbet
from SORBET.learning.train_hierarchical import predict_hierarchical, train_hierarchical_model
from SORBET.test.learning._training_fixture import CPU, training_graphs


class TestHierarchicalTraining(unittest.TestCase):
    def test_callback_runs_in_eval_mode_and_can_stop_training(self):
        data = training_graphs()
        keys = list(data.graphs)[:3]
        observed = []

        def callback(epoch, model):
            self.assertFalse(model.training)
            observed.append(epoch)
            return epoch == 2

        with torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()) as log:
            model, losses = train_hierarchical_model(
                SGCSorbet, {"in_channel": 2, "stats": ["mean"], "random_seed": 7},
                data, keys, epochs=4, batch_size=2, device=CPU, callback=callback, print_step=1,
            )

        self.assertEqual(observed, [1, 2])
        self.assertFalse(model.training)
        self.assertEqual(len(losses), 2)
        self.assertTrue(np.isfinite(losses).all())
        self.assertIn("Epoch 2: loss", log.getvalue())
        self.assertNotIn("Epoch 3", log.getvalue())

    def test_prediction_averages_graph_scores_and_keeps_patch_metadata_in_order(self):
        data = training_graphs()
        keys = ["g3.pt", "g0.pt"]
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(2, hops=0, stats=["mean"], random_seed=4).eval()

        ids, labels, scores, patch_ids, patch_labels, patch_scores, weights = predict_hierarchical(
            model, data, keys, test_draws=2, batch_size=1, device=CPU,
        )

        self.assertEqual(ids, keys)
        self.assertEqual(labels, [1, 0])
        expected_ids, expected_labels, expected_scores, expected_weights = [], [], [], []
        per_graph = {key: [] for key in keys}
        with torch.no_grad():
            for draw in range(2):
                for key in keys:
                    sample = data.get(key, draw)
                    out = model.forward_full(
                        sample.x, sample.edge_index, torch.zeros(sample.num_nodes, dtype=torch.long),
                        **sample.hierarchy_kwargs(),
                    )
                    per_graph[key].append(model.graph_probabilities(out).item())
                    expected_ids.extend((key, f"d{draw}p{j}") for j in range(sample.num_nodes_1))
                    expected_labels.extend([data.label(key)] * sample.num_nodes_1)
                    expected_scores.extend(out["instance"].sigmoid().tolist())
                    expected_weights.extend(out["attention"].tolist())
        np.testing.assert_allclose(scores, [np.mean(per_graph[key]) for key in keys])
        self.assertEqual(patch_ids, expected_ids)
        self.assertEqual(patch_labels, expected_labels)
        np.testing.assert_allclose(patch_scores, expected_scores)
        np.testing.assert_allclose(weights, expected_weights)
        with self.assertRaisesRegex(AssertionError, "bank of 2"):
            predict_hierarchical(model, data, keys, test_draws=3, device=CPU)
