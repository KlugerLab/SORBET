import unittest
from unittest.mock import patch

import torch

from SORBET.learning.models import KernelSorbetFast, SGCSorbetFast, SGCStatisticsCache
from SORBET.test.learning._training_fixture import CPU, training_graphs


class TestStatisticsCache(unittest.TestCase):
    def test_kernel_cache_reuses_cell_embeddings_and_stores_each_seed_and_draw(self):
        dataset = training_graphs()
        dataset.with_positions = True
        with torch.random.fork_rng(devices=[]):
            model = KernelSorbetFast(2, bandwidths=[1., 3.], stats=["mean", "max"], random_seed=3).eval()
        cache = SGCStatisticsCache(dataset, CPU, store=CPU)
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.nbytes(), 0)
        key = "g0.pt"

        with patch.object(model, "cell_columns", wraps=model.cell_columns) as columns:
            first = cache.entry(model, key, 0)
            self.assertIs(cache.entry(model, key, 0), first)
            second = cache.entry(model, key, 1)
            dataset.seed = 1
            other_seed = cache.entry(model, key, 0)
            self.assertEqual(columns.call_count, 1)

        self.assertEqual(len(cache), 3)
        tensor_bytes = sum(t.numel() * t.element_size() for entry in (first, second, other_seed) for t in entry)
        cell_bytes = dataset.graphs[key].num_nodes * model.F * dataset.graphs[key].x.element_size()
        self.assertEqual(cache.nbytes(), tensor_bytes + cell_bytes)

        indices = [0, 1]
        keys = ["g0.pt", "g1.pt"]
        batch = dataset.batch(keys, indices, CPU)
        for ablated in (False, True):
            with self.subTest(ablated=ablated):
                expected = model.forward_full(batch.x, batch.edge_index, batch.batch,
                                              ablate=ablated, **batch.hierarchy_kwargs())
                torch.testing.assert_close(model.forward_cached(cache, keys, indices, ablate=ablated), expected)

    def test_label_updates_keep_cached_statistics_and_apply_to_new_draws(self):
        dataset = training_graphs()
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbetFast(2, hops=1, stats=["mean"])
        cache = SGCStatisticsCache(dataset, CPU)
        a, b = "g0.pt", "g1.pt"
        stats, mass, label = cache.entry(model, a, 0)
        untouched = cache.entry(model, b, 0)
        self.assertEqual(label.item(), 0)

        dataset.set_labels({a: 1})
        cache.set_labels({a: 1})

        updated_stats, updated_mass, updated_label = cache.entry(model, a, 0)
        self.assertIs(updated_stats, stats)
        self.assertIs(updated_mass, mass)
        self.assertEqual(updated_label.item(), 1)
        self.assertIs(cache.entry(model, b, 0), untouched)
        self.assertEqual(cache.entry(model, a, 1)[2].item(), 1)

    def test_cache_signature_rejects_changes_to_features_but_accepts_head_only_changes(self):
        dataset = training_graphs()
        cache = SGCStatisticsCache(dataset, CPU)
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbetFast(2, hops=1, stats=["mean"])
            cache.entry(model, "g0.pt", 0)
            different_head = SGCSorbetFast(2, hops=1, stats=["mean"], readout="mean")
            cache.check(different_head)
            for options in [
                {"hops": 2}, {"stats": ["max"]}, {"input_mean": [1, 0]}, {"propagation": "sgconv"},
            ]:
                with self.subTest(options=options), self.assertRaisesRegex(AssertionError, "another configuration"):
                    cache.check(SGCSorbetFast(2, **{**{"hops": 1, "stats": ["mean"]}, **options}))
        self.assertEqual(len(cache), 1)
