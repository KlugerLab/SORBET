import unittest

import numpy as np

from SORBET.baselines.pseudobulk import CountPseudobulk, Pseudobulk
from SORBET.data_handling.graph_model import OmicsGraph


class TestPseudobulk(unittest.TestCase):
    def test_pooling_concatenates_statistics_in_requested_order(self):
        graph = OmicsGraph([1, 2], [(1, 2)], np.array([[1, 6], [3, 2]]), ["a", "b"], [0])
        model = Pseudobulk(pooling=["max", "mean"])

        np.testing.assert_allclose(model.features(model._samples([graph])), [[3, 6, 2, 4]])

    def test_count_pseudobulk_excludes_controls_from_library_size(self):
        graph = OmicsGraph(
            [1, 2], [(1, 2)], np.array([[1, 90, 0], [2, 100, 1]]), ["a", "NegPrb1", "b"], [0],
        )
        model = CountPseudobulk()

        np.testing.assert_allclose(
            model.features(model._samples([graph])),
            np.log2([[700_000, 300_000]]),
        )

    def test_count_pseudobulk_fit_rejects_fractional_or_negative_counts(self):
        for invalid in (-1, 1.5):
            with self.subTest(invalid=invalid):
                graph = OmicsGraph([1, 2], [(1, 2)], np.array([[invalid], [2]]), ["a"], [0])
                with self.assertRaisesRegex(AssertionError, "raw counts"):
                    CountPseudobulk().fit([graph])

    def test_both_estimators_fit_and_score_graphs(self):
        graphs = [
            OmicsGraph([1, 2], [(1, 2)], np.array([[a, b], [a, b]]), ["a", "b"], label)
            for a, b, label in [(1, 10, 0), (10, 1, 1), (2, 9, 0), (9, 2, 1)]
        ]
        held_out = [
            OmicsGraph([1, 2], [(1, 2)], np.array([[a, b], [a, b]]), ["a", "b"], label)
            for a, b, label in [(8, 3, 1), (3, 8, 0)]
        ]
        for estimator in (Pseudobulk, CountPseudobulk):
            with self.subTest(estimator=estimator):
                model = estimator().fit(graphs)

                probs = model.predict_proba(held_out)

                self.assertEqual(probs.shape, (2, 2))
                np.testing.assert_allclose(probs.sum(axis=1), 1)
                self.assertGreater(probs[0, 1], 0.5)
                self.assertLess(probs[1, 1], 0.5)
