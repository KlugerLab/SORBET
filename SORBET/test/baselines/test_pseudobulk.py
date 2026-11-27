import unittest

import numpy as np

from SORBET.baselines.pseudobulk import CountPseudobulk, Pseudobulk
from SORBET.data_handling.graph_model import OmicsGraph


class TestPseudobulk(unittest.TestCase):
    def test_named_raw_counts_are_aligned_at_fit_and_prediction(self):
        def graph(a, b, label, swap=False):
            x = np.array([[a, 87, b], [a, 63, b]])
            names = ["a", "NegPrb1", "b"]
            return OmicsGraph([1, 2], [(1, 2)], x[:, ::-1] if swap else x, names[::-1] if swap else names, label)

        rows = [(1, 10, 0), (10, 1, 1), (2, 9, 0), (9, 2, 1)]
        model = CountPseudobulk().fit([graph(*row) for row in rows])
        mixed = CountPseudobulk().fit([graph(*row, swap=i % 2 == 1) for i, row in enumerate(rows)])
        held = [graph(8, 3, 1), graph(8, 3, 1, swap=True)]
        expected = model.predict_proba(held[:1])[0]
        self.assertGreater(expected[1], .5)
        np.testing.assert_allclose(mixed.predict_proba(held), [expected, expected])
        for names in [["a", "extra"], ["a", "a"]]:
            with self.assertRaisesRegex(ValueError, "marker"):
                mixed.predict_proba([OmicsGraph([1, 2], [(1, 2)], np.ones((2, 2)), names, 1)])

    def test_count_features_reject_a_sample_with_duplicate_or_missing_marker_names(self):
        model = CountPseudobulk()
        sample = model._samples([OmicsGraph([1, 2], [(1, 2)], np.array([[1, 2], [3, 4]]), ["a", "b"], 0)])[0]
        for markers in [("a", "a"), ("a",)]:
            with self.subTest(markers=markers):
                sample.markers = markers
                with self.assertRaisesRegex(ValueError, "one unique marker name per column"):
                    model.features([sample])

    def test_estimator_without_a_fitted_panel_refuses_named_graphs(self):
        graphs = [OmicsGraph([1, 2], [(1, 2)], np.array([[a, b], [a, b]]), ["a", "b"], label)
                  for a, b, label in [(1, 10, 0), (10, 1, 1), (2, 9, 0), (9, 2, 1)]]
        model = CountPseudobulk().fit(graphs)
        del model.markers_  # as an estimator saved before the panel was recorded

        with self.assertRaisesRegex(ValueError, "no fitted marker panel"):
            model.predict_proba(graphs[:1])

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
