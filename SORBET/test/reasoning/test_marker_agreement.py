from itertools import combinations
import unittest

import numpy as np

from SORBET.reasoning import marker_agreement as agreement


class TestMarkerAgreement(unittest.TestCase):
    def test_ranks_use_average_ties_and_constant_rows_have_undefined_correlation(self):
        scores = np.array([[1, 1, 3], [4, 4, 2], [1, 1, 1]])
        np.testing.assert_allclose(agreement.rank_columns(scores), [[1.5, 1.5, 3], [2.5, 2.5, 1], [2, 2, 2]])
        np.testing.assert_allclose(
            agreement.spearman_matrix(scores),
            [[1, -1, np.nan], [-1, 1, np.nan], [np.nan, np.nan, np.nan]],
        )

    def test_top_sets_rank_by_magnitude_with_stable_ties(self):
        scores = np.array([[-4, 4, 2], [1, 3, -5]])
        np.testing.assert_array_equal(
            agreement.top_k_sets(scores, 1), [[True, False, False], [False, False, True]],
        )
        sets = agreement.top_k_sets(scores, 2)
        np.testing.assert_array_equal(sets, [[True, True, False], [False, True, True]])
        np.testing.assert_allclose(agreement.jaccard_matrix(sets), [[1, 1 / 3], [1 / 3, 1]])
        self.assertEqual([agreement.default_top_k(n) for n in (3, 30, 100)], [3, 5, 10])

    def test_random_jaccard_matches_exhaustive_subsets(self):
        sets = [set(s) for s in combinations(range(5), 2)]
        expected = np.mean([len(a & b) / len(a | b) for a in sets for b in sets])
        self.assertAlmostEqual(agreement.expected_jaccard(5, 2), expected)

    def test_pair_agreement_uses_only_finite_common_markers(self):
        a = np.array([-4, 2, 1, 99, np.nan])
        b = np.array([4, -2, -1, np.inf, 5])
        result = agreement.pair_agreement(a, b, k=10)
        self.assertEqual((result["n"], result["k"], result["n_shared_top"]), (3, 3, 3))
        self.assertAlmostEqual(result["rho"], -1)
        self.assertAlmostEqual(result["rho_abs"], 1)
        self.assertEqual((result["jaccard"], result["sign_agreement"]), (1, 0))

        disjoint = agreement.pair_agreement(a, np.array([1, 9, 2, np.inf, 5]), k=1)
        self.assertEqual(disjoint["n_shared_top"], 0)
        self.assertEqual(disjoint["jaccard"], 0)
        self.assertTrue(np.isnan(disjoint["sign_agreement"]))
        insufficient = agreement.pair_agreement(a, np.array([1, np.nan, 2, np.inf, 5]), k=2)
        self.assertEqual((insufficient["n"], insufficient["k"]), (2, 0))
        self.assertTrue(np.isnan(insufficient["rho"]))

    def test_head_scores_sum_signed_and_absolute_blocks_for_requested_markers(self):
        columns = ["A|own", "A|hop1", "B|own", "layer1|0", "proj0|1", "extra|own"]
        signed, magnitude = agreement.head_marker_scores([3, -2, -4, 9, 10, 11], columns, ["B", "A", "C"])
        np.testing.assert_array_equal(signed, [-4, 1, 0])
        np.testing.assert_array_equal(magnitude, [4, 5, 0])

    def test_summary_ignores_nonfinite_values(self):
        self.assertEqual(
            agreement.summarize([np.nan, 0, 2, 4, np.inf]),
            {"n": 3, "median": 2, "q25": 1, "q75": 3},
        )
        empty = agreement.summarize([np.nan, np.inf])
        self.assertEqual(empty["n"], 0)
        self.assertTrue(np.isnan(empty["median"]))
