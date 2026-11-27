from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from SORBET.reasoning.cell_niche_significance import (
    _auroc_columns, cell_niche_idws, euclidean_distances, idws_space, sample_level_test, sample_shares,
)


class TestIDWSSpace(unittest.TestCase):
    def test_pca_uses_cell_basis_and_center_for_both_inputs(self):
        cells = np.array([[8, 0], [12, 0], [10, -1], [10, 1]])
        patches = np.array([[13, 10], [10, 9]])
        x, p, explained = idws_space(cells, patches, n_pcs=1)

        sign = np.sign(x[1, 0])
        np.testing.assert_allclose(sign * x[:, 0], [-2, 2, 0, 0], atol=1e-12)
        np.testing.assert_allclose(sign * p[:, 0], [3, 0], atol=1e-12)
        np.testing.assert_allclose(explained, [0.8])
        x, p, explained = idws_space(cells, patches, n_pcs=0)
        np.testing.assert_array_equal(x, cells)
        np.testing.assert_array_equal(p, patches)
        self.assertIsNone(explained)

    def test_distances_match_direct_norm_with_duplicate_points(self):
        a = np.array([[1., 2.], [0., 0.]])
        b = np.array([[1., 2.], [-2., 4.], [0., 0.]])
        np.testing.assert_allclose(euclidean_distances(a, b), np.linalg.norm(a[:, None] - b[None], axis=2))


class TestCellNicheIDWS(unittest.TestCase):
    def test_patch_counts_do_not_overweight_graphs_and_zero_distances_dominate(self):
        cells = np.array([[0.], [1.]])
        patches = np.array([[0.], [0.], [3.]])
        anchors = ["a", "a", "b"]
        out, info = cell_niche_idws(cells, patches, anchors, [0, 0, 1], p=[0, 2], n_permutations=0)

        np.testing.assert_array_equal(info["graphs"], ["a", "b"])
        np.testing.assert_allclose(out[0]["share"], [[1, 0], [0.5, 0.5]])
        np.testing.assert_allclose(out[0]["score"], [-1, 0])
        np.testing.assert_allclose(out[2]["share"], [[1, 0], [0.8, 0.2]])
        np.testing.assert_allclose(out[2]["score"], [-1, -0.6])
        self.assertFalse(info["null"].item())

    def test_probability_anchors_keep_scores_and_disable_label_permutations(self):
        with redirect_stdout(StringIO()) as log:
            out, info = cell_niche_idws(np.array([[1.]]), np.array([[0.], [2.], [4.]]),
                                       ["a", "a", "b"], [0, 1, 0.75], p=0)
        self.assertIn("vary within graphs", log.getvalue())
        self.assertEqual(set(out[0]), {"score", "share"})
        np.testing.assert_allclose(info["graph_values"], [np.nan, 0.75])
        self.assertEqual(info["n_permutations"].item(), 0)
        np.testing.assert_allclose(out[0]["score"], [0.25])

    def test_grouped_leave_one_out_conditions_on_own_label_and_is_chunk_invariant(self):
        params = dict(
            p=[0, 2], graph_groups={"a": "ab", "b": "ab", "c": "c", "d": "d"},
            n_permutations=11, seed=4, exclude_own_graph=True, cell_graphs=["a", "external"],
        )
        cells = np.array([[0.], [1.]])
        patches = np.array([[0.], [2.], [3.], [4.]])
        args = (cells, patches, ["a", "b", "c", "d"], [0, 0, 1, 1])
        out, info = cell_niche_idws(*args, chunk=1, perm_batch=2, **params)
        reference, _ = cell_niche_idws(*args, **params)
        for exponent, stats in out.items():
            for name, actual in stats.items():
                np.testing.assert_allclose(actual, reference[exponent][name], atol=1e-12)
        self.assertTrue(info["exclude_own_graph"].item())
        np.testing.assert_allclose(out[0]["share"], [[0, 1 / 3, 1 / 3, 1 / 3], [0.25] * 4])
        np.testing.assert_allclose(out[0]["score"], [1 / 3, 0])
        self.assertAlmostEqual(out[0]["null_mean"][0], 1 / 3)
        self.assertEqual(out[0]["z"][0], 0)
        self.assertEqual(out[0]["p_high"][0], 1)
        self.assertEqual(out[0]["p_low"][0], 1)

    def test_unconditional_permutation_matches_seeded_reference(self):
        seed = 5
        count = 19
        out, _ = cell_niche_idws(np.array([[0.]]), np.array([[0.], [2.]]), ["a", "b"], [0, 1],
                                 n_permutations=count, seed=seed, perm_batch=3)
        stats = out[2]
        rng = np.random.default_rng(seed)
        null = np.array([rng.permutation([-1, 1])[0] for _ in range(count)])

        np.testing.assert_allclose(stats["null_mean"], [null.mean()])
        np.testing.assert_allclose(stats["null_sd"], [null.std()])
        np.testing.assert_allclose(stats["z"], [(-1 - null.mean()) / null.std()])
        np.testing.assert_allclose(stats["p_high"], [1])
        np.testing.assert_allclose(stats["p_low"], [(1 + np.sum(null == -1)) / (1 + count)])

    def test_exclusion_and_group_validation_errors(self):
        cells, patches = np.array([[0.]]), np.array([[0.], [1.]])
        for options, error in [
            ({"exclude_own_graph": True}, "needs cell_graphs"),
            ({"exclude_own_graph": True, "cell_graphs": ["other"]}, "no cell graph is an anchor"),
            ({"graph_groups": {"a": "u", "b": "u"}}, "labels differ within groups"),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(AssertionError, error):
                cell_niche_idws(cells, patches, ["a", "b"], [0, 1], n_permutations=2, **options)
        with self.assertRaisesRegex(AssertionError, "more than one graph"):
            cell_niche_idws(cells, patches, ["a", "a"], [0, 0], n_permutations=0,
                            exclude_own_graph=True, cell_graphs=["a"])


class TestSampleLevelIDWS(unittest.TestCase):
    def test_sample_shares_apply_mask_and_ignore_unknown_graphs(self):
        shares = np.array([[1, 0], [0, 1], [0.5, 0.5], [0.25, 0.75], [1, 0]])
        args = (shares, ["a", "a", "b", "b", "other"], ["a", "b"])
        means, counts, has = sample_shares(*args, mask=[True, True, True, False, True], min_cells=2)
        np.testing.assert_allclose(means, [[0.5, 0.5], [0.5, 0.5]])
        np.testing.assert_array_equal(counts, [2, 1])
        np.testing.assert_array_equal(has, [True, False])
        np.testing.assert_allclose(sample_shares(*args)[0], [[0.5, 0.5], [0.375, 0.625]])

    def test_sample_level_baselines_preserve_ties_and_handle_one_class(self):
        u = np.array([-1, -1, 1, 1])
        has = np.ones(4, dtype=bool)
        leave_one_out = (np.ones((4, 4)) - np.eye(4)) / 3
        result = sample_level_test(leave_one_out, has, u, True, n_permutations=23, seed=1)
        np.testing.assert_array_equal(result["excess"], np.zeros(4))
        self.assertEqual((result["auroc"], result["p"]), (0.5, 1.0))

        reference = np.full((4, 4), 0.25)
        relative = sample_level_test(np.eye(4), has, u, False, n_permutations=7, reference=reference)
        np.testing.assert_array_equal(relative["excess"], u)
        self.assertEqual((relative["auroc"], relative["n_0"], relative["n_1"]), (1.0, 2, 2))
        global_only = sample_level_test(reference, u > 0, u, False, n_permutations=0)
        self.assertTrue(np.isnan(global_only["auroc"]))

    def test_auroc_matches_scikit_learn_with_ties(self):
        x = np.array([[0.1, 3], [0.4, 1], [0.4, 2], [0.8, 2], [0.4, 0], [0.9, 2]])
        y = np.array([[0, 1], [0, 0], [1, 1], [1, 0], [0, 1], [1, 0]], dtype=float)
        expected = [roc_auc_score(y[:, j], x[:, j]) for j in range(2)]
        np.testing.assert_allclose(_auroc_columns(x, y), expected)

    def test_permutation_p_matches_seeded_reference_in_each_mode(self):
        u = np.array([-1., -1., -1., 1., 1., 1.])
        has = np.array([True, True, False, True, True, True])  # five rows: both classes in every draw
        rng = np.random.default_rng(11)
        M = rng.random((6, 6)); M[:, 3:] += 0.25 * (u[:, None] > 0); M /= M.sum(1, keepdims=True)
        reference = rng.random((6, 6)); reference /= reference.sum(1, keepdims=True)
        seed, count = 4, 199

        def excess(values, mode):
            if mode == "relative":
                return (M - reference) @ values
            if mode == "leave_one_out":
                return M @ values - (values.sum() - values) / 5
            return M @ values - values.mean()

        def auroc(values, mode):
            return roc_auc_score(values[has] > 0, np.round(excess(values, mode)[has], 12))

        p_values = {}
        for mode in ("global", "leave_one_out", "relative"):
            with self.subTest(mode=mode):
                result = sample_level_test(
                    M, has, u, mode == "leave_one_out", n_permutations=count, seed=seed,
                    reference=reference if mode == "relative" else None,
                )
                draws = np.random.default_rng(seed)
                null = np.array([auroc(u[draws.permutation(6)], mode) for _ in range(count)])
                observed = auroc(u, mode)
                expected_p = (1 + np.sum(null >= observed - 1e-12)) / (1 + count)

                np.testing.assert_allclose(result["excess"], excess(u, mode), atol=1e-12)
                self.assertAlmostEqual(result["auroc"], observed)
                self.assertAlmostEqual(result["p"], expected_p)
                self.assertTrue(1 / (1 + count) < expected_p < 1)
                self.assertEqual((result["n_0"], result["n_1"]), (2, 3))
                p_values[mode] = expected_p
        self.assertEqual(len(set(p_values.values())), 3)

    def test_permutations_without_both_classes_are_left_out_of_p(self):
        # Three of six graphs are selected. A permutation that gives them one class has no AUROC.
        u = np.array([-1., -1., -1., 1., 1., 1.])
        has = np.array([True, False, False, True, True, False])
        rng = np.random.default_rng(5)
        M = rng.random((6, 6)); M /= M.sum(1, keepdims=True)
        seed, count = 2, 300
        result = sample_level_test(M, has, u, False, n_permutations=count, seed=seed)

        draws = np.random.default_rng(seed)
        observed = roc_auc_score(u[has] > 0, np.round((M @ u - u.mean())[has], 12))
        hits = valid = 0
        for _ in range(count):
            values = u[draws.permutation(6)]
            if len(set(values[has])) < 2:
                continue
            valid += 1
            hits += roc_auc_score(values[has] > 0, np.round((M @ values - values.mean())[has], 12)) >= observed - 1e-12
        self.assertTrue(0 < valid < count)                  # some draws are invalid: 2 of 20 label subsets
        self.assertEqual(result["n_valid"], valid)
        self.assertAlmostEqual(result["p"], (1 + hits) / (1 + valid))
        self.assertGreater(result["p"], (1 + hits) / (1 + count))   # counting the invalid draws would give a smaller p

    def test_p_is_missing_when_the_observed_auroc_is_undefined(self):
        u = np.array([-1., -1., 1., 1.])
        result = sample_level_test(np.full((4, 4), 0.25), u > 0, u, False, n_permutations=50)
        self.assertTrue(np.isnan(result["auroc"]) and np.isnan(result["p"]))
