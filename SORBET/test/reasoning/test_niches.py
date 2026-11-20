from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from SORBET.data_handling import OmicsGraph, dump_omicsgraph
from SORBET.reasoning import niches


class TestNicheGraphFiles(unittest.TestCase):
    def test_hdf5_reader_keeps_row_order_and_builds_binary_symmetric_edges(self):
        graph = OmicsGraph([90, 20, 50], [(90, 50), (20, 50), (90, 90)],
                           np.array([[9], [2], [5]]), ["marker"], [1])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "g.h5"
            dump_omicsgraph(graph, path)
            with h5py.File(path, "r+") as f:
                del f["edges"]
                f["edges"] = [[90, 90], [90, 50], [50, 90], [20, 50], [20, 50]]
            data = niches.read_graph_h5(path, ["non_normalized"])

            np.testing.assert_array_equal(data["vertices"], [90, 20, 50])
            self.assertEqual(data["label"], 1)
            self.assertEqual(data["non_normalized"][0], ["marker"])
            np.testing.assert_array_equal(data["non_normalized"][1], [[9], [2], [5]])
            np.testing.assert_array_equal(data["adjacency"].toarray(), [[0, 0, 1], [0, 0, 1], [1, 1, 0]])
            with self.assertRaisesRegex(KeyError, "no node data"):
                niches.read_graph_h5(path, ["missing"])

    def test_hdf5_reader_accepts_no_edges_and_rejects_unknown_vertices(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "g.h5"
            with h5py.File(path, "w") as f:
                f["vertices"] = [20, 90]
                f["graph_label"] = [[0]]
                f["edges"] = np.empty((0, 2), dtype=int)
            np.testing.assert_array_equal(niches.read_graph_h5(path)["adjacency"].toarray(), np.zeros((2, 2)))
            with h5py.File(path, "r+") as f:
                del f["edges"]
                f["edges"] = [[20, 999]]
            with self.assertRaisesRegex(AssertionError, "unknown vertices"):
                niches.read_graph_h5(path)


class TestNicheComposition(unittest.TestCase):
    def test_exact_hop_rings_ignore_self_loops_and_untyped_neighbors(self):
        adjacency = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        rings = niches.ring_matrices(adjacency, 3)
        np.testing.assert_array_equal(rings[0].toarray(), [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(rings[1].toarray(), [[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(rings[2].nnz, 0)

        composition, sizes = niches.niche_composition(rings[:2], np.array([0, -1, 1, 1]), 2)
        np.testing.assert_allclose(composition, [[0, 0, 0, 1], [0.5, 0.5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(sizes, [[0, 1], [2, 0], [0, 1], [0, 0]])

    def test_clustering_and_seed_stability_for_separated_niche_types(self):
        features = np.repeat([[1., 0.], [0., 1.]], 20, axis=0)
        model = niches.fit_niche_types(features, 2, max_fit=30)
        labels = model.predict(features)
        self.assertTrue(np.all(labels[:20] == labels[0]))
        self.assertTrue(np.all(labels[20:] == labels[-1]))
        self.assertNotEqual(labels[0], labels[-1])
        self.assertEqual(niches.niche_stability(features, [2], [0, 3, 4], max_fit=30),
                         [{"k": 2, "ari_mean": 1.0, "ari_min": 1.0}])

    def test_expected_counts_shuffle_only_typed_states(self):
        rings = niches.ring_matrices(csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), 1)
        codes = np.array([0, 1, -1])

        class ContainsStateOne:
            def predict(self, features):
                return (features[:, 1] > 0).astype(int)

        seed = 9
        draws = 12
        rng = np.random.default_rng(seed)
        # If state 1 sits in the middle, two cells see it. If at the end, one does.
        expected_ones = np.mean([2 if rng.permutation([0, 1])[1] == 1 else 1 for _ in range(draws)])
        expected = niches.expected_niche_counts(
            rings, codes, 2, ContainsStateOne(), 2, draws, np.random.default_rng(seed),
        )
        np.testing.assert_allclose(expected, [3 - expected_ones, expected_ones])
        np.testing.assert_array_equal(codes, [0, 1, -1])
        np.testing.assert_array_equal(
            niches.expected_niche_counts(rings, codes, 2, ContainsStateOne(), 2, 0, rng), [0, 0],
        )

    def test_coherence_compares_neighbor_frequency_with_global_prevalence(self):
        adjacency = csr_matrix([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
        np.testing.assert_allclose(niches.coherence(adjacency, np.array([True, True, False, False])), 4 / 3)
        self.assertTrue(np.isnan(niches.coherence(adjacency, np.zeros(4, dtype=bool))))
        self.assertTrue(np.isnan(niches.coherence(csr_matrix((4, 4)), np.ones(4, dtype=bool))))


class TestNicheGating(unittest.TestCase):
    def test_threshold_and_quality_separate_two_populations(self):
        population = np.array([-3.2, -3.1, -3, -2.9, -2.8, 2.9, 3, 3.1])
        threshold = niches.otsu(population)
        self.assertEqual((population > threshold).sum(), 3)
        separation, high_weight = niches.gate_quality(population)
        self.assertGreater(separation, 10)
        self.assertAlmostEqual(high_weight, 3 / 8)
        self.assertEqual(niches.gate_quality(np.ones(4)), (0.0, 0.0))

    def test_hierarchical_gates_support_alternatives_and_negation(self):
        markers = ["panel_A", "panel.B", "C", "D"]
        gates = niches.parse_gates([
            {"type": "lineage", "rule": "a"},
            {"type": "child", "parent": "lineage", "rule": " B | C ; -D "},
            {"type": "other", "rule": "D"},
        ], markers)
        data = {
            "one": np.array([[10, 10, 0, 0], [0, 10, 0, 0], [10, 0, 10, 0]]),
            "two": np.array([[0, 0, 0, 10], [10, 0, 0, 0], [0, 0, 10, 0]]),
        }

        states, thresholds, quality = niches.gate_cells(data, markers, gates)

        np.testing.assert_array_equal(states["one"], ["child", "unassigned", "child"])
        np.testing.assert_array_equal(states["two"], ["other", "lineage", "unassigned"])
        self.assertEqual(set(thresholds), {0, 1, 2, 3})
        self.assertTrue(all(0 < threshold < 10 for threshold in thresholds.values()))
        self.assertTrue(all(separation > 2 for separation, _ in quality.values()))
        self.assertEqual(niches.find_marker(["panel_A", "A"], "a"), 1)

    def test_invalid_gate_names_and_hierarchy_are_rejected(self):
        root = {"type": "root", "rule": "A"}
        child = {"type": "child", "parent": "root", "rule": "A"}
        for rows, error in [
            ([{"type": "bad", "rule": "B"}], "not in the panel"),
            ([child], "unknown parent"),
            ([root, child, {"type": "grandchild", "parent": "child", "rule": "A"}], "two levels only"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(AssertionError, error):
                niches.parse_gates(rows, ["A"])


class TestPatientNicheStatistics(unittest.TestCase):
    def test_patient_tests_use_available_units_and_adjust_only_valid_p_values(self):
        features = np.array([[0, 7, np.nan], [1, 7, np.nan], [2, 7, np.nan],
                             [3, 7, 1], [4, 7, 2], [5, 7, 3]])
        labels = np.array([0, 0, 0, 1, 1, 1])

        result = niches.patient_tests(features, labels, n_boot=8, n_perm=10, q=0.2, seed=7)

        np.testing.assert_allclose(result["p"], [0.1, np.nan, np.nan])
        np.testing.assert_allclose(result["q"], result["p"])
        np.testing.assert_allclose(result["delta"], [1, 0, np.nan])
        np.testing.assert_allclose(result["delta_lo"], [1, 0, np.nan])
        np.testing.assert_allclose(result["delta_hi"], [1, 0, np.nan])
        np.testing.assert_allclose(result["mean_0"], [1, 7, np.nan])
        np.testing.assert_allclose(result["mean_1"], [4, 7, 2])
        np.testing.assert_array_equal(result["n_0"], [3, 3, 0])
        np.testing.assert_array_equal(result["n_1"], [3, 3, 3])
        self.assertEqual(result["discoveries"], 1)
        self.assertGreaterEqual(result["null_discoveries_mean"], 0)
        self.assertLessEqual(result["null_discoveries_q95"], 1)

        effects = niches.patient_tests(features, labels, n_boot=0, test=False)
        self.assertTrue(np.isnan(effects["p"]).all())
        self.assertTrue(np.isnan(effects["delta_lo"]).all())
        self.assertTrue(np.isnan(effects["null_discoveries_mean"]))
        np.testing.assert_allclose(effects["delta"], result["delta"])
        self.assertAlmostEqual(niches.cliffs_delta(np.array([1, 4]), np.array([1, 2])), 0.25)


class TestNicheTables(unittest.TestCase):
    def test_state_round_trip_preserves_mixed_vertex_ids_and_unknown_codes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "states.csv"
            niches.write_states(path, {
                "b": (np.array([3]), ["T"]),
                "a": (np.array([b"01", b"02"], dtype="S2"), ["B", "unassigned"]),
            })
            states = niches.load_states(path)
            self.assertEqual(list(states), ["a", "b"])
            self.assertEqual(states, {"a": {"01": "B", "02": "unassigned"}, "b": {"3": "T"}})
            np.testing.assert_array_equal(niches.state_codes(np.array([b"02", b"01", b"03"]), states["a"], ["B"]), [-1, 0, -1])
            path.write_text("graph,vertex,type\na,4,T\n", encoding="utf-8")
            self.assertEqual(niches.load_states(path), {"a": {"4": "T"}})
        self.assertEqual(niches.graph_id("sample.one.h5"), "sample.one")
        self.assertEqual(niches.graph_id("sample"), "sample")

    def test_group_mapping_defaults_warns_on_partial_match_and_rejects_no_match(self):
        self.assertEqual(niches.units(["a", "b"]), {"a": "a", "b": "b"})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "groups.csv"
            path.write_text("graph,group\na,patient1\n", encoding="utf-8")
            with redirect_stdout(StringIO()) as log:
                self.assertEqual(niches.units(["a", "b"], path), {"a": "patient1", "b": "b"})
            self.assertIn("1 of 2 graphs not in the table", log.getvalue())
            with self.assertRaisesRegex(AssertionError, "none of the graph ids"):
                niches.units(["other"], path)


class TestThresholdsAndTestsAgainstReferences(unittest.TestCase):
    def test_otsu_matches_a_direct_search_over_bin_splits(self):
        rng = np.random.default_rng(6)
        values = np.r_[rng.normal(1, 0.5, 700), rng.normal(6, 1.5, 300)]
        counts, edges = np.histogram(values, bins=40)
        centers = (edges[:-1] + edges[1:]) / 2

        def between_class_variance(split):
            low, high = counts[:split + 1], counts[split + 1:]
            if not low.sum() or not high.sum():
                return 0.0
            mean_low = np.average(centers[:split + 1], weights=low)
            mean_high = np.average(centers[split + 1:], weights=high)
            return low.sum() * high.sum() * (mean_low - mean_high) ** 2

        best = max(range(40), key=between_class_variance)
        threshold = niches.otsu(values, bins=40)
        self.assertAlmostEqual(threshold, centers[best])
        self.assertTrue(2 < threshold < 4.5)   # between the two populations
        self.assertAlmostEqual(niches.otsu(values + 10, bins=40), threshold + 10)

    def test_gate_quality_recovers_ashmans_d_with_unequal_spreads(self):
        rng = np.random.default_rng(8)
        values = np.r_[rng.normal(0, 1, 14000), rng.normal(8, 2, 6000)]
        d, weight = niches.gate_quality(values)

        # sqrt(2) * |0 - 8| / sqrt(1^2 + 2^2) = 5.06; the higher population holds 30% of the cells.
        self.assertAlmostEqual(d, np.sqrt(2) * 8 / np.sqrt(5), delta=0.15)
        self.assertAlmostEqual(weight, 0.3, delta=0.02)
        self.assertLess(niches.gate_quality(rng.normal(size=20000))[0], 2)   # one population
        self.assertEqual(niches.gate_quality(np.ones(10)), (0.0, 0.0))

    def test_cliffs_delta_counts_pairs_with_ties(self):
        a, b = np.array([3., 2., 2.]), np.array([2., 1.])
        # Pairs a > b: 3>2, 3>1, 2>1, 2>1 = 4; a < b: 0; of 6 pairs.
        self.assertAlmostEqual(niches.cliffs_delta(a, b), 4 / 6)
        self.assertAlmostEqual(niches.cliffs_delta(b, a), -4 / 6)
        self.assertTrue(np.isnan(niches.cliffs_delta(a, np.array([]))))

    def test_patient_tests_match_scipy_and_a_seeded_bootstrap_and_null(self):
        from scipy.stats import false_discovery_control, mannwhitneyu

        rng = np.random.default_rng(12)
        X = rng.normal(size=(16, 4))
        y = np.repeat([0, 1], 8)
        X[:, 0] += 2 * y
        X[3, 1] = np.nan
        X[:, 3] = 1.0                                   # a constant column: no test
        seed, n_boot, n_perm = 5, 40, 30
        result = niches.patient_tests(X, y, n_boot=n_boot, n_perm=n_perm, seed=seed)

        def p_values(labels):
            out = np.full(4, np.nan)
            for j in range(3):
                ok = ~np.isnan(X[:, j])
                out[j] = mannwhitneyu(X[ok & (labels == 1), j], X[ok & (labels == 0), j]).pvalue
            return out

        def q_values(p):
            q = np.full(len(p), np.nan)
            q[~np.isnan(p)] = false_discovery_control(p[~np.isnan(p)], method="bh")
            return q

        p = p_values(y)
        np.testing.assert_allclose(result["p"], p)
        np.testing.assert_allclose(result["q"], q_values(p))
        np.testing.assert_array_equal(result["n_0"], [8, 7, 8, 8])
        np.testing.assert_array_equal(result["n_1"], [8, 8, 8, 8])
        np.testing.assert_allclose(result["mean_1"][0] - result["mean_0"][0], X[8:, 0].mean() - X[:8, 0].mean())
        self.assertEqual(result["discoveries"], int(np.sum(q_values(p) < 0.05)))
        self.assertGreaterEqual(result["discoveries"], 1)

        # The same generator draws the bootstrap (per column: label 1, then label 0), then the label permutations.
        reference = np.random.default_rng(seed)
        for j in range(4):
            ok = ~np.isnan(X[:, j])
            a, b = X[ok & (y == 1), j], X[ok & (y == 0), j]
            boots = [niches.cliffs_delta(a[reference.integers(0, len(a), len(a))],
                                         b[reference.integers(0, len(b), len(b))]) for _ in range(n_boot)]
            self.assertAlmostEqual(result["delta_lo"][j], np.percentile(boots, 2.5))
            self.assertAlmostEqual(result["delta_hi"][j], np.percentile(boots, 97.5))
            self.assertLessEqual(result["delta_lo"][j], result["delta"][j])
            self.assertLessEqual(result["delta"][j], result["delta_hi"][j])
        null = [int(np.sum(q_values(p_values(reference.permutation(y))) < 0.05)) for _ in range(n_perm)]
        self.assertAlmostEqual(result["null_discoveries_mean"], np.mean(null))
        self.assertAlmostEqual(result["null_discoveries_q95"], np.percentile(null, 95))
