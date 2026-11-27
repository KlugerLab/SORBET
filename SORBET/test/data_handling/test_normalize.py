import unittest

import numpy as np

from SORBET.data_handling.graph_model import OmicsGraph
from SORBET.data_handling.normalize import (
    fit_intensity_factor,
    normalize_dataset,
    normalize_graph,
    normalize_graph_spatial_neighbor_median,
)


class TestNormalizeGraph(unittest.TestCase):
    def test_asinh_uses_selected_key_and_preserves_its_marker_names(self):
        raw = np.array([[1, 2], [3, 4]])
        graph = OmicsGraph([1, 2], [(1, 2)], raw, ["a", "b"], [0])
        graph.set_node_data(np.array([[-10], [5]]), "signal", ["signal_marker"])

        normalize_graph(graph, "asinh", {"cofactor": 5}, input_data_key="signal", output_data_key="transformed")

        names, values = graph.get_node_data("transformed")
        self.assertEqual(names, ["signal_marker"])
        np.testing.assert_allclose(values, np.arcsinh([[-2], [1]]))
        np.testing.assert_array_equal(graph.get_node_data()[1], raw)

    def test_pearson_residuals_handle_zero_margins_and_optional_clipping(self):
        counts = np.array([[4, 0, 0], [0, 4, 0], [0, 0, 0]])
        graph = OmicsGraph([1, 2, 3], [(1, 2), (2, 3)], counts, ["a", "b", "zero"], [0])

        # For the nonzero rows and columns, expected count = 2 and variance = 4.
        for clip, residual in [(None, 1.0), (0.75, 0.75)]:
            with self.subTest(clip=clip):
                normalize_graph(graph, "pearson-residuals", {"theta": 2, "clip": clip})
                np.testing.assert_allclose(
                    graph.get_node_data("pearson-residuals")[1],
                    [[residual, -residual, 0], [-residual, residual, 0], [0, 0, 0]],
                )

    def test_total_count_uses_the_requested_target_then_applies_log1p(self):
        graph = make_graph([[1, 3], [2, 6]])

        normalize_graph(graph, "total_count", {
            "normalize_total_args": {"target_sum": 8, "exclude_highly_expressed": False},
        })

        np.testing.assert_allclose(graph.get_node_data("total_count")[1], np.log1p([[2, 6], [2, 6]]))

    def test_log_supports_floor_pseudocount_and_rescaling(self):
        graph = make_graph([[-2, 0], [2, 6]])

        normalize_graph(graph, "log_normalize", {"min_value": 0})
        np.testing.assert_allclose(graph.get_node_data("log_normalize")[1], np.log1p([[0, 0], [2, 6]]))

        normalize_graph(graph, "log_normalize", {
            "min_value": 0, "pseudocount": 2, "normalize_log_args": {"rescale": 2},
        })
        np.testing.assert_allclose(
            graph.get_node_data("log_normalize")[1], np.log([[2, 2], [4, 8]]) / 2,
        )

    def test_log_without_a_floor_keeps_values_above_minus_the_pseudocount(self):
        graph = make_graph([[-0.5, 0], [2, 6]])

        normalize_graph(graph, "log_normalize")
        np.testing.assert_allclose(graph.get_node_data("log_normalize")[1], np.log1p([[-0.5, 0], [2, 6]]))

    def test_z_normalize_scales_each_marker_and_clips_both_tails(self):
        graph = make_graph([[1, 9], [2, 9], [3, 9]])

        normalize_graph(graph, "z-normalize")
        np.testing.assert_allclose(graph.get_node_data("z-normalize")[1], [[-1, 0], [0, 0], [1, 0]])

        normalize_graph(graph, "z-normalize", {"max_value": 0.5})
        np.testing.assert_allclose(graph.get_node_data("z-normalize")[1], [[-0.5, 0], [0, 0], [0.5, 0]])

    def test_range_normalization_handles_constant_markers_and_outliers(self):
        graph = make_graph([[0, 4], [2, 4], [4, 4], [100, 4]])
        for args, expected in [
            ({}, [0, 0.02, 0.04, 1]),
            ({"quantile": 75}, [0, 1 / 53, 5 / 53, 1]),
            ({"robust": True, "alternate_max": 4}, [0, 0.5, 1, 1]),
        ]:
            with self.subTest(args=args):
                normalize_graph(graph, "to-range", args)
                np.testing.assert_allclose(
                    graph.get_node_data("to-range")[1], np.column_stack([expected, np.zeros(4)]),
                )

    def test_pca_keeps_components_through_variance_cutoff(self):
        data = np.array([[-2, -1, -0.5], [-2, 1, 0.5], [2, -1, 0.5], [2, 1, -0.5]])
        graph = make_graph(data)

        # The orthogonal columns explain 16/21, 4/21, and 1/21 of the variance.
        for cutoff, count in [(0.75, 1), (0.80, 2), (1.0, 2)]:
            with self.subTest(cutoff=cutoff):
                normalize_graph(graph, "pca", {
                    "pca_args": {"n_comps": 2, "dtype": "float64"},
                    "fraction_variance_explained": cutoff,
                })
                names, values = graph.get_node_data("pca")
                self.assertEqual(names, ["pca_1", "pca_2"][:count])
                # Each component's sign may vary across PCA solvers.
                signs = np.sign(values[0]) * np.sign(data[0, :count])
                np.testing.assert_allclose(values * signs, data[:, :count], atol=1e-12)
                np.testing.assert_array_equal(graph.get_node_data()[1], data)


def make_graph(data, markers=None):
    data = np.asarray(data, dtype=float)
    vertices = list(range(len(data)))
    edges = list(zip(vertices, vertices[1:]))
    return OmicsGraph(vertices, edges, data, markers or list("abc"[:data.shape[1]]), 0)


class TestNormalizeDataset(unittest.TestCase):
    def test_range_normalization_uses_shared_bounds_and_splits_rows_back(self):
        first = make_graph([[0], [2]])
        second = make_graph([[4], [6], [8]])
        first.set_node_data(np.array([[2], [4]]), "signal", ["signal"])
        second.set_node_data(np.array([[6], [8], [10]]), "signal", ["signal"])

        normalize_dataset([first, second], "to-range", input_data_key="signal", output_data_key="shared")

        for graph, expected in [(first, [[0], [0.25]]), (second, [[0.5], [0.75], [1]])]:
            names, values = graph.get_node_data("shared")
            self.assertEqual(names, ["signal"])
            np.testing.assert_allclose(values, expected)

    def test_normalization_rejects_mismatched_marker_order(self):
        first = make_graph([[0, 2], [2, 3]], ["a", "b"])
        second = make_graph([[4, 5], [6, 8]], ["b", "a"])

        with self.assertRaisesRegex(AssertionError, "marker order"):
            normalize_dataset([first, second], "to-range")

    def test_intensity_correction_uses_the_mean_across_graphs(self):
        first = make_graph([[0, 2, 5], [2, 6, 5]])
        second = make_graph([[4, 10, 5], [6, 14, 5]])

        normalize_dataset([first, second], "intensity-correct")

        for graph in (first, second):
            np.testing.assert_allclose(graph.get_node_data("intensity-correct")[1], [[3, 8, 5]] * 2)


class TestIntensityFactor(unittest.TestCase):
    def test_selected_marker_removes_shared_signal_from_new_cells(self):
        data = np.array([[1, 5, 7], [3, 5, 7], [1, 9, 7], [3, 9, 7]])
        transform, r2 = fit_intensity_factor(data, factor_idx=[0])

        np.testing.assert_allclose(transform(np.array([[8, 11, 7]])), [[2, 11, 7]])
        np.testing.assert_allclose(r2, [1, 0, 0])

    def test_pc1_removes_a_rank_one_signal(self):
        data = np.array([[0, 2, 5], [2, 6, 5], [4, 10, 5], [6, 14, 5]])
        transform, r2 = fit_intensity_factor(data, factor="pc1", max_pca_cells=3, seed=3)

        np.testing.assert_allclose(transform(data), [[3, 8, 5]] * 4)
        np.testing.assert_allclose(r2, [1, 1, 0])

    def test_invalid_intensity_factor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown intensity factor"):
            fit_intensity_factor(np.array([[1], [2]]), factor="unsupported")


class TestSpatialNeighborNormalization(unittest.TestCase):
    def test_one_and_two_hop_size_factors(self):
        graph = make_graph([[2], [4], [10]])

        normalize_graph_spatial_neighbor_median(graph, use_log=False)
        np.testing.assert_allclose(graph.get_node_data("spanorm")[1], [[0.5], [2 / 3], [2.5]])

        normalize_graph_spatial_neighbor_median(graph, k_hop=2)
        np.testing.assert_allclose(graph.get_node_data("spanorm")[1], np.log1p([[0.5], [1], [2.5]]))

    def test_own_total_is_used_when_no_profiled_neighbor_is_available(self):
        graph = make_graph([[2], [0], [5]])
        # Simulate edge edits after the cell profiles and row index were loaded.
        graph.graph.clear_edges()
        graph.graph.add_edge(0, 99)

        normalize_graph_spatial_neighbor_median(graph, use_log=False)

        np.testing.assert_allclose(graph.get_node_data("spanorm")[1], [[1], [0], [1]])


class TestNormalizationValuesAgainstReferences(unittest.TestCase):
    def test_pearson_residuals_match_the_negative_binomial_formula(self):
        rng = np.random.default_rng(3)
        counts = rng.poisson(rng.uniform(0.5, 30, size=(1, 5)), size=(12, 5)).astype(float)
        counts[:, 4] = 0                                       # a gene without counts
        graph = make_graph(counts, list("abcde"))
        theta = 3.0
        normalize_graph(graph, "pearson-residuals", {"theta": theta})

        expected = np.zeros_like(counts)
        total = counts.sum()
        for cell in range(12):
            for gene in range(4):
                mu = counts[cell].sum() * counts[:, gene].sum() / total
                expected[cell, gene] = (counts[cell, gene] - mu) / np.sqrt(mu + mu * mu / theta)
        np.testing.assert_allclose(graph.get_node_data("pearson-residuals")[1], expected)

    def test_to_range_subtracts_the_minimum_and_clips_to_percentiles(self):
        data = np.array([[10., 5.], [12., 5.], [14., 5.], [30., 5.]])
        graph = make_graph(data)
        normalize_graph(graph, "to-range")
        np.testing.assert_allclose(graph.get_node_data("to-range")[1][:, 0], [0, 0.1, 0.2, 1])
        np.testing.assert_allclose(graph.get_node_data("to-range")[1][:, 1], 0)   # a constant marker

        normalize_graph(graph, "to-range", {"robust": True, "alternate_max": 14})
        np.testing.assert_allclose(graph.get_node_data("to-range")[1][:, 0], [0, 0.5, 1, 1])

        normalize_graph(graph, "to-range", {"quantile": 75})
        low, high = np.percentile(data[:, 0], [25, 75])
        np.testing.assert_allclose(
            graph.get_node_data("to-range")[1][:, 0], (np.clip(data[:, 0], low, high) - low) / (high - low),
        )

    def data(self):
        rng = np.random.default_rng(9)
        intensity = rng.normal(size=(60, 1))
        return 5 + rng.normal(size=(60, 4)) * [1, 2, 0.5, 3] + intensity * [2, 1, 0.2, -1.5]

    def test_total_factor_removes_the_regression_on_the_mean_standardized_marker(self):
        data = self.data()
        transform, r2 = fit_intensity_factor(data)

        mu, sd = data.mean(0), data.std(0)
        z = (data - mu) / sd
        factor = z.mean(1)
        expected, expected_r2 = np.empty_like(data), np.empty(4)
        for j in range(4):
            slope = (factor @ z[:, j]) / (factor @ factor)     # regression through the origin
            expected[:, j] = data[:, j] - slope * factor * sd[j]
            expected_r2[j] = 1 - np.sum((z[:, j] - slope * factor) ** 2) / np.sum(z[:, j] ** 2)
        corrected = transform(data)
        np.testing.assert_allclose(corrected, expected)
        np.testing.assert_allclose(r2, expected_r2)
        np.testing.assert_allclose(corrected.mean(0), mu)       # means are kept
        self.assertTrue(np.all((r2 > 0) & (r2 < 1)))
        # New cells use the fitted means, SDs and slopes.
        np.testing.assert_allclose(transform(data[:3] + 1), corrected[:3] + 1 - (np.ones((3, 4)) / sd).mean(1, keepdims=True)
                                   * np.array([(factor @ z[:, j]) / (factor @ factor) for j in range(4)]) * sd)

    def test_factor_markers_restrict_the_factor_to_the_named_columns(self):
        data = self.data()
        transform, r2 = fit_intensity_factor(data, factor_idx=[0, 3])
        z = (data - data.mean(0)) / data.std(0)
        factor = z[:, [0, 3]].mean(1)
        slopes = factor @ z / (factor @ factor)
        np.testing.assert_allclose(transform(data), data - np.outer(factor, slopes) * data.std(0))
        np.testing.assert_allclose(r2, 1 - ((z - np.outer(factor, slopes)) ** 2).sum(0) / (z ** 2).sum(0))

    def test_principal_component_factor_leaves_residuals_orthogonal_to_the_components(self):
        data = self.data()
        transform, r2 = fit_intensity_factor(data, factor="pc2")
        z = (data - data.mean(0)) / data.std(0)
        residual = (transform(data) - data.mean(0)) / data.std(0)
        components = np.linalg.svd(z, full_matrices=False)[2][:2]
        np.testing.assert_allclose(residual @ components.T, 0, atol=1e-10)
        np.testing.assert_allclose(residual, z - z @ components.T @ components, atol=1e-10)
        np.testing.assert_allclose(r2, 1 - (residual ** 2).sum(0) / (z ** 2).sum(0))
        np.testing.assert_allclose(r2.sum() / 4, (np.linalg.svd(z, compute_uv=False)[:2] ** 2).sum() / (z ** 2).sum())
