import unittest

import numpy as np

from SORBET.data_handling.graph_construction import edge_lengths, offset_cores, point_mean, rebuild_graph_edges, spatial_edges
from SORBET.data_handling.graph_model import OmicsGraph


class TestSpatialEdges(unittest.TestCase):
    def test_radius_returns_each_edge_once_in_each_direction(self):
        coords = np.array([[0, 0], [1, 0], [0, 2], [10, 0]])
        edges = spatial_edges(coords, "radius:2")
        self.assertCountEqual(map(tuple, edges.T), [(0, 1), (1, 0), (0, 2), (2, 0)])

    def test_knn_caps_neighbors_at_the_number_of_other_cells(self):
        coords = np.array([[0, 0], [0, 0], [1, 0]])
        edges = spatial_edges(coords, "knn:10")
        self.assertCountEqual(map(tuple, edges.T), [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)])

    def test_rebuilding_graph_filters_every_node_data_key(self):
        graph = OmicsGraph(
            [40, 10, 25],
            [(40, 10), (10, 25)],
            np.array([[4], [1], [2]]),
            ["marker"],
            [1],
            (["area"], np.array([[40], [10], [20]])),
        )
        graph.set_node_data(np.array([[0.4], [0.1], [0.2]]), "scaled", ["scaled_marker"])
        coords = {40: [0, 0], 10: [10, 0], 25: [1, 0]}

        rebuilt = rebuild_graph_edges(graph, coords, "radius:1")

        self.assertEqual(rebuilt.vertices, [40, 25])
        self.assertEqual(list(rebuilt.graph.edges), [(40, 25)])
        for key, names, values in [
            (None, ["marker"], [[4], [2]]),
            ("metadata", ["area"], [[40], [20]]),
            ("scaled", ["scaled_marker"], [[0.4], [0.2]]),
        ]:
            with self.subTest(key=key):
                actual_names, actual_values = rebuilt.get_node_data(key)
                self.assertEqual(actual_names, names)
                np.testing.assert_array_equal(actual_values, values)
        self.assertEqual(graph.vertices, [40, 10, 25])

    def test_delaunay_length_cap_filters_long_edges(self):
        coords = np.array([[0, 0], [3, 0], [0, 4]])

        self.assertCountEqual(
            map(tuple, spatial_edges(coords, "delaunay").T),
            [(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)],
        )
        self.assertCountEqual(
            map(tuple, spatial_edges(coords, "delaunay:4").T),
            [(0, 1), (0, 2), (1, 0), (2, 0)],
        )

    def test_invalid_spatial_specs_and_degenerate_triangulation_raise(self):
        coords = np.array([[0, 0], [1, 0], [2, 0]])
        with self.assertRaisesRegex(ValueError, "Unknown graph spec"):
            spatial_edges(coords, "unsupported")
        with self.assertRaisesRegex(ValueError, "cannot triangulate 3 cells"):
            spatial_edges(coords, "delaunay")

    def test_single_cell_has_no_edges(self):
        edges = spatial_edges(np.array([[0, 0]]), "knn:6")
        np.testing.assert_array_equal(edges, np.empty((2, 0), dtype=int))


class TestGraphCoordinates(unittest.TestCase):
    def test_point_mean_handles_points_and_polygon_vertices(self):
        np.testing.assert_allclose(point_mean([3, 4]), [3, 4])
        np.testing.assert_allclose(point_mean([[0, 0], [3, 0], [0, 6]]), [1, 2])

    def test_edge_lengths_follow_graph_edge_order(self):
        graph = OmicsGraph([3, 2, 1], [(3, 2), (2, 1)], np.ones((3, 1)), ["a"], 0)
        coords = {3: [0, 0], 2: [3, 4], 1: [3, 6]}

        np.testing.assert_allclose(edge_lengths(graph, coords), [5, 2])
        graph.graph.clear_edges()
        np.testing.assert_array_equal(edge_lengths(graph, coords), [])

    def test_core_offsets_use_global_width_and_restart_in_each_sample(self):
        x = np.array([11, 20, 10, 7, 22, 27, 19])
        shifted = offset_cores(
            ["B", "D", "B", "A", "D", "D", "C"],
            x,
            ["s1", "s2", "s1", "s1", "s2", "s2", "s2"],
            gap=3,
        )

        np.testing.assert_allclose(shifted, [11, 10, 10, 0, 12, 17, 0])
        np.testing.assert_array_equal(x, [11, 20, 10, 7, 22, 27, 19])
