import unittest

import numpy as np

from SORBET.learning.hierarchy import adjacency, build_hierarchy, cell_center, poisson_voronoi, weighted_order


class TestHierarchy(unittest.TestCase):
    def test_isolated_fragment_merges_into_nearest_patch(self):
        coords = np.array([[0, 0], [1, 0], [3, 0]])
        graph = adjacency(3, np.array([[0, 1]]), coords)

        parent, distances, anchors, merged = poisson_voronoi(
            graph, spacing=1.5, order=np.arange(3), coords=coords, min_fragment=2,
        )

        np.testing.assert_array_equal(parent, [0, 0, 0])
        np.testing.assert_array_equal(anchors, [0])
        np.testing.assert_array_equal(merged, [False, False, True])
        np.testing.assert_allclose(distances, [0, 1, 3])

    def test_nested_partition_tracks_cell_counts_and_weighted_centroids(self):
        coords = np.array([[0.0, 0], [1.0, 0], [2.0, 0], [6.0, 0]])
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        hierarchy = build_hierarchy(
            coords, edges, [2.5, 6.0], np.random.default_rng(7), min_fragment=0, min_region_cells=0,
        )

        self.assertEqual(hierarchy.n_levels, 2)
        np.testing.assert_array_equal(hierarchy.cell_groups(1)[:3], np.full(3, hierarchy.cell_groups(1)[0]))
        np.testing.assert_array_equal(np.sort(hierarchy.sizes[0]), [1, 3])
        np.testing.assert_array_equal(hierarchy.cell_groups(2), [0, 0, 0, 0])
        np.testing.assert_array_equal(hierarchy.sizes[1], [4])
        np.testing.assert_allclose(hierarchy.centroids[1], [[2.25, 0]])

    def test_all_small_components_keep_their_own_anchors(self):
        coords = np.array([[0, 0], [1, 0]])
        graph = adjacency(2, np.empty((0, 2), dtype=int), coords)

        parent, distances, anchors, merged = poisson_voronoi(
            graph, 2, np.arange(2), coords, min_fragment=2,
        )

        np.testing.assert_array_equal(parent, [0, 1])
        np.testing.assert_array_equal(distances, [0, 0])
        np.testing.assert_array_equal(anchors, [0, 1])
        np.testing.assert_array_equal(merged, [False, False])


class TestHierarchyInputs(unittest.TestCase):
    def test_polygon_center_uses_area_and_falls_back_for_degenerate_shapes(self):
        polygon = [[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]]
        np.testing.assert_allclose(cell_center(polygon), [2, 1])
        np.testing.assert_allclose(cell_center(polygon[::-1]), [2, 1])
        np.testing.assert_allclose(cell_center([[0, 0], [0, 2], [0, 7]]), [0, 3])
        np.testing.assert_allclose(cell_center([4, 5]), [4, 5])
        np.testing.assert_array_equal(cell_center([]), [np.nan, np.nan])

    def test_collinear_polygons_with_round_off_area_fall_back_to_the_vertex_mean(self):
        # Collinear vertices at non-integer coordinates: the signed area is round-off, not exactly zero, and the area
        # centroid would be noise divided by noise (far outside the vertices). A centroid always lies in their bounding box.
        rng = np.random.default_rng(0)
        for _ in range(500):
            start, step = rng.uniform(0, 5000, 2), rng.normal(size=2)
            line = start + np.sort(rng.uniform(0, 30, 6))[:, None] * step
            center = cell_center(line)
            self.assertTrue(np.all(center >= line.min(0) - 1e-9) and np.all(center <= line.max(0) + 1e-9), (line, center))
        # A thin but real polygon keeps its area centroid.
        sliver = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1e-3], [0.0, 1e-3]])
        np.testing.assert_allclose(cell_center(sliver), [500.0, 5e-4])

    def test_zero_weight_nodes_come_last_without_a_floor(self):
        order = weighted_order(np.random.default_rng(4), 4, np.array([0, 1, -2, 4]))
        self.assertCountEqual(order[:2], [1, 3])
        self.assertCountEqual(order[2:], [0, 2])

    def test_uniform_floor_and_zero_total_both_give_uniform_sampling(self):
        uniform = weighted_order(np.random.default_rng(1), 4, np.zeros(4))
        floored = weighted_order(np.random.default_rng(1), 4, np.array([0, 1, 0, 4]), floor=1)
        np.testing.assert_array_equal(uniform, floored)
        self.assertCountEqual(uniform, range(4))


class TestOrderAndCenterValues(unittest.TestCase):
    def first_two(self, weights, floor, draws=6000):
        rng = np.random.default_rng(17)
        orders = np.array([weighted_order(rng, len(weights), np.array(weights), floor=floor)[:2] for _ in range(draws)])
        first = np.bincount(orders[:, 0], minlength=len(weights)) / draws
        return first, orders

    def test_weighted_order_draws_first_nodes_with_the_stated_probabilities(self):
        first, orders = self.first_two([1., 2., 7.], floor=0)
        np.testing.assert_allclose(first, [0.1, 0.2, 0.7], atol=0.02)
        # Sampling without replacement: after node 2, node 1 follows with probability 2 / 3.
        after_heaviest = orders[orders[:, 0] == 2, 1]
        self.assertAlmostEqual(np.mean(after_heaviest == 1), 2 / 3, delta=0.03)

    def test_floor_mixes_the_weights_with_a_uniform_share(self):
        # (1 - 0.3) * w / sum(w) + 0.3 / 3
        first, _ = self.first_two([1., 2., 7.], floor=0.3)
        np.testing.assert_allclose(first, [0.17, 0.24, 0.59], atol=0.02)
        zero_weight, _ = self.first_two([0., 1., 1.], floor=0.3)
        np.testing.assert_allclose(zero_weight, [0.1, 0.45, 0.45], atol=0.02)

    def test_polygon_center_is_the_area_centroid_of_asymmetric_shapes(self):
        triangle = [[0, 0], [4, 0], [0, 3]]
        np.testing.assert_allclose(cell_center(triangle), [4 / 3, 1])
        np.testing.assert_allclose(cell_center(triangle[::-1]), [4 / 3, 1])
        # An L shape: squares [0, 2] x [0, 1] (area 2) and [0, 1] x [1, 2] (area 1).
        l_shape = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]
        np.testing.assert_allclose(cell_center(l_shape), [(2 * 1 + 1 * 0.5) / 3, (2 * 0.5 + 1 * 1.5) / 3])
        np.testing.assert_allclose(cell_center(np.array(l_shape) + [10, -5]), [10 + 2.5 / 3, -5 + 2.5 / 3])
