from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from SORBET.data_handling.graph_model import OmicsGraph, dump_omicsgraph, graph_files, load_omicsgraph


class TestOmicsGraph(unittest.TestCase):
    def setUp(self):
        self.graph = OmicsGraph(
            [30, 99, 10, 20],
            [(30, 10), (10, 20)],
            np.array([[3], [99], [1], [2]]),
            ["marker"],
            [1],
            (["area"], np.array([[300], [990], [100], [200]])),
        )

    def test_removing_an_isolate_keeps_marker_rows_aligned(self):
        self.assertEqual(self.graph.get_vertices(), [30, 10, 20])
        for marker, expected in [("marker", [2, 3]), ("area", [200, 300])]:
            with self.subTest(marker=marker):
                nodes, values = self.graph.get_marker(marker, nodes=[20, 30])
                self.assertEqual(nodes, [20, 30])
                np.testing.assert_array_equal(values, expected)

    def test_neighborhood_includes_target_only_after_the_first_hop(self):
        self.assertEqual(set(self.graph.get_khop_neighborhood(30, 1)), {10})
        self.assertEqual(set(self.graph.get_khop_neighborhood(30, 2)), {30, 10, 20})

    def test_neighborhood_stops_when_the_component_is_exhausted(self):
        # The component {30, 10, 20} is covered after two hops: more hops add nothing.
        for k in (3, 6):
            with self.subTest(k=k):
                self.assertEqual(set(self.graph.get_khop_neighborhood(30, k)), {30, 10, 20})

    def test_hdf5_round_trip_preserves_node_data_and_label_shape(self):
        self.graph.set_node_data(np.array([[0.3], [0.1], [0.2]]), "scaled", ["scaled_marker"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.h5"
            graph = self.graph
            for _ in range(2):
                dump_omicsgraph(graph, path)
                graph = load_omicsgraph(path)

        self.assertEqual(graph.vertices, [30, 10, 20])
        self.assertEqual({frozenset(edge) for edge in graph.graph.edges}, {frozenset((30, 10)), frozenset((10, 20))})
        np.testing.assert_array_equal(graph.graph_label, [[1]])
        self.assertCountEqual(graph.get_node_data_types(), self.graph.get_node_data_types())
        for key in self.graph.get_node_data_types():
            with self.subTest(key=key):
                names, values = graph.get_node_data(key)
                expected_names, expected_values = self.graph.get_node_data(key)
                self.assertEqual(names, expected_names)
                np.testing.assert_array_equal(values, expected_values)

    def test_marker_lookup_by_key_uses_vertex_order(self):
        self.graph.set_node_data(np.array([[6], [2], [4]]), "doubled")
        nodes, values = self.graph.get_marker("marker", node_mask_key="doubled")

        self.assertEqual(nodes, [30, 10, 20])
        np.testing.assert_array_equal(values, [6, 2, 4])
        with self.assertRaisesRegex(ValueError, "metadata or unnormalized"):
            self.graph.get_marker("missing")
        with self.assertRaisesRegex(ValueError, "not in node data doubled"):
            self.graph.get_marker("missing", node_mask_key="doubled")

    def test_loading_a_file_with_cells_and_no_edge_is_refused(self):
        import h5py

        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.h5"
            dump_omicsgraph(self.graph, path)
            with h5py.File(path, "r+") as stream:
                del stream["edges"]
                stream.create_dataset("edges", data=np.empty((0, 2), dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "3 cells and no edge"):
                load_omicsgraph(path)

    def test_hdf5_graph_without_metadata_round_trips(self):
        graph = OmicsGraph([2, 1], [(2, 1)], np.array([[5], [7]]), ["a"], 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.h5"
            dump_omicsgraph(graph, path)
            restored = load_omicsgraph(path)

        self.assertIsNone(restored.get_node_data("metadata"))
        np.testing.assert_array_equal(restored.get_node_data()[1], [[5], [7]])


class TestGraphFiles(unittest.TestCase):
    def test_graph_files_filters_extensions_and_sorts_names(self):
        with TemporaryDirectory() as directory:
            for name in ("c.h5", "b.hdf5", "a.h5py", "notes.txt", ".hidden.h5"):
                (Path(directory) / name).touch()
            self.assertEqual(graph_files(directory), ["a.h5py", "b.hdf5", "c.h5"])

    def test_graph_files_rejects_missing_and_duplicate_graph_ids(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "no OmicsGraph files"):
                graph_files(directory)
            for name in ("sample.h5", "sample.hdf5"):
                (Path(directory) / name).touch()
            with self.assertRaisesRegex(AssertionError, "graph ids repeated"):
                graph_files(directory)


class TestFileDigest(unittest.TestCase):
    def test_digest_is_the_sha256_of_the_content_whatever_the_name(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from SORBET.data_handling import file_digest

        with TemporaryDirectory() as tmp:
            content = bytes(range(256)) * 9000  # more than one 1 MB chunk
            first, second = Path(tmp) / "a.bin", Path(tmp) / "b.bin"
            first.write_bytes(content)
            second.write_bytes(content)
            self.assertEqual(file_digest(str(first)), hashlib.sha256(content).hexdigest())
            self.assertEqual(file_digest(first), file_digest(second))
            second.write_bytes(content[:-1] + b"\x00")
            self.assertNotEqual(file_digest(first), file_digest(second))

