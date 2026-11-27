from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from SORBET.data_handling import OmicsGraph, dump_omicsgraph
from SORBET.learning.data_loading import (
    anchor_distribution,
    cell_features,
    fold_permuted_labels,
    load_dataset,
    project_inputs,
    rewire_edges,
    subsample_train,
)


def edge_set(edge_index):
    return set(map(tuple, edge_index.T.tolist()))


class TestLoadDataset(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.graph_dir = directory / "graphs"
        self.graph_dir.mkdir()
        self.location_file = directory / "locations.pkl"
        self.ids = [90, 20, 50, 10]
        self.locations = {
            name: dict(zip(self.ids, [[0, 0], [1, 0], [4, 0], [8, 0]]))
            for name in ("a", "b")
        }
        self.write_locations()
        self.write_graph("a", [0, 1, 0, 3], 0)
        self.write_graph("b", [0, 0, 0, 0], 1)
        self.opts = SimpleNamespace(
            locations=self.location_file, graphs_dirpath=self.graph_dir, learning_dirpath=directory,
            normalization_key="signal", graph=None, keep_edges=False, px_size=2.0, marker="none",
            anchor_raw=False, correct=None, partition=[20, 2], partition_cache="none",
            anchor_floor=0.1, min_fragment=0, min_region_cells=0, partition_bank=2, model="sgc",
        )

    def write_locations(self):
        with self.location_file.open("wb") as stream:
            pickle.dump(self.locations, stream)

    def write_graph(self, name, signal_anchor, label):
        graph = OmicsGraph(
            self.ids, list(zip(self.ids, self.ids[1:])),
            np.column_stack(([0, 2, 4, 6], [2, 2, 2, 2], [9, 9, 9, 9])),
            ["panel_A", "anchor", "constant"], label,
        )
        graph.set_node_data(np.column_stack(([0, 2, 4, 6], signal_anchor, [9, 9, 9, 9])), "signal")
        dump_omicsgraph(graph, self.graph_dir / f"{name}.h5")
        return graph

    def load(self, **changes):
        with redirect_stdout(StringIO()):
            return load_dataset(SimpleNamespace(**{**vars(self.opts), **changes}))

    def test_loads_in_row_order_and_can_use_separate_partition_edges(self):
        data = self.load(
            graph="radius:1", keep_edges=True, partition_graph="radius:1",
            marker="anchor", model="kern", partition_cache=None,
        )

        self.assertEqual(data.spacings, [2, 20])
        self.assertTrue(data.with_positions)
        self.assertEqual(Path(data.cache_dirpath).parent, self.opts.learning_dirpath / "partition_cache")
        self.assertEqual(data.markers, ["panel_A", "anchor", "constant"])
        np.testing.assert_array_equal(data.vertex_ids["a.pt"], self.ids)
        np.testing.assert_allclose(data.coords["a.pt"], [[0, 0], [2, 0], [8, 0], [16, 0]])
        np.testing.assert_allclose(data.anchor_weights["a.pt"], [0, 0.25, 0, 0.75])
        np.testing.assert_array_equal(data.anchor_weights["b.pt"], np.zeros(4))
        self.assertEqual(edge_set(data.partition_edges["a.pt"]), {(0, 1), (1, 0)})
        self.assertEqual(edge_set(data.graphs["a.pt"].edge_index), {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)})
        raw = self.load(marker="anchor", anchor_raw=True)
        np.testing.assert_allclose(raw.anchor_weights["a.pt"], np.full(4, 0.25))

    def test_correction_precedes_marker_drops_and_replacement_labels(self):
        drop_file = self.graph_dir.parent / "drop.txt"
        drop_file.write_text("# remove input\nA\n", encoding="utf-8")
        labels = self.graph_dir.parent / "labels.csv"
        labels.write_text("graph,label\na,1\nb,0\n", encoding="utf-8")

        data = self.load(correct="total", correct_markers=["A"], drop_markers_file=drop_file, label_file=labels)

        self.assertEqual(data.markers, ["anchor", "constant"])
        self.assertEqual([data.label(key) for key in ("a.pt", "b.pt")], [1, 0])
        # The pooled regression of anchor on panel_A has a slope of 0.2.
        torch.testing.assert_close(data.graphs["a.pt"].x[:, 0], torch.tensor([0.6, 1.2, -0.2, 2.4]))

    def test_correction_without_factor_markers_uses_every_marker(self):
        from SORBET.data_handling import fit_intensity_factor

        signal = {"a": [0, 1, 0, 3], "b": [0, 0, 0, 0]}
        raw = {k: np.column_stack(([0, 2, 4, 6], v, [9, 9, 9, 9])).astype(np.float64) for k, v in signal.items()}
        with redirect_stdout(StringIO()):
            transform, _ = fit_intensity_factor(np.vstack([raw["a"], raw["b"]]), "total", None)

        data = self.load(correct="total", correct_markers=None)
        selected = self.load(correct="total", correct_markers=["A"])

        for key in ("a", "b"):
            with self.subTest(graph=key):
                np.testing.assert_allclose(data.graphs[f"{key}.pt"].x.numpy(), transform(raw[key]), rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(data.graphs["a.pt"].x, selected.graphs["a.pt"].x))

    def test_projection_uses_global_standardization_and_suffix_matching(self):
        directions = self.graph_dir.parent / "directions.csv"
        directions.write_text("marker,first,second\nA,2,-1\nconstant,10,4\n", encoding="utf-8")

        result = self.load(project_file=directions)

        self.assertEqual(result.markers, ["proj:first", "proj:second"])
        standardized = (np.array([0, 2, 4, 6]) - 3) / np.sqrt(5)
        for graph in result.graphs.values():
            np.testing.assert_allclose(graph.x.numpy(), np.column_stack((2 * standardized, -standardized)), rtol=1e-6)
        with self.assertRaisesRegex(AssertionError, "replaces the expression"):
            self.load(project_file=directions, features="geometry")

    def test_alternative_features_keep_graph_and_type_rows_aligned(self):
        types = self.graph_dir.parent / "types.csv"
        types.write_text("graph,vertex,state\na,20,B\na,90,unassigned\na,10,T\nb,90,T\n", encoding="utf-8")

        typed = self.load(features="types", cell_types=types)
        geometry = self.load(features="geometry")

        self.assertEqual(typed.markers, ["type:B", "type:T"])
        torch.testing.assert_close(typed.graphs["a.pt"].x, torch.tensor([[0, 0], [1, 0], [0, 0], [0, 1.0]]))
        self.assertEqual(geometry.markers, ["log_degree", "log_density_25um", "log_nn6_distance"])
        np.testing.assert_allclose(
            geometry.graphs["a.pt"].x.numpy(),
            np.log([[2, 4, 26 / 3], [3, 4, 22 / 3], [3, 4, 22 / 3], [2, 4, 38 / 3]]),
            rtol=1e-6,
        )
        torch.testing.assert_close(typed.graphs["a.pt"].edge_index, geometry.graphs["a.pt"].edge_index)

    def test_nulls_keep_spatial_partitions_and_are_reproducible(self):
        original = self.load()
        shuffled = self.load(null="shuffle_cells", null_seed=3)
        repeated = self.load(null="shuffle_cells", null_seed=3)
        rewired = self.load(null="rewire", null_seed=3)

        for key, graph in original.graphs.items():
            shuffled_x = shuffled.graphs[key].x
            self.assertCountEqual(shuffled_x.tolist(), graph.x.tolist())
            torch.testing.assert_close(shuffled_x, repeated.graphs[key].x)
            torch.testing.assert_close(shuffled.graphs[key].edge_index, graph.edge_index)
            torch.testing.assert_close(rewired.partition_edges[key], graph.edge_index)
            np.testing.assert_array_equal(rewired.bank(key)[0][0], original.bank(key)[0][0])
            torch.testing.assert_close(rewired.graphs[key].edge_index[0].bincount(), graph.edge_index[0].bincount())

    def test_loader_rejects_missing_markers_and_bad_coordinates(self):
        for changes, error in [
            ({"normalization_key": "absent"}, "no node data key"),
            ({"drop_markers": ["absent"]}, "no marker matches"),
            ({"correct": "total", "correct_markers": ["absent"]}, "no marker matches"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(AssertionError, error):
                self.load(**changes)
        self.locations["a"][90] = [np.nan, 0]
        self.write_locations()
        with self.assertRaisesRegex(AssertionError, "non-finite coordinates"):
            self.load()
        del self.locations["a"][90]
        self.write_locations()
        with self.assertRaisesRegex(AssertionError, "cells without coordinates"):
            self.load()

    def test_anchor_distribution_falls_back_to_metadata_and_clips_negatives(self):
        graph = self.write_graph("a", [0, 1, 0, 3], 0)
        graph.set_node_data(np.array([[-2], [1], [3], [0]]), "metadata", ["stain"])

        np.testing.assert_allclose(anchor_distribution(graph, "stain", "signal"), [0, 0.25, 0.75, 0])


class TestLoadingHelpers(unittest.TestCase):
    def test_types_accepts_bytes_vertex_ids_and_a_type_column(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / "types.csv"
            path.write_text("graph,vertex,type\na,9,T\n", encoding="utf-8")
            values, markers = cell_features("types", {"a.pt": None}, {}, {"a.pt": np.array([b"9", b"0"])}, path)
        self.assertEqual(markers, ["type:T"])
        np.testing.assert_array_equal(values["a.pt"], [[1], [0]])

    def test_projection_rejects_repeated_missing_and_malformed_markers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "directions.csv"
            for content, error in [
                ("marker,d\nA,1\npanel_A,2\n", "same input marker"),
                ("marker,d\nB,1\n", "markers not in the inputs"),
                ("direction\n1\n", "needs a marker column"),
            ]:
                with self.subTest(error=error), self.assertRaisesRegex(AssertionError, error):
                    path.write_text(content, encoding="utf-8")
                    project_inputs({}, ["panel_A"], path)

    def test_rewiring_a_path_preserves_degrees_without_self_edges(self):
        path = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        rewired = rewire_edges(path, 4, seed=2, swaps_per_edge=1)
        self.assertEqual(rewired.shape, path.shape)
        torch.testing.assert_close(rewired[0].bincount(), path[0].bincount())
        pairs = edge_set(rewired)
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(a != b and (b, a) in pairs for a, b in pairs))
        self.assertEqual(edge_set(rewire_edges(path, 4, seed=2, swaps_per_edge=0)), edge_set(path))

    def test_training_subsample_keeps_minimum_per_class_and_input_order(self):
        ids = list("abcdefghij")
        labels = [0] * 5 + [1] * 4 + [2]
        subset = subsample_train(ids, labels, fraction=0.1, seed=9)

        self.assertEqual(Counter(labels[ids.index(key)] for key in subset), {0: 2, 1: 2, 2: 1})
        self.assertEqual(subset, [key for key in ids if key in subset])
        self.assertEqual(subset, subsample_train(ids, labels, fraction=0.1, seed=9))

    def test_label_permutation_preserves_fold_counts_and_rejects_overlap(self):
        labels = dict(zip("abcdef", [0, 0, 1, 0, 1, 1]))
        folds = [list("abc"), list("de")]
        shuffled = fold_permuted_labels(labels, folds, seed=11)

        self.assertCountEqual(shuffled.keys(), "abcde")
        for fold in folds:
            self.assertCountEqual([shuffled[key] for key in fold], [labels[key] for key in fold])
        with self.assertRaisesRegex(AssertionError, "disjoint"):
            fold_permuted_labels(labels, [["a", "b"], ["b", "c"]], seed=11)


class TestNullAndSubsampleSizes(unittest.TestCase):
    def ring(self, n):
        nodes = torch.arange(n)
        forward = torch.stack([nodes, (nodes + 1) % n])
        return torch.cat([forward, forward.flip(0)], 1)

    def test_rewiring_requests_swaps_per_edge_times_the_edge_count(self):
        from unittest.mock import patch
        import networkx as nx

        calls = []
        real = nx.double_edge_swap

        def record(graph, nswap, max_tries, seed):
            calls.append((graph.number_of_edges(), nswap, max_tries, seed))
            return real(graph, nswap=nswap, max_tries=max_tries, seed=seed)

        with patch.object(nx, "double_edge_swap", record):
            rewire_edges(self.ring(40), 40, seed=3, swaps_per_edge=0.5)
            rewire_edges(self.ring(40), 40, seed=4, swaps_per_edge=0.5)
            unchanged = rewire_edges(self.ring(40), 40, seed=3, swaps_per_edge=0)
            single = rewire_edges(torch.tensor([[0, 1], [1, 0]]), 2, seed=3)

        self.assertEqual([call[:3] for call in calls], [(40, 20, 2000), (40, 20, 2000)])
        self.assertNotEqual(calls[0][3], calls[1][3])
        self.assertTrue(all(isinstance(call[3], int) for call in calls))
        self.assertEqual(edge_set(unchanged), edge_set(self.ring(40)))
        self.assertEqual(edge_set(single), {(0, 1), (1, 0)})

    def test_rewiring_replaces_most_edges_at_the_default_and_few_at_a_small_rate(self):
        original = edge_set(self.ring(200))
        kept = lambda rate: len(edge_set(rewire_edges(self.ring(200), 200, seed=1, swaps_per_edge=rate)) & original) / 400
        self.assertLess(kept(10), 0.1)
        self.assertTrue(0.6 < kept(0.1) < 0.95)   # about exp(-0.2) = 0.82

    def test_subsample_sizes_follow_the_fraction_with_a_floor_of_two(self):
        ids = [f"g{i}" for i in range(17)]
        labels = [0] * 10 + [1] * 6 + [2]
        count = lambda kept: Counter(labels[ids.index(key)] for key in kept)

        half = subsample_train(ids, labels, 0.5, seed=2)
        self.assertEqual(count(half), {0: 5, 1: 3, 2: 1})   # a class with one graph keeps it
        self.assertEqual(half, [key for key in ids if key in half])
        self.assertEqual(count(subsample_train(ids, labels, 0.05, seed=2)), {0: 2, 1: 2, 2: 1})
        self.assertEqual(subsample_train(ids, labels, 1.0, seed=2), ids)
        self.assertNotEqual(half, subsample_train(ids, labels, 0.5, seed=3))
