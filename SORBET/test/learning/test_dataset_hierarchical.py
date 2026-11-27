from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from SORBET.learning.dataset_hierarchical import HierarchicalGraphs, bank_tag


CPU = torch.device("cpu")


def chain_graph(positions, label):
    forward = torch.stack((torch.arange(len(positions) - 1), torch.arange(1, len(positions))))
    return Data(
        x=torch.tensor(positions, dtype=torch.float32)[:, None],
        edge_index=torch.cat((forward, forward.flip(0)), dim=1),
        y=torch.tensor([[label]]),
    )


class TestHierarchicalGraphs(unittest.TestCase):
    def setUp(self):
        x_positions = {"a.pt": [0, 1, 10, 11], "b.pt": [0, 10, 11]}
        self.coords = {key: np.column_stack((x, np.zeros(len(x)))) for key, x in x_positions.items()}
        self.graphs = {key: chain_graph(x, label) for label, (key, x) in enumerate(x_positions.items())}
        self.anchors = {"a.pt": np.array([1, 1, 3, 3]), "b.pt": np.zeros(3)}

    def make_dataset(self, **options):
        return HierarchicalGraphs(
            self.graphs, self.coords, [2, 20, 30], self.anchors,
            anchor_floor=0.2, min_fragment=0, min_region_cells=0, bank_size=2, **options,
        )

    def test_batch_matches_pyg_disjoint_union_and_preserves_patch_features(self):
        dataset = self.make_dataset()
        dataset.with_positions = True
        keys = ["b.pt", "a.pt"]
        draws = [1, 0]
        parts = [dataset.get(key, draw) for key, draw in zip(keys, draws)]
        for part in parts:
            self.assertEqual(part.n_levels, 3)
        dataset.patch_features = {
            (key, 0, draw): torch.full((part.num_nodes_1, 1), i + 1.0)
            for i, (key, draw, part) in enumerate(zip(keys, draws, parts))
        }

        direct = dataset.batch(keys, draws, CPU)
        reference = Batch.from_data_list(parts)
        for key in ("x", "edge_index", "batch", "y"):
            with self.subTest(key=key):
                torch.testing.assert_close(getattr(direct, key), getattr(reference, key))
        torch.testing.assert_close(direct.y, torch.tensor([1, 0]))
        kwargs = direct.hierarchy_kwargs()
        for key in (*parts[0].hierarchy_kwargs(), "pos"):
            with self.subTest(key=key):
                torch.testing.assert_close(kwargs[key], getattr(reference, key))
        torch.testing.assert_close(kwargs["patch_features"], torch.tensor([[1.0], [1.0], [2.0], [2.0]]))
        torch.testing.assert_close(kwargs["patch_mass"][:2].sort().values, torch.tensor([1 / 3, 2 / 3]))
        torch.testing.assert_close(kwargs["patch_mass"][2:].sort().values, torch.tensor([0.3, 0.7]))

        dataset.set_labels({"b.pt": 0})
        self.assertEqual(dataset.label("b.pt"), 0)
        torch.testing.assert_close(dataset.batch(keys, draws, CPU).y, torch.tensor([0, 0]))

    def test_banks_round_trip_through_disk_and_seed_changes_choose_new_bank(self):
        with TemporaryDirectory() as directory:
            dataset = self.make_dataset(cache_dirpath=directory)
            original = dataset.bank("a.pt")
            first_file, = Path(directory).glob("*.npz")
            self.assertIn("_s0_", first_file.name)
            self.assertNotIn("_v1", first_file.name)
            with patch("SORBET.learning.dataset_hierarchical.PARTITION_ALGORITHM_VERSION", 2):
                future = self.make_dataset(cache_dirpath=directory)
                self.assertNotEqual(Path(future._cache_fpath("a.pt")), first_file)
                self.assertFalse(Path(future._cache_fpath("a.pt")).exists())
            reopened = self.make_dataset(cache_dirpath=directory)
            with patch("SORBET.learning.dataset_hierarchical.build_hierarchy", side_effect=AssertionError("rebuilt bank")):
                cached = reopened.bank("a.pt")
            for expected, restored in zip(original, cached):
                for expected_level, restored_level in zip(expected, restored):
                    np.testing.assert_array_equal(expected_level, restored_level)

            dataset.batch(["a.pt"], [0], CPU)
            dataset.seed = 4
            self.assertEqual(dataset.seed, 4)
            dataset.batch(["a.pt"], [0], CPU)
            self.assertEqual(len(list(Path(directory).glob("*.npz"))), 2)
            self.assertTrue(any("_s4_" in path.name for path in Path(directory).glob("*.npz")))

    def test_fingerprint_includes_anchor_weights_only_when_set(self):
        with_anchors, without = self.make_dataset(), HierarchicalGraphs(
            self.graphs, self.coords, [2, 20, 30], None, anchor_floor=0.2, min_fragment=0, min_region_cells=0, bank_size=2,
        )
        key = "a.pt"
        self.assertEqual(without.fingerprint(key), without.fingerprint(key))
        self.assertNotEqual(without.fingerprint(key), with_anchors.fingerprint(key))
        changed = self.make_dataset()
        changed.anchor_weights = {**self.anchors, key: np.array([3, 3, 1, 1])}
        self.assertNotEqual(changed.fingerprint(key), with_anchors.fingerprint(key))

    def test_partition_edges_invalidate_banks_without_changing_model_edges(self):
        dataset = self.make_dataset()
        key = "a.pt"
        old_fingerprint = dataset.fingerprint(key)
        before = dataset.batch([key], [0], CPU)
        partition_edges = {key: torch.empty((2, 0), dtype=torch.long)}

        dataset.partition_edges = partition_edges
        after = dataset.batch([key], [0], CPU)

        self.assertIs(dataset.partition_edges, partition_edges)
        self.assertNotEqual(old_fingerprint, dataset.fingerprint(key))
        self.assertEqual(after.hierarchy_kwargs()["assign_1"].unique().numel(), 4)
        self.assertEqual(after.hierarchy_kwargs()["edge_index_1"].shape, (2, 0))
        torch.testing.assert_close(after.edge_index, before.edge_index)
        dataset.partition_edges = None
        self.assertEqual(dataset.fingerprint(key), old_fingerprint)
        torch.testing.assert_close(
            dataset.batch([key], [0], CPU).hierarchy_kwargs()["assign_1"],
            before.hierarchy_kwargs()["assign_1"],
        )

    def test_bank_tag_is_order_independent_but_depends_on_anchor_weights(self):
        args = ("native", [2, 20, 30], 0.2, 0, 0, 1.0, "locations.pkl")
        tag = bank_tag(*args, self.anchors)
        self.assertEqual(tag, bank_tag(*args, dict(reversed(list(self.anchors.items())))))
        self.assertNotEqual(tag, bank_tag(*args, {**self.anchors, "b.pt": np.ones(3)}))
        self.assertNotEqual(tag, bank_tag(*args))
