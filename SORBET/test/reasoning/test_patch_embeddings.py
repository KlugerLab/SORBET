from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import expit
import torch

from SORBET.learning import ConvSorbet, KernelSorbet, SGCProjSorbet, SGCSorbet
from SORBET.reasoning.patch_embeddings import (
    column_blocks, column_names, compute_patch_model_embeddings, graph_of, load_embeddings, model_summary,
)
from SORBET.test.learning._training_fixture import CPU, training_graphs


class TestEmbeddingNames(unittest.TestCase):
    def test_graph_name_parser_supports_cell_patch_and_legacy_names(self):
        for suffix in ("_vertex_4", "_vertex4", "_d12_sg_9", "_sg_5", ""):
            self.assertEqual(graph_of("my_graph_01" + suffix), "my_graph_01")

    def test_column_names_follow_model_block_and_learned_unit_order(self):
        cases = [
            (SGCSorbet, dict(hops=1, ppr=True, aggregators=["max"]), ["own", "hop1", "ppr", "nbr_max"]),
            (KernelSorbet, dict(bandwidths=[2.5]), ["own", "k2.5um"]),
            (ConvSorbet, dict(layers=2, hidden=3), ["own", "layer1", "layer2"]),
            (SGCProjSorbet, dict(hops=1, hidden=3), ["own", "proj1"]),
            (SGCProjSorbet, dict(hops=1, hidden=3, project_input=True), ["proj0", "proj1"]),
        ]
        with torch.random.fork_rng(devices=[]):
            for cls, options, blocks in cases:
                with self.subTest(cls=cls, options=options):
                    model = cls(2, stats=["mean"], **options)
                    self.assertEqual(column_blocks(model), blocks)
                    expected = [
                        name
                        for block in blocks
                        for name in ([f"{block}|{i}" for i in range(3)] if block.startswith(("layer", "proj"))
                                     else [f"A|{block}", f"B|{block}"])
                    ]
                    self.assertEqual(column_names(model, [b"A", "B"]), expected)
                    summary = model_summary(model, [b"A", "B"])
                    np.testing.assert_array_equal(summary["columns"], expected)
                    np.testing.assert_array_equal(summary["mixture"], np.ones((len(expected), 1)))
                    with self.assertRaisesRegex(AssertionError, "marker names"):
                        column_names(model, ["A"])
        with self.assertRaisesRegex(ValueError, "Unknown model kind"):
            column_blocks(SimpleNamespace(config=lambda: ("unsupported",)))


class TestPatchEmbeddings(unittest.TestCase):
    def test_patch_and_cell_files_preserve_weights_coordinates_and_row_ids(self):
        dataset = training_graphs()
        key = "g1.pt"
        # Leave the last cell isolated while retaining its profile and coordinates.
        edges = dataset.graphs[key].edge_index
        dataset.graphs[key].edge_index = edges[:, (edges < 3).all(dim=0)]
        vertices = {key: [31, 12, 49, 6]}
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(2, hops=1, stats=["mean"], random_seed=3)
        with TemporaryDirectory() as directory:
            cell_path = Path(directory) / "results" / "cells.npz"
            patch_path = Path(directory) / "results" / "patches.npz"
            cells, patches = compute_patch_model_embeddings(
                model, dataset, vertices, ["A", "B"], ids=[key], draws=[1, 0], niche_hops=0, neighbourhood_hops=1,
                device=CPU, cell_ofpath=cell_path, sg_ofpath=patch_path, chunk=2,
            )
            for path, result in [(cell_path, cells), (patch_path, patches)]:
                restored = load_embeddings(path)
                self.assertEqual(set(restored), set(result))
                for name in result:
                    np.testing.assert_array_equal(restored[name], result[name])
                logits = restored["embeddings"].sum(axis=1) + restored["head_bias"]
                np.testing.assert_allclose(restored["predictions"], expit(logits), rtol=1e-6)

        np.testing.assert_array_equal(cells["vertices"], vertices[key])
        np.testing.assert_array_equal(cells["labels"], np.full(4, 1))
        np.testing.assert_array_equal(cells["subgraphs"], [f"g1_vertex_{i}" for i in range(4)])
        np.testing.assert_array_equal(cells["positions"], dataset.coords[key])
        np.testing.assert_array_equal(cells["graph_derived_columns"], ["A|hop1", "B|hop1"])
        np.testing.assert_array_equal(cells["neighbourhood_empty"], [False, False, False, True])
        np.testing.assert_allclose(cells["neighbourhood"][-1], [0, 0])

        for draw in (1, 0):
            sample = dataset.get(key, draw)
            assign = sample.assign_1.numpy()
            selected = patches["draws"] == draw
            np.testing.assert_array_equal(patches["subgraphs"][selected], [
                f"g1_d{draw}_sg_{i}" for i in range(sample.num_nodes_1)
            ])
            expected_centroids = [dataset.coords[key][assign == i].mean(0) for i in range(sample.num_nodes_1)]
            np.testing.assert_allclose(patches["centroids"][selected], expected_centroids)
            np.testing.assert_allclose(patches["mass"][selected], sample.patch_mass.numpy())
        np.testing.assert_array_equal(patches["draws_written"], [1, 0])

    def test_default_ids_are_sorted_and_neighborhood_metadata_is_optional(self):
        dataset = training_graphs()
        for key in list(dataset.graphs)[2:]:
            del dataset.graphs[key]
        dataset.graphs = dict(reversed(list(dataset.graphs.items())))
        vertex_ids = {key: np.arange(4) for key in dataset.graphs}
        with torch.random.fork_rng(devices=[]):
            model = SGCSorbet(2, hops=0, stats=["mean"])
        cells, _ = compute_patch_model_embeddings(
            model, dataset, vertex_ids, ["A", "B"], draws=[0], device=CPU,
        )
        np.testing.assert_array_equal(cells["graphs"], ["g0"] * 4 + ["g1"] * 4)
        self.assertNotIn("neighbourhood", cells)
        self.assertEqual(cells["niche_hops"].item(), 2)
