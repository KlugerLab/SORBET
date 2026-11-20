from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from SORBET.data_handling import OmicsGraph, dump_omicsgraph
from SORBET.learning import KernelSorbet, save_patch_model
from SORBET.reasoning.experiment_management import create_data_split_record
from SORBET.reasoning.model_loading import load_combined


class TestCombinedModel(unittest.TestCase):
    def test_load_rebuilds_dataset_with_overrides_and_checks_marker_order(self):
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            root = Path(directory)
            graphs = root / "graphs"
            graphs.mkdir()
            graph = OmicsGraph([9, 2], [(9, 2)], np.array([[10, 2], [20, 4]]), ["A", "B"], [1])
            dump_omicsgraph(graph, graphs / "sample.h5")
            locations = root / "locations.pkl"
            with locations.open("wb") as stream:
                pickle.dump({"sample": {9: [0, 0], 2: [3, 4]}}, stream)

            record = create_data_split_record(root / "reasoning")
            checkpoint = Path(record.model_dir) / "combined_model.pt"
            params = {"in_channel": 2, "bandwidths": [3.0], "stats": ["mean"]}
            model = KernelSorbet(**params)
            data_opts = dict(
                locations=str(locations), graphs_dirpath="old_path", normalization_key="non_normalized",
                graph=None, keep_edges=False, px_size=2.0, marker="none", anchor_raw=False, correct=None,
                partition=[3], partition_cache="none", anchor_floor=0, min_fragment=0, min_region_cells=0,
                partition_bank=1, model="sgc",
            )
            save_patch_model(checkpoint, model, KernelSorbet, params, data_opts=data_opts, seed=7, markers=["A", "B"])
            overrides = {"graphs_dirpath": str(graphs), "locations": None, "px_size": 3.0}

            with redirect_stdout(StringIO()):
                restored, dataset, info, restored_record = load_combined(root / "reasoning", torch.device("cpu"), overrides)
            self.assertFalse(restored.training)
            self.assertEqual(restored_record, record)
            self.assertEqual(info["data_opts"], data_opts)
            self.assertEqual(dataset.seed, 7)
            self.assertTrue(dataset.with_positions)
            np.testing.assert_array_equal(dataset.vertex_ids["sample.pt"], [9, 2])
            np.testing.assert_allclose(dataset.coords["sample.pt"], [[0, 0], [9, 12]])
            torch.testing.assert_close(restored.state_dict(), model.state_dict())

            save_patch_model(checkpoint, model, KernelSorbet, params, data_opts=data_opts, seed=7, markers=["B", "A"])
            with redirect_stdout(StringIO()), self.assertRaisesRegex(AssertionError, "other markers"):
                load_combined(root / "reasoning", torch.device("cpu"), overrides)
