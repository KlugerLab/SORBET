from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from SORBET.baselines import Prior, Pseudobulk, ShuffledCells, SubgraphLinear, load_graphs, run_splits, write_perf
from SORBET.baselines.evaluation import n_parameters, write_train
from SORBET.data_handling import dump_omicsgraph
from SORBET.learning import create_data_split_record
from SORBET.test.baselines._fixtures import chain_graph, signal_graphs


class TestGraphFiles(unittest.TestCase):
    def test_load_graphs_supports_sorted_discovery_and_explicit_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            graphs = {"b": chain_graph([[8, 4], [9, 4]], 1), "a": chain_graph([[1, 4], [2, 4]], 0)}
            dump_omicsgraph(graphs["b"], root / "b.hdf5")
            dump_omicsgraph(graphs["a"], root / "a.h5py")
            (root / "notes.txt").touch()

            loaded = load_graphs(root)
            self.assertEqual(list(loaded), ["a", "b"])
            self.assertEqual(list(load_graphs(root, ["b", "a"])), ["b", "a"])
            for key, graph in loaded.items():
                np.testing.assert_array_equal(graph.get_node_data()[1], graphs[key].get_node_data()[1])
                self.assertEqual(graph.graph_label.item(), graphs[key].graph_label[0])


class TestBaselineReports(unittest.TestCase):
    def test_parameter_count_includes_trainable_networks_and_wrapped_logistic_models(self):
        graphs = signal_graphs()
        prior = Prior().fit(graphs)
        model = ShuffledCells(Pseudobulk(pooling=["mean", "max"])).fit(graphs)
        self.assertIsNone(n_parameters(prior))
        self.assertEqual(n_parameters(model), 5)

        with torch.random.fork_rng(devices=[]):
            network = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
        network[1].requires_grad_(False)
        estimator = SimpleNamespace(network_=network, _ignored_=network, unfitted=network)
        self.assertEqual(n_parameters(estimator), 9)

    def test_json_reports_handle_one_class_and_clip_extreme_training_probabilities(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "perf"
            write_perf(path, 0, [7, 8], [1, 1], [0.5, 0.8], [("7.pt", 0), "8.pt"], [1, 1], [0.4, 0.9])
            score, instances = json.loads((path / "split_0.json").read_text(encoding="utf-8"))
            self.assertEqual(score, [["7", "8"], [1, 1], [0.5, 0.8], None])
            self.assertEqual(instances, [[["7.pt", 0], "8.pt"], [1, 1], [0.4, 0.9], None])

            write_train(path, 0, [0, 1], [1, 0], Prior())
            record = json.loads((path / "train_0.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(record["train_data_loss"], -np.log(1e-6))
            self.assertEqual(record["train_auroc"], 0)
            self.assertIsNone(record["n_parameters"])
            self.assertEqual(record["solver"], "Prior")


class TestRunSplits(unittest.TestCase):
    def setUp(self):
        self.graphs = dict(zip("abcd", signal_graphs()))
        self.graphs["e"] = chain_graph([[0, 4], [1, 4]], 0, first_id=500)
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        create_data_split_record([(["a", "excluded", "c"], ["b"], ["e", "excluded", "d"])], self.root / "repeat_2")
        create_data_split_record([(["b"], ["a"], ["e"])], self.root / "repeat_10")

    def read_report(self, repeat, run, filename):
        return json.loads(
            (self.root / f"repeat_{repeat}" / "perf" / run / filename).read_text(encoding="utf-8"),
        )

    def test_prior_uses_train_plus_validation_and_copies_graph_scores_to_instance_slot(self):
        estimator = Prior()
        result = run_splits(estimator, self.graphs, self.root, "prior", exclude_graphs=["excluded"], verbose=False)

        self.assertEqual(list(result), [2, 10])
        np.testing.assert_allclose(result[2], [0.5])
        np.testing.assert_array_equal(result[10], [np.nan])
        expected = [["d", "e"], [1, 0], [1 / 3, 1 / 3], 0.5]
        self.assertEqual(self.read_report(2, "prior", "split_0.json"), [expected, expected])
        self.assertIsNone(self.read_report(10, "prior", "split_0.json")[0][3])
        train = self.read_report(2, "prior", "train_0.json")
        self.assertAlmostEqual(train["train_data_loss"], -(np.log(1 / 3) + 2 * np.log(2 / 3)) / 3)
        self.assertFalse(hasattr(estimator, "rate_"))

    def test_selected_repeat_keeps_instance_ids_aligned_after_graph_exclusions(self):
        baseline = SubgraphLinear(n_hops=1, n_subgraphs=2, train_draws=1, test_draws=2)
        with redirect_stdout(StringIO()) as log:
            result = run_splits(
                baseline, self.graphs, self.root, "subgraph", repeats=[2], exclude_graphs=["excluded"],
            )

        self.assertEqual(result, {2: [1.0]})
        self.assertFalse((self.root / "repeat_10" / "perf" / "subgraph").exists())
        self.assertIn("repeat_2: mean split AUROC 1.000", log.getvalue())
        self.assertIn("subgraph: mean split AUROC 1.000", log.getvalue())
        graph_score, instances = self.read_report(2, "subgraph", "split_0.json")
        self.assertEqual(graph_score[0], ["d", "e"])
        self.assertEqual(graph_score[1], [1, 0])
        self.assertEqual([graph for graph, _ in instances[0]], ["d.pt"] * 4 + ["e.pt"] * 4)
        self.assertEqual(instances[1], [1] * 4 + [0] * 4)
        for _, anchor in instances[0]:
            self.assertIsInstance(anchor, int)
        np.testing.assert_allclose(graph_score[2], np.mean(np.asarray(instances[2]).reshape(2, 4), axis=1))
        train = self.read_report(2, "subgraph", "train_0.json")
        self.assertEqual(train["n_parameters"], 3)
        self.assertEqual(train["solver"], "SubgraphLinear")

    def test_fold_without_test_graphs_writes_an_empty_record_and_nan(self):
        create_data_split_record([(["a", "c"], ["b"], ["excluded"])], self.root / "repeat_3")
        result = run_splits(Prior(), self.graphs, self.root, "prior", repeats=[3], exclude_graphs=["excluded"], verbose=False)

        np.testing.assert_array_equal(result[3], [np.nan])
        self.assertEqual(self.read_report(3, "prior", "split_0.json"), [[[], [], [], None], [[], [], [], None]])
        self.assertFalse((self.root / "repeat_3" / "perf" / "prior" / "train_0.json").exists())

    def test_rerun_removes_fold_files_of_an_earlier_fit_and_keeps_other_files(self):
        from SORBET.baselines.evaluation import clear_run

        run = self.root / "repeat_2" / "perf" / "prior"
        with redirect_stdout(StringIO()):
            run_splits(Prior(), self.graphs, self.root, "prior", repeats=[2], exclude_graphs=["excluded"])
        # A fold of an earlier fit that the split no longer has, and a file that is not a fold file.
        (run / "split_7.json").write_text("[]")
        (run / "train_7.json").write_text("{}")
        (run / "args.json").write_text("{}")
        with redirect_stdout(StringIO()):
            run_splits(Prior(), self.graphs, self.root, "prior", repeats=[2], exclude_graphs=["excluded"])

        self.assertFalse((run / "split_7.json").exists())
        self.assertFalse((run / "train_7.json").exists())
        self.assertTrue((run / "args.json").exists())
        self.assertTrue((run / "split_0.json").exists())
        self.assertEqual(clear_run(str(self.root / "repeat_2" / "perf" / "no_such_run")), 0)
        removed = clear_run(str(run), patterns=("split_*.json",))
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(list(run.glob("split_*.json")))
        self.assertTrue(list(run.glob("train_*.json")))

    def test_fold_auroc_is_nan_for_one_class_and_the_auroc_otherwise(self):
        from SORBET.baselines.evaluation import fold_auroc

        self.assertTrue(np.isnan(fold_auroc([1, 1], [0.2, 0.9])))
        self.assertEqual(fold_auroc([0, 1, 1], [0.1, 0.8, 0.7]), 1.0)
        self.assertEqual(np.nanmean([fold_auroc([1, 1], [0.2, 0.9]), fold_auroc([0, 1], [0.9, 0.1])]), 0.0)
