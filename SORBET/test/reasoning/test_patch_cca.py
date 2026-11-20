import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from SORBET.learning import SGCSorbet
from SORBET.reasoning import patch_cca
from SORBET.test.learning._training_fixture import CPU, training_graphs


class TestPatchCCAInputs(unittest.TestCase):
    def test_fold_assignment_is_reproducible_and_balanced(self):
        labels = np.array([0] * 5 + [1] * 5 + [2] * 2)
        ids = [str(i) for i in range(len(labels))]
        folds = patch_cca.assign_graph_folds(ids, labels, 3, seed=8)
        np.testing.assert_array_equal(folds, patch_cca.assign_graph_folds(ids, labels, 3, seed=8))
        np.testing.assert_array_equal(np.bincount(folds), [4, 4, 4])
        for label in np.unique(labels):
            sizes = np.bincount(folds[labels == label], minlength=3)
            self.assertLessEqual(np.ptp(sizes), 1)

    def test_expression_groups_cluster_standardized_profiles_with_or_without_pca(self):
        profiles = np.repeat([[-3., -2.], [3., 2.]], 10, axis=0)
        model = SimpleNamespace(input_mean=torch.tensor([0., 0.]), input_sd=torch.tensor([2., 1.]))
        graphs = SimpleNamespace(graphs={"sample.pt": SimpleNamespace(x=torch.tensor(profiles))})
        for n_pcs in (1, 2):
            with self.subTest(n_pcs=n_pcs):
                result = patch_cca.expression_clusters(model, graphs, ["sample.pt"], k=2, n_pcs=n_pcs, max_fit_cells=15)
                clusters = result["sample.pt"]
                self.assertTrue(np.all(clusters[:10] == clusters[0]))
                self.assertTrue(np.all(clusters[10:] == clusters[-1]))
                self.assertNotEqual(clusters[0], clusters[-1])

    def test_cell_type_codes_follow_vertex_order_and_unassigned_cells_stay_fixed(self):
        graphs = SimpleNamespace(vertex_ids={"sample.pt": np.array([b"5", b"1", b"4", b"2", b"8", b"3"])})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "types.csv"
            path.write_text("graph,vertex,state\nsample,1,T\nsample,2,T\nsample,4,unassigned\nsample,8,B\n", encoding="utf-8")
            codes = patch_cca.load_cell_types(path, graphs, ["sample.pt"])["sample.pt"]
            np.testing.assert_array_equal(codes, [-1, 1, -1, 1, 0, -1])
            path.write_text("graph,vertex,other\nsample,1,T\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "needs a type or state column"):
                patch_cca.load_cell_types(path, graphs, ["sample.pt"])

        perm = patch_cca.within_group_permutation(codes, np.random.default_rng(2))
        np.testing.assert_array_equal(codes[perm], codes)
        np.testing.assert_array_equal(perm[codes < 0], np.flatnonzero(codes < 0))
        self.assertCountEqual(perm, range(len(codes)))

    def test_kept_components_caps_selection_and_can_return_all(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scca_selection.json"
            self.assertEqual(patch_cca.kept_components(directory, 5), 5)
            path.write_text(json.dumps({"n_kept": 3}), encoding="utf-8")
            self.assertEqual(patch_cca.kept_components(directory, 5), 3)
            self.assertEqual(patch_cca.kept_components(directory, 2), 2)
            self.assertEqual(patch_cca.kept_components(directory, 5, all_components=True), 5)


class TestPatchCCAPairs(unittest.TestCase):
    def setUp(self):
        self.graphs = training_graphs()
        self.ids = ["g0.pt", "g1.pt", "g2.pt"]
        with torch.random.fork_rng(devices=[]):
            self.model = SGCSorbet(
                2, hops=0, stats=["mean"], input_mean=[1, 1], input_sd=[2, 1], random_seed=4,
            ).eval()

    def test_pairs_use_each_cell_once_across_draws_and_recompute_after_permutation(self):
        key = self.ids[0]
        perm = np.array([3, 1, 2, 0])
        x, y, pairs = patch_cca.graph_pairs(self.model, self.graphs, key, [0, 1], CPU, perm=perm)
        np.testing.assert_allclose(x, [[1, 0], [0, 0], [0.5, 0], [-0.5, 0]])
        expected_y, expected_m = [], []
        for draw in (0, 1):
            assign = self.graphs.get(key, draw).assign_1.numpy()
            masks = np.eye(assign.max() + 1)[assign].T
            expected_m.append(masks / 2)
            expected_y.extend((masks @ x) / masks.sum(1, keepdims=True))
        np.testing.assert_array_equal(pairs.toarray(), np.vstack(expected_m))
        np.testing.assert_allclose(np.asarray(pairs.sum(0)).ravel(), np.ones(len(x)))
        np.testing.assert_allclose(y, np.asarray(expected_y) / np.sqrt(1 + self.model.norm.eps), rtol=1e-6)

    def test_fold_statistics_pool_within_graphs_and_validate_nonempty_folds(self):
        args = (self.model, self.graphs, self.ids, np.array([0, 0, 1]))
        global_stats = patch_cca.fold_statistics(*args, 2, [0, 1], CPU, center="global")
        groups = {key: np.array([0, 0, 0, -1]) for key in self.ids}
        within = patch_cca.fold_statistics(*args, 2, [0, 1], CPU, groups=groups, rng=np.random.default_rng(4))
        self.assertEqual([s.n for s in within], [8, 4])
        np.testing.assert_allclose(global_stats[0].mean_x, within[0].mean_x)
        self.assertGreater(global_stats[0].Mxx[0, 0], within[0].Mxx[0, 0])
        with self.assertRaisesRegex(AssertionError, "fold without graphs"):
            patch_cca.fold_statistics(*args, 3, [0], CPU)

    def test_graph_variates_use_the_mean_patch_projection_per_cell(self):
        key = self.ids[0]
        cca = SimpleNamespace(canonical_weight_vectors=(np.array([[1, 0]]), np.array([[2, 0]])))
        result = patch_cca.graph_variates(cca, self.model, self.graphs, [key], [0, 1], CPU)[key]
        x, y, pairs = patch_cca.graph_pairs(self.model, self.graphs, key, [0, 1], CPU)
        np.testing.assert_allclose(result["u"][:, 0], x[:, 0])
        np.testing.assert_allclose(result["v"][:, 0], pairs.toarray().T @ (2 * y[:, 0]))
        patch, cell = pairs.nonzero()
        np.testing.assert_allclose(result["rho"], [np.corrcoef(x[cell, 0], 2 * y[patch, 0])[0, 1]])
        self.assertEqual(result["n_cells"], len(x))
