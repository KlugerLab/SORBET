from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from SORBET.learning.models import ConvSorbet, SGCProjSorbet, SGCSorbet, SGCSorbetFast, SGCStatisticsCache
from SORBET.learning.train_hierarchical import predict_hierarchical, train_hierarchical_model
from SORBET.learning.train_sgc import (
    _held_out_loss,
    _smooth,
    fit_calibration,
    fit_sgc_crossfit,
    inner_folds,
    input_standardization,
    l2_from_C,
    load_patch_model,
    predict_sgc_fast,
    save_patch_model,
    score_graph,
    train_sgc_fast,
)
from SORBET.test.learning._training_fixture import CPU, training_graphs


class TestSGCTraining(unittest.TestCase):
    def setUp(self):
        self.graphs = training_graphs()
        self.train_ids = list(self.graphs.graphs)[:4]
        self.test_ids = list(self.graphs.graphs)[4:]
        self.params = {"in_channel": 2, "hops": 1, "stats": ["mean"], "random_seed": 9}

    def test_standardization_and_regularization_use_requested_graphs(self):
        mean, sd = input_standardization(self.graphs, ["g1.pt"])
        np.testing.assert_allclose(mean, [2.5, 1])
        np.testing.assert_allclose(sd, [np.sqrt(5 / 3), 1e-8])
        np.testing.assert_allclose(input_standardization(self.graphs)[0], [4, 1])
        self.assertEqual(l2_from_C(0.5, self.graphs, ["g1.pt"], c_draws=2), 1 / 6)

    def test_inner_folds_clip_fold_count_and_preserve_class_membership(self):
        keys = list("abcde")
        labels = dict(zip(keys, [0, 1, 0, 1, 0]))
        folds = inner_folds(keys, list(labels.values()), 5, np.random.default_rng(0))

        self.assertEqual(len(folds), 2)
        self.assertCountEqual([key for fold in folds for key in fold], keys)
        self.assertTrue(all({labels[key] for key in fold} == {0, 1} for fold in folds))
        with self.assertRaisesRegex(AssertionError, "binary labels"):
            inner_folds(keys, [0, 0, 0, 0, 1], 2, np.random.default_rng(0))

    def test_cached_training_and_prediction_match_uncached_entry_points(self):
        callbacks = []

        def stop_after_two(epoch, model):
            self.assertFalse(model.training)
            callbacks.append(epoch)
            return epoch == 2

        with torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()) as log:
            slow, slow_losses = train_hierarchical_model(
                SGCSorbet, self.params, self.graphs, self.train_ids, epochs=2,
                batch_size=2, device=CPU,
            )
            fast, fast_losses = train_sgc_fast(
                SGCSorbetFast, self.params, self.graphs, self.train_ids, epochs=5,
                batch_size=2, device=CPU, print_step=1, callback=stop_after_two,
            )

        self.assertEqual(callbacks, [1, 2])
        self.assertFalse(fast.training)
        self.assertIn("Epoch 2: loss", log.getvalue())
        np.testing.assert_allclose(fast_losses, slow_losses, rtol=1e-6, atol=1e-7)
        cache = SGCStatisticsCache(self.graphs, CPU)
        expected = predict_hierarchical(slow, self.graphs, self.test_ids, test_draws=2, device=CPU)
        actual = predict_sgc_fast(fast, cache, self.test_ids, test_draws=2, batch_size=1)
        for index in (0, 1, 3, 4):
            self.assertEqual(actual[index], expected[index])
        for index in (2, 5, 6):
            np.testing.assert_allclose(actual[index], expected[index], rtol=1e-6, atol=1e-7)
        for ablate in (False, True):
            key = self.test_ids[0]
            cached = score_graph(fast, self.graphs, key, [0, 1], CPU, cache, ablate)
            direct = score_graph(fast, self.graphs, key, [0, 1], CPU, ablate=ablate)
            torch.testing.assert_close(cached, direct)
            self.assertEqual("ablated" in cached[0], ablate)
        with self.assertRaisesRegex(AssertionError, "bank of 2"):
            predict_sgc_fast(fast, cache, self.test_ids, test_draws=3)

    def test_crossfit_calibrates_held_out_graphs_and_records_test_predictions(self):
        with torch.random.fork_rng(devices=[]):
            result = fit_sgc_crossfit(
                SGCSorbetFast, self.params, self.graphs, self.train_ids, self.test_ids,
                C=0.5, epochs=1, folds=2, oof_draws=1, test_draws=2, calibration_steps=4, device=CPU,
            )

        self.assertCountEqual([key for fold in result["folds"] for key in fold], self.train_ids)
        self.assertCountEqual(result["train"], self.train_ids)
        self.assertCountEqual(result["test"], self.test_ids)
        alpha, beta, scale, weights = result["calibration"]
        self.assertTrue(np.isfinite([alpha, beta, scale]).all())
        self.assertGreater(alpha, 0)
        self.assertGreater(scale, 0)
        self.assertIsNone(weights)
        self.assertTrue(result["model"].calibrated.item())
        ids, labels, probs = result["patches"]
        self.assertEqual(len(ids), len(probs))
        self.assertCountEqual({key for key, _ in ids}, self.test_ids)
        self.assertEqual(labels, [self.graphs.label(key) for key, _ in ids])
        self.assertTrue(all(0 <= value <= 1 for value in probs))

    def test_crossfit_returns_calibrated_inner_out_of_fold_predictions_of_the_training_graphs(self):
        import SORBET.learning.train_sgc as module
        readouts, real_score = {}, module.score_graph

        def score(model, graphs, key, draws, device, cache=None, ablate=False):
            outs = real_score(model, graphs, key, draws, device, cache, ablate)
            if not ablate:  # inner scoring; the final predictions ablate
                readouts[key] = [float(out["readout_stats"][0]) for out in outs]
            return outs

        module.score_graph = score
        try:
            with torch.random.fork_rng(devices=[]):
                result = fit_sgc_crossfit(
                    SGCSorbetFast, self.params, self.graphs, self.train_ids, self.test_ids,
                    C=0.5, epochs=1, folds=2, oof_draws=2, test_draws=1, calibration_steps=4, device=CPU,
                )
                uncalibrated = fit_sgc_crossfit(
                    SGCSorbetFast, self.params, self.graphs, self.train_ids, self.test_ids,
                    C=0.5, epochs=1, folds=2, oof_draws=2, test_draws=1, calibrate=False, device=CPU,
                )
        finally:
            module.score_graph = real_score

        inner = result["inner_oof"]
        self.assertCountEqual(inner, self.train_ids)
        self.assertFalse(set(inner) & set(self.test_ids))
        alpha, beta, scale, _ = result["calibration"]
        for key in self.train_ids:
            self.assertEqual(inner[key]["y"], self.graphs.label(key))
            expected = np.mean([1 / (1 + np.exp(-(alpha * value / scale + beta))) for value in readouts[key]])
            self.assertAlmostEqual(inner[key]["p"], expected, places=6)
        self.assertIsNone(uncalibrated["inner_oof"])

    def test_crossfit_selects_earliest_tied_checkpoint_and_refits(self):
        with torch.random.fork_rng(devices=[]):
            result = fit_sgc_crossfit(
                ConvSorbet, {"in_channel": 2, "layers": 0, "bn_momentum": 0, "stats": ["mean"], "random_seed": 7},
                self.graphs, self.train_ids, self.test_ids, C=0.5, conv_C=0.25, c_draws=1,
                epochs=5, learning_rate=0, folds=2, oof_draws=1, test_draws=1, calibration_steps=1,
                select_epochs=True, eval_step=2, smooth=1, patience=1, device=CPU,
            )

        self.assertEqual(result["selection"]["fold_best"], [2, 2])
        self.assertEqual(result["selection"]["fold_last"], [4, 4])
        self.assertEqual(result["epochs"], 2)
        self.assertEqual(len(result["losses"]), 2)
        self.assertAlmostEqual(result["model"].conv_l2, l2_from_C(0.25, self.graphs, self.train_ids, c_draws=1))

    def test_inner_folds_train_on_the_complement_and_score_only_held_out_graphs(self):
        import SORBET.learning.train_sgc as module
        trained, scored = [], []
        real_train, real_score = module.train_hierarchical_model, module.score_graph

        def train(model_type, params, graphs, ids, *args, **kwargs):
            trained.append(list(ids)); scored.append([])
            return real_train(model_type, params, graphs, ids, *args, **kwargs)

        def score(model, graphs, key, *args, **kwargs):
            scored[-1].append(key)
            return real_score(model, graphs, key, *args, **kwargs)

        with torch.random.fork_rng(devices=[]), patch.object(module, "train_hierarchical_model", train), \
                patch.object(module, "score_graph", score):
            result = fit_sgc_crossfit(
                SGCSorbet, self.params, self.graphs, self.train_ids, self.test_ids,
                C=0.5, epochs=1, folds=2, oof_draws=1, test_draws=1, calibration_steps=1, device=CPU,
            )

        folds = result["folds"]
        self.assertEqual(len(trained), len(folds) + 1)
        for fold, fit_ids, scored_ids in zip(folds, trained, scored):
            self.assertCountEqual(fit_ids, [key for key in self.train_ids if key not in fold])
            self.assertCountEqual(set(scored_ids), fold)   # out-of-fold readouts come from held-out graphs only
            self.assertFalse(set(fit_ids) & set(fold))
        self.assertEqual(trained[-1], self.train_ids)       # the final model: all training graphs
        self.assertFalse(set(trained[-1]) & set(self.test_ids))
        self.assertCountEqual(set(scored[-1]), self.train_ids + self.test_ids)

    def test_crossfit_can_skip_calibration_and_rejects_epoch_selection_without_it(self):
        options = dict(C=0.5, epochs=1, test_draws=1, calibrate=False, device=CPU)
        args = (SGCSorbet, self.params, self.graphs, self.train_ids, self.test_ids)
        with torch.random.fork_rng(devices=[]):
            result = fit_sgc_crossfit(*args, **options)

        self.assertIsNone(result["calibration"])
        self.assertEqual(result["folds"], [])
        self.assertIsNone(result["selection"])
        with self.assertRaisesRegex(AssertionError, "needs the inner folds"):
            fit_sgc_crossfit(*args, **options, select_epochs=True)


class TestEpochSelection(unittest.TestCase):
    """Scripted held-out losses: each inner fold holds two graphs, so each checkpoint asks for two losses."""

    def setUp(self):
        self.graphs = training_graphs()
        self.train_ids = list(self.graphs.graphs)[:4]
        self.test_ids = list(self.graphs.graphs)[4:]

    def crossfit(self, curves, **options):
        losses = iter([value for curve in curves for value in curve for _ in range(2)])
        config = dict(C=0.5, c_draws=1, epochs=10, learning_rate=0, folds=2, oof_draws=1, test_draws=1,
                      calibration_steps=1, select_epochs=True, eval_step=2, device=CPU)
        params = {"in_channel": 2, "layers": 0, "bn_momentum": 0, "stats": ["mean"], "random_seed": 7}
        with torch.random.fork_rng(devices=[]), \
                patch("SORBET.learning.train_sgc._held_out_loss", side_effect=lambda outs, y: next(losses)):
            result = fit_sgc_crossfit(ConvSorbet, params, self.graphs, self.train_ids, self.test_ids,
                                      **{**config, **options})
        self.assertEqual(list(losses), [])  # every scripted loss was consumed, and no more
        return result

    def test_patience_stops_a_fold_and_median_snaps_to_the_earlier_checkpoint(self):
        # Checkpoints 2, 4, 6, 8, 10. Fold 1: best at 4, then two checkpoints without improvement stop it at 8.
        # Fold 2 improves throughout: best and last at 10. Median 7 lies between 6 and 8: the earlier is chosen.
        result = self.crossfit([[5, 3, 4, 4], [5, 4, 3, 2, 1]], smooth=1, patience=2)

        self.assertEqual(result["selection"]["fold_best"], [4, 10])
        self.assertEqual(result["selection"]["fold_last"], [8, 10])
        self.assertEqual(result["selection"]["curves"], [[5, 3, 4, 4], [5, 4, 3, 2, 1]])
        self.assertEqual(result["epochs"], 6)
        self.assertEqual(len(result["losses"]), 6)

    def test_zero_patience_never_stops_and_smoothing_moves_the_best_checkpoint(self):
        # Raw minimum at the first checkpoint. The 3-point average is 6, 5.17, 5.3, 3.4, 3.35: minimum at the last.
        curve = [3, 9, 3.5, 3.4, 3.3]
        raw = self.crossfit([curve, curve], smooth=1, patience=0)
        smoothed = self.crossfit([curve, curve], smooth=3, patience=0)

        self.assertEqual(raw["selection"]["fold_last"], [10, 10])
        self.assertEqual((raw["selection"]["fold_best"], raw["epochs"]), ([2, 2], 2))
        self.assertEqual((smoothed["selection"]["fold_best"], smoothed["epochs"]), ([10, 10], 10))

    def test_final_epoch_is_a_checkpoint_when_off_the_grid(self):
        # epochs = 5 with eval_step = 2: checkpoints 2, 4 and 5.
        result = self.crossfit([[3, 2, 1], [3, 2, 1]], epochs=5, smooth=1, patience=0)
        self.assertEqual(result["selection"]["fold_best"], [5, 5])
        self.assertEqual(result["epochs"], 5)


class TestSelectionHelpers(unittest.TestCase):
    def test_smooth_is_a_centered_average_truncated_at_the_ends(self):
        curve = [4, 1, 7, 2]
        self.assertEqual(_smooth(curve, 1), [4, 1, 7, 2])
        np.testing.assert_allclose(_smooth(curve, 3), [2.5, 4, 10 / 3, 4.5])
        np.testing.assert_allclose(_smooth(curve, 2), _smooth(curve, 3))  # an even window widens to the next odd one
        np.testing.assert_allclose(_smooth(curve, 5), [4, 3.5, 3.5, 10 / 3])
        self.assertEqual(_smooth([], 3), [])

    def test_held_out_loss_weights_patches_and_averages_draws(self):
        draw = lambda logits, weights: {"instance": torch.tensor(logits), "instance_weight": torch.tensor(weights)}
        outs = [draw([0., np.log(3.)], [1., 3.]), draw([np.log(3.)], [5.])]

        # sigmoid(log 3) = 3/4. Draw 1: weights 1/4 and 3/4. Draw 2: a single patch.
        positive = np.mean([0.25 * np.log(2) + 0.75 * np.log(4 / 3), np.log(4 / 3)])
        negative = np.mean([0.25 * np.log(2) + 0.75 * np.log(4), np.log(4)])
        self.assertAlmostEqual(_held_out_loss(outs, 1), positive, places=6)
        self.assertAlmostEqual(_held_out_loss(outs, 0), negative, places=6)


class TestCalibration(unittest.TestCase):
    def test_single_statistic_converges_to_unpenalized_logistic_regression(self):
        rng = np.random.default_rng(2)
        labels = np.repeat([0., 1.], 40)
        readouts = 5 * (0.8 * labels + rng.normal(size=80)) + 3  # overlapping classes, arbitrary scale and offset

        alpha, beta, scale, weights = fit_calibration(
            torch.tensor(readouts, dtype=torch.float64), torch.tensor(labels), steps=3000,
        )

        self.assertIsNone(weights)
        self.assertAlmostEqual(scale, np.std(readouts, ddof=1), places=6)
        reference = LogisticRegression(penalty=None, tol=1e-10, max_iter=10000).fit((readouts / scale)[:, None], labels)
        self.assertAlmostEqual(alpha, reference.coef_[0, 0], places=3)
        self.assertAlmostEqual(beta, reference.intercept_[0], places=3)
        self.assertGreater(alpha, 0.5)

    def test_slope_stays_positive_when_the_readout_is_anti_correlated(self):
        labels = torch.tensor([0., 0., 0., 1., 1., 1.])
        readouts = torch.tensor([2., 1.5, 1., -1., -1.5, -2.])
        alpha, beta, _, _ = fit_calibration(readouts, labels, steps=500)
        self.assertTrue(0 < alpha < 0.1)
        self.assertAlmostEqual(beta, 0, places=2)

    def test_scale_uses_the_first_statistic_only(self):
        readouts = torch.tensor([[-2.0, 40.0], [-1.0, 20.0], [1.0, -20.0], [2.0, -40.0]])
        _, _, scale, _ = fit_calibration(readouts, torch.tensor([0., 0., 1., 1.]), steps=1)
        self.assertAlmostEqual(scale, float(np.std([-2, -1, 1, 2], ddof=1)), places=6)

    def test_calibration_prefers_informative_statistic_and_improves_log_loss(self):
        readouts = torch.tensor([[-2.0, 4.0], [-1.0, 2.0], [1.0, -2.0], [2.0, -4.0]])
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0])

        alpha, beta, scale, weights = fit_calibration(readouts, labels, steps=30)

        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        logits = alpha * (readouts @ torch.tensor(weights)) / scale + beta
        before = torch.nn.functional.binary_cross_entropy_with_logits(readouts.mean(1) / scale, labels)
        after = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        self.assertLess(after, before)
        _, _, constant_scale, constant_weights = fit_calibration(torch.zeros(4), labels, steps=1)
        self.assertAlmostEqual(constant_scale, 1e-6, places=10)
        self.assertIsNone(constant_weights)


class TestPatchModelFiles(unittest.TestCase):
    def test_save_and_load_preserves_weights_calibration_and_metadata(self):
        params = {"in_channel": 2, "hops": 0, "stats": ["mean"], "pool_stats": ["mean", "max"]}
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            path = Path(directory) / "models" / "model.pt"
            model = SGCSorbet(**params)
            model.set_calibration(1.5, -0.25, 2.0, [0.25, 0.75])

            save_patch_model(path, model, SGCSorbet, params, fold=2)
            loaded, record = load_patch_model(path, CPU)

        self.assertFalse(loaded.training)
        torch.testing.assert_close(loaded.state_dict(), model.state_dict())
        self.assertEqual(record["fold"], 2)
        self.assertEqual(record["params"], params)

    def test_load_supports_legacy_projection_and_missing_pool_weight_buffer(self):
        params = {"in_channel": 2, "hops": 0, "hidden": 3, "stats": ["mean"]}
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            path = Path(directory) / "legacy.pt"
            old = SGCProjSorbet(**params, project_input=True)
            state = {key: value for key, value in old.state_dict().items() if key != "pool_weights"}
            record = {"model_type": "SGCProjSorbet", "params": params, "state_dict": state}
            torch.save(record, path)

            with redirect_stdout(StringIO()) as log:
                loaded, metadata = load_patch_model(path, CPU)
            self.assertIn("pool_weights", log.getvalue())
            self.assertTrue(metadata["params"]["project_input"])
            torch.testing.assert_close(loaded.state_dict(), old.state_dict())

            record["state_dict"]["unexpected"] = torch.zeros(1)
            torch.save(record, path)
            with self.assertRaisesRegex(AssertionError, "state dict mismatch"):
                load_patch_model(path, CPU)
