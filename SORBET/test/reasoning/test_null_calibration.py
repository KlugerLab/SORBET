"""Seeded null simulations: with labels unrelated to the data, p-values should be close to uniform.

Each test repeats a small analysis over many independent data sets and checks the rejection rate at a nominal level.
The seeds are fixed, so the rates are deterministic; the accepted ranges are a few binomial standard errors wide.
"""
import unittest

import numpy as np

from SORBET.reasoning.cell_niche_significance import cell_niche_idws, sample_level_test
from SORBET.reasoning.niches import patient_tests
from SORBET.reasoning.testing import moderated_t, omnibus_p, permanova_two_group, permutation_matrix


def rejection_rate(p_values, level):
    return float(np.mean(np.asarray(p_values) <= level))


class TestCellLevelIDWSNull(unittest.TestCase):
    def p_values(self, signal, replicates=300):
        rng = np.random.default_rng(100)
        graphs = [f"g{i}" for i in range(10)]
        out = {"p_high": [], "p_low": []}
        for replicate in range(replicates):
            labels = rng.permutation([0] * 5 + [1] * 5)
            patch_graphs = np.repeat(graphs, 4)
            patch_values = np.repeat(labels, 4)
            patches = rng.normal(size=(40, 3)) + signal * patch_values[:, None]
            cell = rng.normal(size=(1, 3)) + signal        # one external cell, near the label-1 patches under signal
            stats, _ = cell_niche_idws(cell, patches, patch_graphs, patch_values, p=2, n_permutations=99,
                                       seed=replicate)
            for key in out:
                out[key].append(stats[2][key][0])
        return out

    def test_cell_p_values_are_calibrated_without_signal(self):
        p = self.p_values(signal=0)
        for tail in ("p_high", "p_low"):
            with self.subTest(tail=tail):
                self.assertTrue(0.05 <= rejection_rate(p[tail], 0.10) <= 0.15, rejection_rate(p[tail], 0.10))
                self.assertTrue(0.40 <= rejection_rate(p[tail], 0.50) <= 0.60, rejection_rate(p[tail], 0.50))
                self.assertGreaterEqual(min(p[tail]), 0.01)   # add-one counting: never below 1 / 100

    def test_cell_p_values_detect_a_planted_label_difference(self):
        p = self.p_values(signal=2.5, replicates=60)
        self.assertGreater(rejection_rate(p["p_high"], 0.10), 0.8)
        self.assertLess(rejection_rate(p["p_low"], 0.10), 0.02)


class TestSampleLevelNull(unittest.TestCase):
    """The share matrix M is drawn independently of the labels, so every mode should be calibrated."""

    def p_values(self, mode, signal=0.0, replicates=300):
        rng = np.random.default_rng(200)
        out = []
        for replicate in range(replicates):
            u = rng.permutation([-1.] * 6 + [1.] * 6)
            M = rng.random((12, 12)) + signal * np.outer(u > 0, u > 0)
            if mode == "leave_one_out":
                np.fill_diagonal(M, 0)                     # a graph's cells take no share from its own patches
            M /= M.sum(1, keepdims=True)
            reference = rng.random((12, 12))
            reference /= reference.sum(1, keepdims=True)
            result = sample_level_test(
                M, np.ones(12, dtype=bool), u, mode == "leave_one_out", n_permutations=99, seed=replicate,
                reference=reference if mode == "relative" else None,
            )
            out.append(result["p"])
        return out

    def test_every_mode_is_calibrated_when_shares_ignore_labels(self):
        for mode in ("global", "leave_one_out", "relative"):
            with self.subTest(mode=mode):
                p = self.p_values(mode)
                self.assertTrue(0.05 <= rejection_rate(p, 0.10) <= 0.15, rejection_rate(p, 0.10))
                self.assertTrue(0.40 <= rejection_rate(p, 0.50) <= 0.62, rejection_rate(p, 0.50))

    def test_every_mode_detects_shares_concentrated_on_same_label_graphs(self):
        for mode in ("global", "leave_one_out", "relative"):
            with self.subTest(mode=mode):
                self.assertGreater(rejection_rate(self.p_values(mode, signal=1.5, replicates=40), 0.05), 0.8)


class TestUnitLevelNulls(unittest.TestCase):
    def test_moderated_t_p_values_are_calibrated_for_unequal_group_sizes(self):
        rng = np.random.default_rng(300)
        p = []
        for _ in range(60):
            values = rng.normal(size=(14, 25)) * rng.uniform(0.5, 3, size=25)   # marker-specific variances
            labels = rng.permutation([0] * 9 + [1] * 5)[:, None]
            p.extend(moderated_t(values, labels)["p"][0])
        self.assertTrue(0.035 <= rejection_rate(p, 0.05) <= 0.065, rejection_rate(p, 0.05))
        self.assertTrue(0.47 <= rejection_rate(p, 0.50) <= 0.53, rejection_rate(p, 0.50))

    def test_permanova_omnibus_p_is_calibrated_and_detects_a_shift(self):
        rng = np.random.default_rng(400)

        def p_value(shift):
            labels = rng.permutation([0] * 8 + [1] * 8)
            features = rng.normal(size=(16, 4)) + shift * labels[:, None]
            draws = permutation_matrix(labels, 99, rng)
            return omnibus_p(permanova_two_group(features, draws))[0]

        null = [p_value(0) for _ in range(300)]
        self.assertTrue(0.05 <= rejection_rate(null, 0.10) <= 0.15, rejection_rate(null, 0.10))
        self.assertGreater(rejection_rate([p_value(1.5) for _ in range(40)], 0.05), 0.9)

    def test_patient_tests_control_false_discoveries_and_report_the_null_count(self):
        rng = np.random.default_rng(500)
        any_discovery, first_p = [], []
        for replicate in range(200):
            X = rng.normal(size=(20, 8))
            X[rng.random(X.shape) < 0.1] = np.nan             # units without a value
            y = rng.permutation([0] * 10 + [1] * 10)
            result = patient_tests(X, y, n_boot=0, n_perm=0, seed=replicate)
            any_discovery.append(result["discoveries"] > 0)
            first_p.append(result["p"][0])
        self.assertLessEqual(np.mean(any_discovery), 0.08)    # BH at 0.05 under the global null
        self.assertTrue(0.05 <= rejection_rate(first_p, 0.10) <= 0.15, rejection_rate(first_p, 0.10))

        X = rng.normal(size=(20, 8))
        y = np.repeat([0, 1], 10)
        X[:, :2] += 2.5 * y[:, None]
        planted = patient_tests(X, y, n_boot=0, n_perm=100, seed=1)
        self.assertGreaterEqual(planted["discoveries"], 2)
        self.assertLess(planted["null_discoveries_mean"], 0.5)
        self.assertLess(planted["null_discoveries_q95"], planted["discoveries"])
