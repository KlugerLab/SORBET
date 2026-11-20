import unittest

import numpy as np
from scipy.special import digamma, polygamma

from SORBET.reasoning.enrichment import enrichment_scores
from SORBET.reasoning.testing import (
    benjamini_bogomolov, filter_by_expression, fit_f_dist, gsea_permutation, log_cpm, moderated_t,
    natural_spline_basis, omnibus_p, permanova_two_group, permutation_matrix, trigamma_inverse,
)


class TestPermutationStatistics(unittest.TestCase):
    def test_permutation_matrix_preserves_observed_labels_and_group_sizes(self):
        labels = np.array([0, 1, 0, 0, 1])
        matrix = permutation_matrix(labels, 8, np.random.default_rng(4))

        self.assertEqual(matrix.shape, (5, 9))
        np.testing.assert_array_equal(matrix[:, 0], labels)
        np.testing.assert_array_equal(np.sort(matrix, axis=0), np.tile(np.sort(labels)[:, None], (1, 9)))
        self.assertTrue(np.any(matrix[:, 1:] != labels[:, None]))

    def test_omnibus_p_counts_ties_and_excludes_missing_statistics(self):
        np.testing.assert_allclose(omnibus_p([4, 1, 4, np.nan, 2]), [0.5, 1.0, 0.5, np.nan, 0.75])

    def test_permanova_matches_between_and_within_group_sums_of_squares(self):
        features = np.array([[0], [2], [4], [6]])
        labels = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])

        # First split has group means 1 and 5, SS_between=16 and SS_within=4.
        # Second split has both group means equal to 3.
        np.testing.assert_allclose(permanova_two_group(features, labels), [8, 0])


class TestModeratedStatistics(unittest.TestCase):
    def test_trigamma_inverse_recovers_inputs_across_numerical_regimes(self):
        values = np.array([1e-9, 0.2, 1, 10, 1e10])
        np.testing.assert_allclose(polygamma(1, trigamma_inverse(values)), values, rtol=1e-7)

    def test_variance_prior_with_identical_variances_has_infinite_degrees_of_freedom(self):
        prior, degrees = fit_f_dist(np.array([2., 2., 2.]), d=8)
        np.testing.assert_allclose(prior, [[2, 2, 2]])
        self.assertTrue(np.isposinf(degrees[0]))

    def test_variable_residual_variances_give_finite_prior_degrees_of_freedom(self):
        variances = np.array([0.01, 1, 100])
        prior, degrees = fit_f_dist(variances, d=8)
        self.assertTrue(0 < degrees[0] < np.inf)
        expected_log_variance = np.var(np.log(variances), ddof=1) - polygamma(1, 4)
        self.assertAlmostEqual(polygamma(1, degrees[0] / 2), expected_log_variance)
        self.assertTrue(np.all(prior > 0))
        np.testing.assert_allclose(prior[0], np.full(3, prior[0, 0]))

    def test_trended_prior_preserves_an_exact_log_linear_relationship(self):
        abundance = np.arange(6)
        variances = np.exp(0.5 * abundance)
        prior, degrees = fit_f_dist(variances, d=8, covariate=abundance)
        self.assertTrue(np.isposinf(degrees[0]))
        np.testing.assert_allclose(prior[0], variances * 4 * np.exp(-digamma(4)))

    def test_moderated_t_matches_known_group_difference_and_handles_invalid_labels(self):
        values = np.array([[0, 3], [2, 3], [4, 3], [6, 3]])
        labels = np.array([[0, 1, 1], [0, 1, 1], [1, 0, 1], [1, 0, 1]])
        result = moderated_t(values, labels)

        np.testing.assert_allclose(result["difference"], [[4, 0], [-4, 0], [np.nan, np.nan]])
        self.assertAlmostEqual(result["t"][0, 0], -result["t"][1, 0])
        self.assertAlmostEqual(result["p"][0, 0], result["p"][1, 0])
        self.assertGreater(result["t"][0, 0], 0)
        np.testing.assert_array_equal(result["t"][:2, 1], [0, 0])
        self.assertTrue(np.isnan(result["p"][:, 1]).all())
        self.assertTrue(np.isnan(result["t"][2]).all())
        for trend in (False, True):
            joint = moderated_t(values, labels, trend=trend)
            single = moderated_t(values, labels[:, [1]], trend=trend)
            np.testing.assert_allclose(joint["t"][1], single["t"][0])
            np.testing.assert_allclose(joint["p"][1], single["p"][0])


class TestNaturalSplineBasis(unittest.TestCase):
    X = np.array([0.3, 1.1, 1.9, 2.0, 3.7, 5.2, 6.0, 8.4, 9.5])
    # splines::ns(X, df = df, intercept = TRUE) in R 4.x (knots at 3.7; at 1.9667 and 5.4667).
    R_NS = {
        3: [[-0.434254028505, 0.589334993831, -0.361458796217], [-0.192110350070, 0.538245745485, -0.329032838134],
            [0.033476025534, 0.489735248259, -0.291641199495], [0.059685505836, 0.483981188438, -0.286370781083],
            [0.394746077669, 0.403372313243, -0.163633569514], [0.460533633840, 0.368045937701, 0.013599241169],
            [0.416556830529, 0.361519111195, 0.131835244984], [0.068667806955, 0.375573549326, 0.551311141621],
            [-0.146736195533, 0.390729972390, 0.760352283601]],
        4: [[-0.190970495428, -0.219599819979, 0.629761467214, -0.410161647234],
            [0.202797539983, -0.147280858573, 0.440901330663, -0.287157638991],
            [0.497695746843, -0.048303106038, 0.286793408924, -0.186787638089],
            [0.522683965782, -0.032729456846, 0.271703639373, -0.176959597572],
            [0.556003826934, 0.304652822586, 0.160274420834, -0.087310353077],
            [0.277475125915, 0.533608257029, 0.204729752641, -0.022502015205],
            [0.149865084729, 0.547147159373, 0.244504263584, 0.054969893569],
            [0.004652371493, 0.149297383332, 0.365515923001, 0.480425246956],
            [0.000000000000, -0.146921977585, 0.421338233240, 0.725583744345]],
    }

    @staticmethod
    def projector(basis):
        q, _ = np.linalg.qr(np.asarray(basis, dtype=float))
        return q @ q.T

    def test_basis_values_follow_the_truncated_power_form(self):
        # Knots 0, 2, 4. d_0 = x^3 / 4 and d_1 = (x - 2)_+^3 / 2 on [0, 4]; the third column is d_0 - d_1.
        basis = natural_spline_basis(np.arange(5.), 3)
        np.testing.assert_allclose(basis, np.column_stack([np.ones(5), np.arange(5.), [0, 0.25, 2, 6.25, 12]]))

    def test_column_space_matches_r_ns(self):
        for df, reference in self.R_NS.items():
            with self.subTest(df=df):
                basis = natural_spline_basis(self.X, df)
                self.assertEqual(basis.shape, (9, df))
                self.assertEqual(np.linalg.matrix_rank(basis), df)
                np.testing.assert_allclose(self.projector(basis), self.projector(reference), atol=1e-8)

    def test_spline_is_linear_beyond_the_last_knot(self):
        # Two points past the last quantile knot do not exist by construction, so check the defining property on a
        # fit: a function linear in x is reproduced exactly, and a cubic one is not.
        basis = natural_spline_basis(self.X, 4)
        hat = self.projector(basis)
        np.testing.assert_allclose(hat @ (2 - 3 * self.X), 2 - 3 * self.X, atol=1e-9)
        self.assertGreater(np.abs(hat @ self.X ** 3 - self.X ** 3).max(), 1)


class TestGseaFdr(unittest.TestCase):
    @staticmethod
    def reference(es):
        """NES, nominal p and FDR q-values by direct loops over sets (the definitions in the docstring)."""
        observed, null = es[0], es[1:]
        n_sets = len(observed)
        scale = np.empty((2, n_sets))  # mean |null ES| of the non-negative / negative draws
        for j in range(n_sets):
            scale[0, j] = np.mean([v for v in null[:, j] if v >= 0])
            scale[1, j] = np.mean([-v for v in null[:, j] if v < 0])
        normalize = lambda v, j: v / scale[0 if v >= 0 else 1, j]
        nes = np.array([normalize(observed[j], j) for j in range(n_sets)])
        null_nes = np.array([[normalize(v, j) for j, v in enumerate(row)] for row in null])
        p, raw = np.empty(n_sets), np.empty(n_sets)
        for j in range(n_sets):
            positive = observed[j] >= 0
            same = [v for v in null[:, j] if (v >= 0) == positive]
            p[j] = (1 + sum(abs(v) >= abs(observed[j]) for v in same)) / (1 + len(same))
            pool = [v for v in null_nes.ravel() if (v >= 0) == positive]
            peers = [v for v in nes if (v >= 0) == positive]
            tail_null = np.mean([abs(v) >= abs(nes[j]) for v in pool])
            tail_observed = np.mean([abs(v) >= abs(nes[j]) for v in peers])
            raw[j] = min(tail_null / tail_observed, 1)
        fdr = np.array([
            min(raw[k] for k in range(n_sets)
                if (nes[k] >= 0) == (nes[j] >= 0) and abs(nes[k]) <= abs(nes[j]))
            for j in range(n_sets)
        ])
        return nes, p, fdr

    def test_nes_p_and_fdr_match_direct_reference_for_both_signs(self):
        rng = np.random.default_rng(21)
        n_genes, n_draws = 40, 60
        member = np.zeros((8, n_genes), dtype=bool)
        for j in range(8):
            member[j, rng.choice(n_genes, size=4 + j, replace=False)] = True
        scores = rng.normal(size=(1 + n_draws, n_genes))
        scores[0, member[0]] += 2.5   # one set enriched at the top
        scores[0, member[1]] -= 2.5   # one at the bottom
        scores[0, member[2]] += 1.0

        result = gsea_permutation(scores, member)
        es = np.stack([enrichment_scores(row, member) for row in scores])
        nes, p, fdr = self.reference(es)

        np.testing.assert_allclose(result["es"], es[0])
        np.testing.assert_allclose(result["nes"], nes)
        np.testing.assert_allclose(result["p"], p)
        np.testing.assert_allclose(result["fdr"], fdr)
        # The case exercises both signs, FDR values strictly inside (0, 1), and the monotone step.
        self.assertGreaterEqual(min((nes >= 0).sum(), (nes < 0).sum()), 2)
        self.assertTrue(np.any((fdr > 0) & (fdr < 1)))
        # The planted sets carry the largest |NES| of their sign and hence its smallest FDR.
        self.assertEqual(fdr[0], fdr[nes >= 0].min())
        self.assertEqual(fdr[1], fdr[nes < 0].min())
        self.assertEqual(int(np.argmax(nes)), 0)
        self.assertEqual(int(np.argmin(nes)), 1)
        for sign in (1, -1):
            idx = np.flatnonzero(sign * nes >= 0) if sign > 0 else np.flatnonzero(nes < 0)
            order = idx[np.argsort(-np.abs(nes[idx]))]
            self.assertTrue(np.all(np.diff(result["fdr"][order]) >= -1e-12))

    def test_set_without_same_sign_draws_has_p_one_and_missing_nes_and_fdr(self):
        # Set 0 is the top gene in every row: its null ES is always +1. Observed, it is the bottom gene (ES -1).
        scores = np.array([[1., 2, 3, 4], [4, 3, 2, 1], [4, 2, 3, 1], [4, 1, 2, 3]])
        member = np.array([[True, False, False, False], [False, True, True, False]])
        result = gsea_permutation(scores, member)
        self.assertEqual(result["es"][0], -1)
        self.assertEqual(result["p"][0], 1)
        self.assertTrue(np.isnan(result["nes"][0]) and np.isnan(result["fdr"][0]))
        self.assertTrue(np.isfinite(result["fdr"][1]))


class TestModeratedTAgainstLimma(unittest.TestCase):
    """Reference values from limma 3.x: eBayes(lmFit(t(P), cbind(1, y)), trend = ...), coefficient y."""

    BASE = np.array([
        [1.2, 0.4, 3.1, 5.0, 2.2, 0.9], [0.7, 1.9, 2.4, 4.1, 2.9, 1.5], [1.9, 0.2, 3.9, 6.3, 1.1, 0.3],
        [0.3, 1.1, 2.0, 4.6, 3.5, 2.4], [2.8, 0.9, 5.2, 5.5, 2.0, 1.2], [3.5, 2.6, 4.4, 7.9, 0.4, 1.0],
        [2.1, 1.4, 6.0, 5.1, 3.3, 0.1], [4.0, 0.6, 4.9, 9.2, 1.7, 2.2],
    ])
    LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])[:, None]

    def test_finite_prior_matches_limma_t_p_and_prior(self):
        values = self.BASE * np.array([0.05, 1, 20, 0.3, 6, 100])  # unequal variances: a finite prior df
        reference = {
            False: dict(
                t=[1.66939598327, 0.832528382345, 4.3800424918, 1.79852553594, -0.752568759117, -0.248708639428],
                p=[0.143188000265, 0.435201618706, 0.00404845170282, 0.119324919289, 0.478584153455, 0.811410708407],
                d0=0.371172261276, s02=[0.109106504496] * 6,
            ),
            True: dict(
                t=[2.94318561765, 0.851288378073, 4.25429282543, 1.85279885056, -0.76654621013, -0.252772387807],
                p=[0.023072943421, 0.424361376266, 0.00429553079289, 0.108803113268, 0.469826745335, 0.808120828865],
                d0=0.61234983416,
                s02=[0.0125983922555, 0.0161140989147, 224.877406499, 0.018809935405, 0.219384654797, 359.768415781],
            ),
        }
        for trend, expected in reference.items():
            with self.subTest(trend=trend):
                result = moderated_t(values, self.LABELS, trend=trend)
                np.testing.assert_allclose(result["t"][0], expected["t"], rtol=1e-9)
                np.testing.assert_allclose(result["p"][0], expected["p"], rtol=1e-9)
                np.testing.assert_allclose(result["d0"], [expected["d0"]], rtol=1e-9)
                np.testing.assert_allclose(result["s02"][0], expected["s02"], rtol=1e-9)
                np.testing.assert_allclose(result["df"], [6 + expected["d0"]], rtol=1e-9)

    def test_infinite_prior_matches_limma_with_pooled_residual_df(self):
        # limma returns d0 = Inf here and caps the total df at the pooled residual df (6 markers x 6 = 36).
        reference = {
            False: dict(
                t=[2.88473974117, 0.660362109424, 3.16278694514, 2.67620433819, -0.799385711408, -0.208535402976],
                p=[0.00657711850511, 0.513224992622, 0.00316869096704, 0.0111375262266, 0.429309869498,
                   0.83598635994],
                s02=[1.03479166667] * 6,
            ),
            True: dict(
                t=[3.29078013854, 0.679414796287, 3.18422019918, 1.73622564355, -0.9159131614, -0.21637170766],
                p=[0.00224217360142, 0.501220478021, 0.00299158792446, 0.0910763045865, 0.365807360196,
                   0.8299194503],
                s02=[0.795185519441, 0.977568532825, 1.02090801096, 2.45855048479, 0.788237487641, 0.961195144901],
            ),
        }
        for trend, expected in reference.items():
            with self.subTest(trend=trend):
                result = moderated_t(self.BASE, self.LABELS, trend=trend)
                self.assertTrue(np.isposinf(result["d0"][0]))
                np.testing.assert_allclose(result["df"], [36])
                np.testing.assert_allclose(result["t"][0], expected["t"], rtol=1e-9)
                np.testing.assert_allclose(result["s02"][0], expected["s02"], rtol=1e-9)
                np.testing.assert_allclose(result["p"][0], expected["p"], rtol=1e-9)


class TestCountAndEnrichmentStatistics(unittest.TestCase):
    def test_expression_filter_combines_cpm_support_and_total_count(self):
        counts = np.array([[5, 10, 0, 85], [10, 0, 10, 180], [0, 0, 0, 0]])
        np.testing.assert_array_equal(
            filter_by_expression(counts, min_units=2, min_count=5, min_total=12),
            [True, False, False, True],
        )
        np.testing.assert_array_equal(
            filter_by_expression(counts, min_units=2, min_count=5, min_total=16),
            [False, False, False, True],
        )

    def test_log_cpm_includes_offsets_for_zero_counts_and_empty_libraries(self):
        counts = np.array([[3, 0], [0, 0]])
        np.testing.assert_allclose(log_cpm(counts), np.log2([[875_000, 125_000], [500_000, 500_000]]))

    def test_hierarchical_fdr_adjusts_only_selected_families(self):
        selected, adjusted = benjamini_bogomolov(
            np.array([0.001, 0.2, 0.002, 0.9]), [np.array([0.01, 0.8])] * 4,
        )
        np.testing.assert_array_equal(selected, [True, False, True, False])
        np.testing.assert_allclose(adjusted, [[0.02, 1], [np.nan, np.nan], [0.02, 1], [np.nan, np.nan]])

    def test_gsea_uses_same_sign_permutations_for_normalization_and_p_value(self):
        scores = np.array([[4, 3, 2, 1], [4, 3, 2, 1], [3, 4, 2, 1], [2, 4, 3, 1], [1, 4, 3, 2]])
        membership = np.array([[True, False, False, False]])
        for sign in (1, -1):
            with self.subTest(sign=sign):
                result = gsea_permutation(sign * scores, membership)
                np.testing.assert_allclose(result["es"], [sign])
                np.testing.assert_allclose(result["nes"], [sign * 1.2])
                np.testing.assert_allclose(result["p"], [2 / 3])
                np.testing.assert_allclose(result["fdr"], [0.5])
