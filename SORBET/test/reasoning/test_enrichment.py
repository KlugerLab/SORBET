from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from SORBET.reasoning.enrichment import (
    bh, collection_files, enrichment_scores, gene_null, leading_edge, load_collections, read_gmt, running_sum,
)


class TestEnrichment(unittest.TestCase):
    def test_bh_preserves_order_ties_and_missing_values(self):
        np.testing.assert_allclose(
            bh([0.2, 0.01, np.nan, 0.04, 0.01]),
            [0.2, 0.02, np.nan, 0.04 * 4 / 3, 0.02],
        )

    def test_enrichment_extrema_and_leading_edges_follow_score_rank(self):
        genes = ["low", "high", "lowest", "higher"]
        scores = np.array([-2, 4, -3, 1])
        member = np.array([[False, True, False, True], [True, False, True, False]])

        top, bottom = enrichment_scores(scores, member)

        np.testing.assert_allclose([top, bottom], [1, -1])
        self.assertEqual(leading_edge(scores, member[0], genes, top), ["high", "higher"])
        self.assertEqual(leading_edge(scores, member[1], genes, bottom), ["low", "lowest"])

    def test_hits_are_weighted_by_absolute_score(self):
        scores = np.array([2., 4., 1., 3.])  # ranking: 4, 3, 2, 1
        member = np.array([[False, True, True, False]])  # the genes scoring 4 and 1

        # Hits step by 4/5 and 1/5, misses by 1/2: running sum 0.8, 0.3, -0.2, 0.
        # Unweighted hits would give 0.5, 0, -0.5, 0.
        np.testing.assert_allclose(enrichment_scores(scores, member), [0.8])
        run, order = running_sum(scores, member[0])
        np.testing.assert_array_equal(order, [1, 3, 0, 2])
        np.testing.assert_allclose(run, [0.8, 0.3, -0.2, 0], atol=1e-12)

        # Negative scores weigh by magnitude: ranking 1, -2, -3, -4 with the set at -2 and -4.
        negative = np.array([-2., -4., 1., -3.])
        both = np.array([[True, True, False, False]])
        np.testing.assert_allclose(enrichment_scores(negative, both), [-2 / 3])
        np.testing.assert_allclose(running_sum(negative, both[0])[0], [-0.5, -1 / 6, -2 / 3, 0], atol=1e-12)


class TestEnrichmentInputs(unittest.TestCase):
    def test_curated_collections_split_primary_sets_and_harmonize_symbols(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            curated = root / "curated"
            curated.mkdir()
            (curated / "z.gmt").write_text("Secondary\tdesc\ttnf\n", encoding="utf-8")
            (curated / "a.gmt").write_text("Primary\tdesc\tOLD\tnew\t \takt1\nignored\tdesc\n", encoding="utf-8")
            primary = curated / "primary.txt"
            primary.write_text("# Prespecified\nPrimary # tested first\nMissing\n\n", encoding="utf-8")

            self.assertEqual(
                [Path(path).name for path in collection_files(root, "curated")], ["a.gmt", "z.gmt"],
            )
            with redirect_stdout(StringIO()) as log:
                collections = load_collections(root, ["curated", "hallmark"], {"OLD": "NEW"})
            self.assertEqual(collections, {
                "curated_primary": {"Primary": ["AKT1", "NEW"]},
                "curated_secondary": {"Secondary": ["TNF"]},
            })
            self.assertIn("not in the curated files: Missing", log.getvalue())
            self.assertIn("hallmark: no", log.getvalue())
            with redirect_stdout(StringIO()) as log:
                whole = load_collections(root, ["curated"], {"OLD": "NEW"}, primary="missing.txt")
            self.assertEqual(whole, {"curated": {"Primary": ["AKT1", "NEW"], "Secondary": ["TNF"]}})
            self.assertIn("tested as one", log.getvalue())
            # No primary list, or a non-curated collection: kept whole, without the split.
            for option in ("", None):
                with self.subTest(primary=option):
                    self.assertEqual(load_collections(root, ["curated"], {"OLD": "NEW"}, primary=option), whole)
            (root / "h.all.v1.symbols.gmt").write_text("HALLMARK_X\tdesc\takt1\n", encoding="utf-8")
            with redirect_stdout(StringIO()):
                hallmark = load_collections(root, ["hallmark"])
            self.assertEqual(hallmark, {"hallmark": {"HALLMARK_X": ["AKT1"]}})

    def test_duplicate_gene_set_names_are_rejected_across_files(self):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.gmt" for i in range(2)]
            for path in paths:
                path.write_text("Shared\tdesc\tGENE\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "gene set Shared appears twice"):
                read_gmt(paths)

    def test_gene_null_matches_seeded_singleton_scores_and_reuses_cached_draws(self):
        scores = np.array([4., 3., 2., 1.])
        seed, draws = 7, 12
        rng = np.random.default_rng(seed)
        # For a singleton, only its position in the ranking sets the score.
        scores_at_rank = np.array([1., 2 / 3, -2 / 3, -1.])
        expected = [scores_at_rank[rng.choice(4, 1, replace=False)[0]] for _ in range(draws)]
        cache = {}
        actual = gene_null(scores, 1, draws, np.random.default_rng(seed), cache)
        np.testing.assert_allclose(actual, expected)
        self.assertIs(gene_null(scores, 1, draws, None, cache), actual)
