from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from SORBET.reasoning.reasoning_utils import load_model_precomputed_embedding


class TestPrecomputedEmbeddings(unittest.TestCase):
    def test_cell_and_patch_records_have_expected_fields_with_optional_predictions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "embeddings.npz"
            base = dict(embeddings=[[1, 2]], labels=[1], subgraphs=["sample"])
            for cell, predicted in [(True, True), (False, False)]:
                with self.subTest(cell=cell):
                    optional = {"vertices": [90]} if cell else {}
                    if predicted:
                        optional["predictions"] = [0.75]
                    np.savez(path, **base, **optional)

                    arrays = load_model_precomputed_embedding(path)

                    self.assertEqual(len(arrays), 5 if cell else 4)
                    for actual, expected in zip(arrays, base.values()):
                        np.testing.assert_array_equal(actual, expected)
                    if cell:
                        np.testing.assert_array_equal(arrays[3], [90])
                    if predicted:
                        np.testing.assert_allclose(arrays[-1], [0.75])
                    else:
                        self.assertIsNone(arrays[-1])
