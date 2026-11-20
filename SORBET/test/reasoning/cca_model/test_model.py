from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
import torch

from SORBET.reasoning.cca_model import L0SparseCCA, StreamingL0SparseCCA, load_cca_model, save_cca_model


class TestCCAModel(unittest.TestCase):
    def test_transform_and_model_files_preserve_component_order_and_class(self):
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cca.pkl"
            for cls in (L0SparseCCA, StreamingL0SparseCCA):
                with self.subTest(cls=cls):
                    model = cls(C=2, lambdas=(0, 0), ds=(2, 2), dev=torch.device("cpu"))
                    with self.assertRaisesRegex(ValueError, "prior to fitting"):
                        model.transform(x, y)
                    model._update_canonical_vector(np.array([0, 1]), np.array([1, 0]), 0)
                    model._update_canonical_vector(np.array([2, 0]), np.array([0, -1]), 1)
                    save_cca_model(model, path)
                    restored = load_cca_model(path)
                    self.assertIs(type(restored), cls)
                    xt, yt = restored.transform(x, y)
                    np.testing.assert_array_equal(xt, [[2, 2], [4, 6]])
                    np.testing.assert_array_equal(yt, [[5, -6], [7, -8]])

            with path.open("wb") as stream:
                pickle.dump([{}, model.__dict__], stream)
            self.assertIs(type(load_cca_model(path)), L0SparseCCA)

    def test_plot_uses_epoch_means_and_caller_axes(self):
        model = L0SparseCCA(C=1, lambdas=(0, 0), ds=(2, 2))
        model.losses = {0: [[1, 3], [2, 6]]}
        model.correlations = {0: [[0.2, 0.4], [0.8, 0.8]]}
        fig = model.plot_fit()
        self.addCleanup(plt.close, fig)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [2, 4])
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), [0.3, 0.8])
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_xdata(), [1, 2])
        self.assertEqual(fig.axes[1].lines[0].get_label(), "C1")

        other, axes = plt.subplots(1, 2)
        self.addCleanup(plt.close, other)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fit.png"
            self.assertIsNone(model.plot_fit(axes=axes, fpath=path))
            self.assertGreater(path.stat().st_size, 0)
