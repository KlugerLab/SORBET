"""Null and reference baselines.

- Prior: The training label rate, predicted for every graph.
- ShuffledCells: A baseline fitted and applied to graphs whose cell feature
  rows are permuted at random within each graph. The edges are kept, so every
  neighborhood is a random sample of the cells of the graph.
"""
from typing import Callable, List, Union

import numpy as np
from sklearn.base import clone

from ._base import GraphBaseline, GraphSample, graph_rng

class Prior(GraphBaseline):
    """Predict the training set's positive-label fraction for every graph.

    Args:
        normalization_key: Node data key used to read the graphs (see
            Pseudobulk). The features do not affect the predictions.
    """

    def __init__(self, normalization_key: Union[str, Callable, None] = None):
        self.normalization_key = normalization_key

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Store the fraction of positive labels."""
        self.rate_ = float(np.mean(y))

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return np.full(len(samples), self.rate_)

class ShuffledCells(GraphBaseline):
    """Fit and score a baseline after permuting cell features within graphs.

    Args:
        baseline: Unfitted baseline applied to the shuffled graphs. Its
            normalization_key is used.
        shuffle_seed: Seed of the permutations. The permutation of a graph is
            the same in training and test and across folds.
    """
    def __init__(self, baseline: GraphBaseline, shuffle_seed: int = 0):
        self.baseline = baseline
        self.shuffle_seed = shuffle_seed

    @property
    def normalization_key(self):
        """Return the wrapped baseline's node data key or feature transform."""
        return self.baseline.normalization_key

    def _shuffle(self, samples: List[GraphSample]) -> List[GraphSample]:
        """Return copies of the samples with permuted feature rows."""
        return [GraphSample(s.x[graph_rng(self.shuffle_seed, s, stream=3).permutation(s.n_cells)], s.edge_index, s.label, s.key) for s in samples]

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit a clone of the wrapped baseline on the shuffled samples."""
        self.baseline_ = clone(self.baseline).fit_samples(self._shuffle(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return self.baseline_.predict_proba_samples(self._shuffle(samples))[:, 1]

    @property
    def predict_instances_samples(self):
        """Return the fitted instance predictor for shuffled samples.

        The callable accepts prepared samples and returns the wrapped
        baseline's instance results in sample order.

        Raises:
            AttributeError: If the wrapped baseline has no instance predictor.
        """
        if not hasattr(self.baseline, 'predict_instances_samples'):
            raise AttributeError(f'{type(self.baseline).__name__} has no instance predictions')
        return lambda samples: self.baseline_.predict_instances_samples(self._shuffle(samples))
