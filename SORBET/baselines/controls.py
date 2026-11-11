"""Null and reference baselines.
    Prior: the training label rate, predicted for every graph
    ShuffledCells: a baseline fitted and applied to graphs whose cell feature rows are permuted at random within each
        graph (the edges kept, so every neighborhood is a random sample of the graph's cells)
"""
from typing import Callable, List, Union

import numpy as np
from sklearn.base import clone

from ._base import GraphBaseline, GraphSample, graph_rng

class Prior(GraphBaseline):
    def __init__(self, normalization_key: Union[str, Callable, None] = None):
        self.normalization_key = normalization_key

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.rate_ = float(np.mean(y))

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return np.full(len(samples), self.rate_)

class ShuffledCells(GraphBaseline):
    """
    Args:
        baseline: the (unfitted) baseline applied to the shuffled graphs; its normalization_key is used
        shuffle_seed: seed of the permutations (per graph, the same in training and test and across folds)
    """
    def __init__(self, baseline: GraphBaseline, shuffle_seed: int = 0):
        self.baseline = baseline
        self.shuffle_seed = shuffle_seed

    @property
    def normalization_key(self):
        return self.baseline.normalization_key

    def _shuffle(self, samples: List[GraphSample]) -> List[GraphSample]:
        return [GraphSample(s.x[graph_rng(self.shuffle_seed, s, stream=3).permutation(s.n_cells)], s.edge_index, s.label, s.key) for s in samples]

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.baseline_ = clone(self.baseline).fit_samples(self._shuffle(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return self.baseline_.predict_proba_samples(self._shuffle(samples))[:, 1]

    @property
    def predict_instances_samples(self):
        """Instance predictions of the wrapped baseline on the shuffled graphs (only if the baseline has them)
        """
        if not hasattr(self.baseline, 'predict_instances_samples'):
            raise AttributeError(f'{type(self.baseline).__name__} has no instance predictions')
        return lambda samples: self.baseline_.predict_instances_samples(self._shuffle(samples))
