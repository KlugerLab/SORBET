"""Pseudobulk baselines: one pooled feature vector per graph over all of its cells, then a standardized L2 logistic
regression on graphs. No spatial information and no cell-level training.

    Pseudobulk        per-marker statistics (default: the mean) of a node data key over all cells of a graph
    CountPseudobulk   the summed raw counts of each gene over all cells of a graph (control probes left out), as log2
                      counts per million
"""
from typing import Callable, List, Union

import numpy as np

from ._base import GraphBaseline, GraphSample, POOLS, standardized_logistic, to_sample

class Pseudobulk(GraphBaseline):
    """Per-marker pooling statistics over all cells of a graph (default: the mean)

    Args:
        normalization_key: node data key of the OmicsGraphs (None: raw data, or torch graphs); a callable maps an
            OmicsGraph to its cells x markers features
        pooling: statistics of POOLS, concatenated in this order
        C: inverse L2 penalty of the logistic regression
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, pooling: List[str] = ("mean",), C: float = 0.1):
        self.normalization_key = normalization_key
        self.pooling = pooling
        self.C = C

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        return np.vstack([np.concatenate([POOLS[p](s.x) for p in self.pooling]) for s in samples])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return self.model_.predict_proba(self.features(samples))[:, 1]

CONTROL_PROBES = ("NegPrb", "Negative", "SystemControl", "Blank") # CosMx control probe name prefixes

class CountPseudobulk(GraphBaseline):
    """Summed raw counts of each gene over all cells of a graph (node data normalization_key, default non_normalized;
    the markers starting with CONTROL_PROBES left out), as log2((count + 0.5) / (library + 1) * 1e6), the library the
    graph's summed counts over the kept genes; standardized L2 logistic regression. The counts must be raw counts
    (non-negative integers; checked)

    Args:
        normalization_key: the node data key of the raw counts
        C: inverse L2 penalty of the logistic regression
    """
    def __init__(self, normalization_key: str = "non_normalized", C: float = 0.1):
        self.normalization_key = normalization_key
        self.C = C

    def _genes(self, graph) -> np.ndarray:
        names, X = graph.get_node_data(self.normalization_key)
        X = np.asarray(X)[:, [i for i, n in enumerate(names) if not str(n).startswith(CONTROL_PROBES)]]
        assert X.min() >= 0 and np.allclose(X, np.round(X)), f'{self.normalization_key}: not raw counts (negative or non-integer values)'
        return X

    def _samples(self, graphs) -> List[GraphSample]:
        return [to_sample(g, self._genes) for g in graphs]

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        S = np.vstack([s.x.sum(0) for s in samples])
        return np.log2((S + 0.5) / (S.sum(1, keepdims=True) + 1) * 1e6)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return self.model_.predict_proba(self.features(samples))[:, 1]
