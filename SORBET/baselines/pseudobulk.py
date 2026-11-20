"""Pseudobulk baselines on one pooled feature vector per graph.

The features are pooled over all cells of a graph and enter a standardized L2
logistic regression on graphs. There is no spatial information and no
cell-level training.

- Pseudobulk: Per-marker statistics (default: the mean) of a node data key over
  all cells of a graph.
- CountPseudobulk: The summed raw counts of each gene over all cells of a graph
  (control probes left out), as log2 counts per million.
"""
from typing import Callable, List, Union

import numpy as np

from ._base import GraphBaseline, GraphSample, POOLS, standardized_logistic, to_sample

class Pseudobulk(GraphBaseline):
    """Classify graphs by per-marker statistics pooled over all cells.

    Args:
        normalization_key: Node data key of the OmicsGraph features (None: the
            unnormalized data; required for PyG Data objects). A callable maps
            an OmicsGraph to its features of shape (n_cells, n_markers).
        pooling: Names of statistics in SORBET.baselines._base.POOLS,
            concatenated in this order. The default is the mean.
        C: Inverse L2 penalty of the logistic regression.
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, pooling: List[str] = ("mean",), C: float = 0.1):
        self.normalization_key = normalization_key
        self.pooling = pooling
        self.C = C

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        """Pool the cells of each sample into one feature row.

        This method can be called before fitting.

        Args:
            samples: Prepared samples.

        Returns:
            Array of shape (n_samples, len(pooling) * n_markers). Columns are
            grouped by the requested pooling statistics in order, with the
            input marker order preserved within each group.
        """
        return np.vstack([np.concatenate([POOLS[p](s.x) for p in self.pooling]) for s in samples])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit the logistic regression on the pooled features."""
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return self.model_.predict_proba(self.features(samples))[:, 1]

# Name prefixes of control probes (negative probes, system controls and
# blanks) in imaging transcriptomics panels.
CONTROL_PROBES = ("NegPrb", "Negative", "SystemControl", "Blank")

class CountPseudobulk(GraphBaseline):
    """Classify graphs by log2 counts per million of summed raw counts.

    The raw counts of each gene are summed over all cells of a graph. Markers
    whose names start with a prefix in CONTROL_PROBES are left out. The
    features are

        log2((count + 0.5) / (library + 1) * 1e6)

    where library is the summed count of the graph over the kept genes. They
    enter a standardized L2 logistic regression. The node data must be raw
    counts (non-negative integers), which is checked. Only OmicsGraph objects
    are accepted.

    Args:
        normalization_key: Node data key of the raw counts. The default is the
            unnormalized data.
        C: Inverse L2 penalty of the logistic regression.

    Raises:
        AssertionError: On fit or prediction, if the node data are not raw
            counts or a graph is not an OmicsGraph.
    """
    def __init__(self, normalization_key: str = "non_normalized", C: float = 0.1):
        self.normalization_key = normalization_key
        self.C = C

    def _genes(self, graph) -> np.ndarray:
        """Return the raw counts of a graph without control probes."""
        names, X = graph.get_node_data(self.normalization_key)
        X = np.asarray(X)[:, [i for i, n in enumerate(names) if not str(n).startswith(CONTROL_PROBES)]]
        assert X.min() >= 0 and np.allclose(X, np.round(X)), f'{self.normalization_key}: not raw counts (negative or non-integer values)'
        return X

    def _samples(self, graphs) -> List[GraphSample]:
        """Convert OmicsGraph objects to samples of checked raw counts."""
        return [to_sample(g, self._genes) for g in graphs]

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        """Return one row of log2 counts per million per prepared sample.

        Samples must already contain raw counts for the retained genes, as
        prepared by the graph conversion of this estimator. This method can be
        called before fitting.

        Args:
            samples: Prepared samples.

        Returns:
            Array of shape (n_samples, n_genes), with columns in the retained
            gene order.
        """
        S = np.vstack([s.x.sum(0) for s in samples])
        return np.log2((S + 0.5) / (S.sum(1, keepdims=True) + 1) * 1e6)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit the logistic regression on the log2 counts per million."""
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return self.model_.predict_proba(self.features(samples))[:, 1]
