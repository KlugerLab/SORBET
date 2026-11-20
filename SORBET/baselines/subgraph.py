"""Linear subgraph baseline on pooled k-hop neighborhoods.

Subgraphs are the k-hop neighborhoods around uniformly drawn anchor cells. Each
subgraph is pooled per marker (default: the mean of each marker over the cells
of the subgraph) and labeled with the label of its graph. A standardized L2
logistic regression is fit on subgraphs. The prediction of a graph is the mean
probability of its subgraphs.
"""
from typing import Callable, List, Union

import numpy as np

from ._base import GraphBaseline, GraphSample, adjacency, khop_balls, pool_rows, graph_rng, graph_balanced_weights
from ._base import standardized_logistic, fit_pipeline

class SubgraphLinear(GraphBaseline):
    """Classify graphs by averaging their fitted subgraph probabilities.

    Args:
        normalization_key: Node data key of the OmicsGraph features, or a
            callable (see Pseudobulk).
        n_hops: Neighborhood radius in graph hops.
        n_subgraphs: Number of anchors per graph and draw, drawn without
            replacement (all cells if a graph has fewer).
        pooling: Names of statistics in SORBET.baselines._base.POOLS over the
            cells of each subgraph, concatenated in this order.
        train_draws: Number of anchor draws per graph pooled for training.
        test_draws: Number of anchor draws averaged per predicted graph.
        C: Inverse L2 penalty of the logistic regression.
        random_state: Seed of the anchor draws. The draws are specific to the
            graph, so the anchors of a graph do not depend on the split.
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, n_hops: int = 3, n_subgraphs: int = 50,
            pooling: List[str] = ("mean",), train_draws: int = 1, test_draws: int = 20, C: float = 0.1, random_state: int = 0):
        self.normalization_key = normalization_key
        self.n_hops = n_hops
        self.n_subgraphs = n_subgraphs
        self.pooling = pooling
        self.train_draws, self.test_draws = train_draws, test_draws
        self.C = C
        self.random_state = random_state

    def anchors(self, sample: GraphSample, n_draws: int, stream: int) -> np.ndarray:
        """Draw anchor cells uniformly, n_draws times.

        Args:
            sample: Prepared sample.
            n_draws: Number of draws. Each draw takes min(n_subgraphs, n_cells)
                cells without replacement.
            stream: Random stream of the draws (see graph_rng). Training uses 0
                and prediction uses 1.

        Returns:
            Cell row indices of all draws, concatenated in draw order.
        """
        rng = graph_rng(self.random_state, sample, stream)
        n = min(self.n_subgraphs, sample.n_cells)
        return np.concatenate([rng.choice(sample.n_cells, size=n, replace=False) for _ in range(n_draws)])

    def features(self, sample: GraphSample, anchors: np.ndarray) -> np.ndarray:
        """Pool a k-hop neighborhood for each anchor cell index.

        This method can be called before fitting.

        Args:
            sample: Prepared sample.
            anchors: Cell row indices of the anchors.

        Returns:
            Array of shape (n_anchors, len(pooling) * n_markers). Rows follow
            the supplied anchor order, including repeated indices. Columns are
            grouped by pooling statistic, then by input marker.
        """
        return pool_rows(sample.x, khop_balls(sample, anchors, self.n_hops, adjacency(sample)), self.pooling)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit the weighted logistic regression on training subgraphs."""
        X, Y, groups = list(), list(), list()
        for gi, (s, yi) in enumerate(zip(samples, y)):
            F = self.features(s, self.anchors(s, self.train_draws, stream=0))
            X.append(F); Y.append(np.full(len(F), yi)); groups.append(np.full(len(F), gi))
        groups = np.concatenate(groups)
        self.model_ = fit_pipeline(standardized_logistic(self.C), np.vstack(X), np.concatenate(Y), graph_balanced_weights(groups))

    def predict_instances_samples(self, samples: List[GraphSample]) -> list:
        """Return fitted subgraph predictions for each prepared sample.

        The graph prediction averages the probabilities across all draws of the
        graph.

        Args:
            samples: Prepared samples.

        Returns:
            List with one pair (anchors, probabilities) per sample. anchors
            holds the anchor cell row indices and probabilities the P(label 1)
            of their subgraphs, both in test draw order.
        """
        out = list()
        for s in samples:
            anchors = self.anchors(s, self.test_draws, stream=1)
            out.append((anchors, self.model_.predict_proba(self.features(s, anchors))[:, 1]))
        return out

    def predict_instances(self, graphs) -> list:
        """Return anchor indices and subgraph probabilities per graph.

        Args:
            graphs: OmicsGraph or PyG Data objects.

        Returns:
            List of (anchors, probabilities) pairs in graph order (see
            predict_instances_samples).
        """
        return self.predict_instances_samples(self._samples(graphs))

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return np.array([probs.mean() for _, probs in self.predict_instances_samples(samples)])
