"""Linear subgraph baseline: k-hop neighborhoods around uniformly drawn anchor cells, pooled per marker, then a
standardized L2 logistic regression on subgraphs (each labeled with its graph's label). A graph's prediction is the mean
probability of its subgraphs. Default pooling: the mean of each marker over the subgraph's cells.
"""
from typing import Callable, List, Union

import numpy as np

from ._base import GraphBaseline, GraphSample, adjacency, khop_balls, pool_rows, graph_rng, graph_balanced_weights
from ._base import standardized_logistic, fit_pipeline

class SubgraphLinear(GraphBaseline):
    """
    Args:
        normalization_key: node data key of the OmicsGraphs (see Pseudobulk)
        n_hops: neighborhood radius in graph hops
        n_subgraphs: anchors drawn per graph and draw (without replacement; all cells if a graph has fewer)
        pooling: statistics of POOLS over the cells of each subgraph, concatenated
        train_draws, test_draws: anchor draws pooled for training / averaged per test graph
        C: inverse L2 penalty of the logistic regression
        random_state: seed of the anchor draws (per graph, so a graph's anchors do not depend on the split)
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
        """Anchor cells of n_draws uniform draws, concatenated
        """
        rng = graph_rng(self.random_state, sample, stream)
        n = min(self.n_subgraphs, sample.n_cells)
        return np.concatenate([rng.choice(sample.n_cells, size=n, replace=False) for _ in range(n_draws)])

    def features(self, sample: GraphSample, anchors: np.ndarray) -> np.ndarray:
        return pool_rows(sample.x, khop_balls(sample, anchors, self.n_hops, adjacency(sample)), self.pooling)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        X, Y, groups = list(), list(), list()
        for gi, (s, yi) in enumerate(zip(samples, y)):
            F = self.features(s, self.anchors(s, self.train_draws, stream=0))
            X.append(F); Y.append(np.full(len(F), yi)); groups.append(np.full(len(F), gi))
        groups = np.concatenate(groups)
        self.model_ = fit_pipeline(standardized_logistic(self.C), np.vstack(X), np.concatenate(Y), graph_balanced_weights(groups))

    def predict_instances_samples(self, samples: List[GraphSample]) -> list:
        """(anchor cells, subgraph probabilities) per graph
        """
        out = list()
        for s in samples:
            anchors = self.anchors(s, self.test_draws, stream=1)
            out.append((anchors, self.model_.predict_proba(self.features(s, anchors))[:, 1]))
        return out

    def predict_instances(self, graphs) -> list:
        return self.predict_instances_samples(self._samples(graphs))

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return np.array([probs.mean() for _, probs in self.predict_instances_samples(samples)])
