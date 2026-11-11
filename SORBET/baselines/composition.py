"""Composition baselines: cell clusters (k-means on standardized cells of the training graphs, up to cells_per_graph
sampled per graph; label-free) in place of cell types; graphs are described by fractions, then a standardized L2
logistic regression.
    ClusterComposition: the fraction of a graph's cells in each cluster, optionally with the mean standardized marker
        profile of each cluster in the graph
    CellularNeighborhoods: cellular neighborhoods after Schurch, Bhate et al., Cell 2020. Each cell's window is the cluster
        composition of its window_hops-hop neighborhood on the graph's edges (Schurch et al.: the 10 nearest cells);
        windows are clustered (k-means) into neighborhoods; a graph is described by the fraction of its cells in each
        neighborhood
"""
from typing import Callable, List, Union

import numpy as np
from sklearn.cluster import KMeans

from ._base import GraphBaseline, GraphSample, graph_rng, khop_balls, standardized_logistic

def _sample_rows(arrays: list, samples: List[GraphSample], n_per_graph: int, seed: int) -> np.ndarray:
    """Up to n_per_graph rows of each graph's array, drawn per graph
    """
    out = list()
    for a, s in zip(arrays, samples):
        out.append(a if len(a) <= n_per_graph else a[graph_rng(seed, s, stream=2).choice(len(a), size=n_per_graph, replace=False)])
    return np.vstack(out)

def _fractions(assignments: np.ndarray, n_clusters: int) -> np.ndarray:
    return np.bincount(assignments, minlength=n_clusters) / len(assignments)

class _CellClusters:
    """k-means on standardized cells (fit on training graphs only)
    """
    def __init__(self, n_clusters: int, cells_per_graph: int, seed: int):
        self.n_clusters, self.cells_per_graph, self.seed = n_clusters, cells_per_graph, seed

    def fit(self, samples: List[GraphSample]):
        X = _sample_rows([s.x for s in samples], samples, self.cells_per_graph, self.seed)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed).fit((X - self.mean_) / self.scale_)
        return self

    def standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.scale_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.kmeans_.predict(self.standardize(x))

class ClusterComposition(GraphBaseline):
    """
    Args:
        normalization_key: node data key of the OmicsGraphs (see Pseudobulk)
        n_clusters: k-means clusters
        profiles: also the mean standardized markers of each cluster in the graph (the cluster centroid if absent)
        cells_per_graph: training cells per graph used to fit the clustering
        C: inverse L2 penalty of the logistic regression
        random_state: seed of the cell sampling and k-means
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, n_clusters: int = 10, profiles: bool = False,
            cells_per_graph: int = 1000, C: float = 0.1, random_state: int = 0):
        self.normalization_key = normalization_key
        self.n_clusters = n_clusters
        self.profiles = profiles
        self.cells_per_graph = cells_per_graph
        self.C = C
        self.random_state = random_state

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        rows = list()
        for s in samples:
            assignments = self.clusters_.predict(s.x)
            feats = [_fractions(assignments, self.n_clusters)]
            if self.profiles:
                z = self.clusters_.standardize(s.x)
                centers = self.clusters_.kmeans_.cluster_centers_
                feats.extend(z[assignments == k].mean(axis=0) if (assignments == k).any() else centers[k] for k in range(self.n_clusters))
            rows.append(np.concatenate(feats))
        return np.vstack(rows)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.clusters_ = _CellClusters(self.n_clusters, self.cells_per_graph, self.random_state).fit(samples)
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return self.model_.predict_proba(self.features(samples))[:, 1]

class CellularNeighborhoods(GraphBaseline):
    """
    Args:
        normalization_key: node data key of the OmicsGraphs (see Pseudobulk)
        n_cell_clusters: k-means clusters of cells (the cell types of the windows)
        n_neighborhoods: k-means clusters of windows (the cellular neighborhoods)
        window_hops: window radius in graph hops (the cell included)
        cells_per_graph: training cells (and windows) per graph used to fit each clustering
        C: inverse L2 penalty of the logistic regression
        random_state: seed of the sampling and k-means
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, n_cell_clusters: int = 10, n_neighborhoods: int = 10,
            window_hops: int = 1, cells_per_graph: int = 1000, C: float = 0.1, random_state: int = 0):
        self.normalization_key = normalization_key
        self.n_cell_clusters, self.n_neighborhoods = n_cell_clusters, n_neighborhoods
        self.window_hops = window_hops
        self.cells_per_graph = cells_per_graph
        self.C = C
        self.random_state = random_state

    def windows(self, sample: GraphSample) -> np.ndarray:
        """Cluster fractions of each cell's window (cells x n_cell_clusters)
        """
        onehot = np.eye(self.n_cell_clusters)[self.clusters_.predict(sample.x)]
        B = khop_balls(sample, np.arange(sample.n_cells), self.window_hops)
        return (B @ onehot) / np.asarray(B.sum(axis=1))

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        return np.vstack([_fractions(self.neighborhoods_.predict(self.windows(s)), self.n_neighborhoods) for s in samples])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        self.clusters_ = _CellClusters(self.n_cell_clusters, self.cells_per_graph, self.random_state).fit(samples)
        W = _sample_rows([self.windows(s) for s in samples], samples, self.cells_per_graph, self.random_state)
        self.neighborhoods_ = KMeans(n_clusters=self.n_neighborhoods, n_init=10, random_state=self.random_state).fit(W)
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return self.model_.predict_proba(self.features(samples))[:, 1]
