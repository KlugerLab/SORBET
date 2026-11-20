"""Composition baselines built on cell clusters in place of cell types.

Cells are clustered by k-means on the standardized cells of the training
graphs, with up to cells_per_graph cells sampled per graph. The clustering uses
no labels. Each graph is described by fractions, which enter a standardized L2
logistic regression.

- ClusterComposition: The fraction of the cells of a graph in each cluster,
  optionally with the mean standardized marker profile of each cluster in the
  graph.
- CellularNeighborhoods: Cellular neighborhoods after Schurch, Bhate et al.,
  Cell 2020. The window of a cell is the cluster composition of its
  window_hops-hop neighborhood on the edges of the graph (Schurch et al. use
  the 10 nearest cells). Windows are clustered by k-means into neighborhoods. A
  graph is described by the fraction of its cells in each neighborhood.
"""
from typing import Callable, List, Union

import numpy as np
from sklearn.cluster import KMeans

from ._base import GraphBaseline, GraphSample, graph_rng, khop_balls, standardized_logistic

def _sample_rows(arrays: list, samples: List[GraphSample], n_per_graph: int, seed: int) -> np.ndarray:
    """Stack up to n_per_graph rows of each graph's array.

    Graphs with more rows are subsampled without replacement, with a generator
    specific to the graph (see graph_rng).
    """
    out = list()
    for a, s in zip(arrays, samples):
        out.append(a if len(a) <= n_per_graph else a[graph_rng(seed, s, stream=2).choice(len(a), size=n_per_graph, replace=False)])
    return np.vstack(out)

def _fractions(assignments: np.ndarray, n_clusters: int) -> np.ndarray:
    """Return the fraction of assignments in each of n_clusters clusters."""
    return np.bincount(assignments, minlength=n_clusters) / len(assignments)

class _CellClusters:
    """k-means clustering of standardized cells.

    The standardization and the clustering are fit on the training graphs only.

    Args:
        n_clusters: Number of k-means clusters.
        cells_per_graph: Maximum number of cells sampled per graph for the fit.
        seed: Seed of the cell sampling and of k-means.
    """
    def __init__(self, n_clusters: int, cells_per_graph: int, seed: int):
        self.n_clusters, self.cells_per_graph, self.seed = n_clusters, cells_per_graph, seed

    def fit(self, samples: List[GraphSample]):
        """Fit the standardization and k-means on sampled cells."""
        X = _sample_rows([s.x for s in samples], samples, self.cells_per_graph, self.seed)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed).fit((X - self.mean_) / self.scale_)
        return self

    def standardize(self, x: np.ndarray) -> np.ndarray:
        """Return x standardized with the fitted mean and scale."""
        return (x - self.mean_) / self.scale_

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the cluster index of each row of x."""
        return self.kmeans_.predict(self.standardize(x))

class ClusterComposition(GraphBaseline):
    """Classify graphs by cell-cluster proportions and optional profiles.

    Args:
        normalization_key: Node data key of the OmicsGraph features, or a
            callable (see Pseudobulk).
        n_clusters: Number of k-means clusters.
        profiles: Whether the features also include the mean standardized
            markers of each cluster in the graph (the cluster centroid if the
            cluster is absent from the graph).
        cells_per_graph: Number of training cells per graph used to fit the
            clustering.
        C: Inverse L2 penalty of the logistic regression.
        random_state: Seed of the cell sampling and of k-means.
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
        """Build one feature row per sample using the fitted cell clusters.

        The first columns are cell fractions in cluster-index order. If
        profiles is enabled, the mean standardized marker values of each
        cluster follow, in input marker order. The fitted centroid is used for
        a cluster absent from the sample.

        Args:
            samples: Prepared samples.

        Returns:
            Array of shape (n_samples, n_clusters), or (n_samples, n_clusters *
            (1 + n_markers)) with profiles.
        """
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
        """Fit the cell clusters, then the logistic regression."""
        self.clusters_ = _CellClusters(self.n_clusters, self.cells_per_graph, self.random_state).fit(samples)
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return self.model_.predict_proba(self.features(samples))[:, 1]

class CellularNeighborhoods(GraphBaseline):
    """Classify graphs by the proportions of cellular neighborhood types.

    Args:
        normalization_key: Node data key of the OmicsGraph features, or a
            callable (see Pseudobulk).
        n_cell_clusters: Number of k-means clusters of cells (the cell types of
            the windows).
        n_neighborhoods: Number of k-means clusters of windows (the cellular
            neighborhoods).
        window_hops: Window radius in graph hops. The window includes its
            center cell.
        cells_per_graph: Number of training cells (and windows) per graph used
            to fit each clustering.
        C: Inverse L2 penalty of the logistic regression.
        random_state: Seed of the sampling and of k-means.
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
        """Return fitted cell-cluster fractions for the window of each cell.

        Each window includes its center and the cells within window_hops.

        Args:
            sample: Prepared sample.

        Returns:
            Array of shape (n_cells, n_cell_clusters). Rows follow cell order
            and columns follow cell-cluster index order.
        """
        onehot = np.eye(self.n_cell_clusters)[self.clusters_.predict(sample.x)]
        B = khop_balls(sample, np.arange(sample.n_cells), self.window_hops)
        return (B @ onehot) / np.asarray(B.sum(axis=1))

    def features(self, samples: List[GraphSample]) -> np.ndarray:
        """Return one row of neighborhood fractions per prepared sample.

        Uses the fitted cell and neighborhood clusters.

        Args:
            samples: Prepared samples.

        Returns:
            Array of shape (n_samples, n_neighborhoods), with columns in
            neighborhood-cluster index order.
        """
        return np.vstack([_fractions(self.neighborhoods_.predict(self.windows(s)), self.n_neighborhoods) for s in samples])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit both clusterings, then the logistic regression."""
        self.clusters_ = _CellClusters(self.n_cell_clusters, self.cells_per_graph, self.random_state).fit(samples)
        W = _sample_rows([self.windows(s) for s in samples], samples, self.cells_per_graph, self.random_state)
        self.neighborhoods_ = KMeans(n_clusters=self.n_neighborhoods, n_init=10, random_state=self.random_state).fit(W)
        self.model_ = standardized_logistic(self.C).fit(self.features(samples), y)

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) for each prepared sample."""
        return self.model_.predict_proba(self.features(samples))[:, 1]
