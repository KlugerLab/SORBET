"""Shared input handling and estimator base class of the baselines.

Every baseline is a graph-level binary classifier with an sklearn interface:

    fit(graphs, y=None) -> self
    predict_proba(graphs) -> array of shape (n_graphs, 2)

Graphs are OmicsGraph objects or PyG Data objects with x, edge_index and y (for
example from SORBET.learning.omicsgraph_to_torch). For an OmicsGraph, node
features are read with get_node_data(normalization_key), so a baseline can be
pointed at any normalization stored in the graphs. The normalization of a PyG
Data object was fixed at conversion, so its normalization_key must be None.

Each graph is converted to a GraphSample, called a sample throughout the
baselines. Labels default to the graph labels. Splits, hyperparameter sweeps
and output files are handled outside the baselines (see
SORBET.baselines.evaluation).
"""
from dataclasses import dataclass
from typing import Callable, List, Union, Optional
import weakref
import zlib

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Pooling statistics per marker over the rows (cells) of an array. "sd" is
# the population standard deviation (ddof 0).
POOLS = {
        "mean": lambda x: x.mean(axis=0),
        "max": lambda x: x.max(axis=0),
        "sd": lambda x: x.std(axis=0),
        "q10": lambda x: np.quantile(x, 0.1, axis=0),
        "q50": lambda x: np.quantile(x, 0.5, axis=0),
        "q90": lambda x: np.quantile(x, 0.9, axis=0)
        }

@dataclass
class GraphSample:
    """Arrays of one graph, as used by the baselines.

    Attributes:
        x: Node features of shape (n_cells, n_markers).
        edge_index: Undirected edges as cell row indices, of shape (2, 2 *
            n_edges) with each edge in both directions.
        label: Binary label of the graph.
        key: Stable integer derived from the graph's cell IDs (from its
            edges when it has none). It seeds per-graph randomness
            identically across folds (see graph_rng). Graphs with identical
            cell-ID lists share it and therefore share their random draws.
    """
    x: np.ndarray
    edge_index: np.ndarray
    label: int
    key: int
    markers: Optional[tuple] = None  # ordered raw-count features for CountPseudobulk

    @property
    def n_cells(self) -> int:
        """Return the number of cell rows in the feature matrix."""
        return self.x.shape[0]

# OmicsGraph -> (edge_index, key). The networkx traversal is done once per
# graph.
_edge_cache = weakref.WeakKeyDictionary()

def _omicsgraph_edges(igraph) -> tuple:
    """Return the cached (edge_index, key) pair of an OmicsGraph.

    edge_index has shape (2, 2 * n_edges) with each edge in both directions.
    key is the CRC-32 of the cell IDs.
    """
    if igraph not in _edge_cache:
        vertex_mapping = {vertex: vidx for vidx, vertex in enumerate(igraph.vertices)}
        edges = np.array([[vertex_mapping[ei], vertex_mapping[ej]] for ei, ej in igraph.graph.edges()], dtype=int).reshape(-1, 2).T
        key = zlib.crc32(np.asarray(igraph.vertices).astype(str).astype(bytes).tobytes())
        _edge_cache[igraph] = (np.hstack([edges, edges[::-1]]), key)
    return _edge_cache[igraph]

def to_sample(graph, normalization_key: Union[str, Callable, None]) -> GraphSample:
    """Convert an OmicsGraph or PyG Data object to a GraphSample.

    Args:
        graph: OmicsGraph, or PyG Data object with x, edge_index and y.
        normalization_key: For an OmicsGraph, the node data key of the features
            (None: the unnormalized data), or a callable that maps the graph to
            an array of shape (n_cells, n_markers). Must be None for a PyG Data
            object.

    Returns:
        The GraphSample. Its key is the CRC-32 of the cell IDs (OmicsGraph) or
        of edge_index (PyG Data).

    Raises:
        AssertionError: If normalization_key is not None for a PyG Data object,
            or if the features are not a two-dimensional array with at least
            one cell.
    """
    if hasattr(graph, 'get_node_data'):
        if callable(normalization_key):
            x = normalization_key(graph)
        else:
            x = graph.get_node_data(normalization_key)[1]
        edge_index, key = _omicsgraph_edges(graph)
        label = int(np.ravel(graph.graph_label)[0])
    else:
        assert normalization_key is None, 'torch graphs carry a fixed normalization; use normalization_key=None'
        x, edge_index = graph.x.numpy(), graph.edge_index.numpy()
        label = int(np.ravel(graph.y.numpy())[0])
        key = zlib.crc32(np.ascontiguousarray(edge_index).tobytes())
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and x.shape[0] > 0, f'Node features must be cells x markers (got {x.shape})'
    return GraphSample(x, edge_index, label, key)

def graph_rng(seed: int, sample: GraphSample, stream: int = 0) -> np.random.Generator:
    """Return a random generator specific to a seed, graph and stream.

    The generator depends on the key of the sample and not on its position in a
    split, so a graph gets the same random draws in every fold.

    Args:
        seed: Base seed.
        sample: GraphSample whose key is used.
        stream: Integer that separates independent uses of the same seed and
            graph.

    Returns:
        A NumPy random generator.
    """
    return np.random.default_rng([seed, sample.key, stream])

def adjacency(sample: GraphSample) -> sp.csr_matrix:
    """Return the binary adjacency matrix with self-loops (A + I).

    Args:
        sample: GraphSample providing the edges.

    Returns:
        Sparse matrix of shape (n_cells, n_cells) whose stored entries are 1.
    """
    n, ei = sample.n_cells, sample.edge_index
    A = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)) + sp.identity(n, format='csr')
    A.data[:] = 1.0
    return A

def khop_balls(sample: GraphSample, centers: np.ndarray, n_hops: int, A: Optional[sp.csr_matrix] = None) -> sp.csr_matrix:
    """Return indicator rows of the k-hop neighborhood of each center.

    Args:
        sample: GraphSample providing the edges.
        centers: Cell row indices, one per output row.
        n_hops: Neighborhood radius in graph hops.
        A: Optional result of adjacency(sample), to avoid recomputing it.

    Returns:
        Sparse binary matrix of shape (n_centers, n_cells). Row i marks the
        cells within n_hops of centers[i], the center included.
    """
    A = adjacency(sample) if A is None else A
    B = sp.csr_matrix((np.ones(len(centers)), (np.arange(len(centers)), centers)), shape=(len(centers), sample.n_cells))
    for _ in range(n_hops):
        B = B @ A
        B.data[:] = 1.0
    return B

def pool_rows(X: np.ndarray, B: sp.csr_matrix, pooling: List[str]) -> np.ndarray:
    """Pool marker values over the cells marked in each indicator row.

    Args:
        X: Node features of shape (n_cells, n_markers).
        B: Sparse binary indicator matrix of shape (n_rows, n_cells), for
            example from khop_balls. Every row must mark at least one cell.
        pooling: Names of statistics in POOLS.

    Returns:
        Array of shape (n_rows, len(pooling) * n_markers), with the statistics
        concatenated in pooling order.
    """
    sizes = np.asarray(B.sum(axis=1)).ravel()
    out = list()
    for p in pooling:
        if p == "mean":
            out.append((B @ X) / sizes[:, None])
        else:
            out.append(np.vstack([POOLS[p](X[B.indices[B.indptr[i]:B.indptr[i + 1]]]) for i in range(B.shape[0])]))
    return np.hstack(out)

def graph_balanced_weights(groups: np.ndarray) -> np.ndarray:
    """Return weights that give every group the same total weight.

    Args:
        groups: Group (graph) identifier of each instance.

    Returns:
        Weights of shape (n_instances,): 1 / group size, rescaled to mean 1.
    """
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return w / w.mean()

def standardized_logistic(C: float):
    """Build a pipeline of StandardScaler and L2 logistic regression.

    Args:
        C: Inverse L2 penalty of the logistic regression.

    Returns:
        The unfitted sklearn pipeline.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))

def fit_pipeline(model, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
    """Fit a pipeline, routing sample weights to its final estimator.

    Args:
        model: sklearn pipeline.
        X: Features of shape (n_instances, n_features).
        y: Labels of shape (n_instances,).
        sample_weight: Optional weights of shape (n_instances,).

    Returns:
        The fitted pipeline.
    """
    if sample_weight is None: return model.fit(X, y)
    return model.fit(X, y, **{f'{model.steps[-1][0]}__sample_weight': sample_weight})

class GraphBaseline(ClassifierMixin, BaseEstimator):
    """Fit and score binary classifiers on whole graphs.

    Use fit and predict_proba with OmicsGraph or PyG Data objects. Use
    fit_samples and predict_proba_samples when the graphs have already been
    converted to GraphSample objects. Subclasses set normalization_key and
    implement fitting (_fit) and positive-class scoring (_predict) on prepared
    samples.
    """
    def _samples(self, graphs) -> List[GraphSample]:
        """Convert graphs to GraphSample objects with normalization_key."""
        return [to_sample(g, self.normalization_key) for g in graphs]

    def fit(self, graphs, y=None):
        """Fit the baseline on graphs and return the fitted estimator.

        Args:
            graphs: OmicsGraph or PyG Data objects in training order.
            y: Optional binary labels in graph order. If omitted, use the
                stored label of each graph.

        Returns:
            The fitted estimator.

        Raises:
            AssertionError: If a label is not 0 or 1, or if a graph cannot be
                converted (see to_sample).
        """
        return self.fit_samples(self._samples(graphs), y)

    def predict_proba(self, graphs) -> np.ndarray:
        """Return probabilities for a fitted baseline in graph order.

        Args:
            graphs: OmicsGraph or PyG Data objects.

        Returns:
            Array of shape (n_graphs, 2). The columns contain P(label 0) and
            P(label 1), respectively.
        """
        return self.predict_proba_samples(self._samples(graphs))

    def predict(self, graphs) -> np.ndarray:
        """Return the predicted label of each graph.

        The label is 1 where P(label 1) >= 0.5. This method makes sklearn
        utilities such as score work.

        Args:
            graphs: OmicsGraph or PyG Data objects.

        Returns:
            Integer array of shape (n_graphs,).
        """
        return (self.predict_proba(graphs)[:, 1] >= 0.5).astype(int)

    def fit_samples(self, samples: List[GraphSample], y=None):
        """Fit the baseline on prepared graph samples.

        Args:
            samples: One prepared sample per graph.
            y: Optional binary labels in sample order. If omitted, use the
                stored label of each sample.

        Returns:
            The fitted estimator.

        Raises:
            AssertionError: If a label is not 0 or 1.
        """
        y = np.array([s.label for s in samples]) if y is None else np.asarray(y).astype(int)
        assert set(np.unique(y)) <= {0, 1}, 'Binary labels (0 / 1) expected'
        self.classes_ = np.array([0, 1])
        self._fit(samples, y)
        return self

    def predict_proba_samples(self, samples: List[GraphSample]) -> np.ndarray:
        """Predict probabilities for prepared samples with the fitted baseline.

        Args:
            samples: One prepared sample per graph.

        Returns:
            Array of shape (n_samples, 2) with rows in input order and columns
            for labels 0 and 1, respectively.
        """
        p = np.asarray(self._predict(samples), dtype=np.float64)
        return np.column_stack([1 - p, p])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        """Fit on prepared samples with labels y. Subclasses implement this."""
        raise NotImplementedError

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        """Return P(label 1) per sample. Subclasses implement this."""
        raise NotImplementedError
