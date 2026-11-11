"""Shared input handling and estimator base class of the baselines.

Every baseline is a graph-level classifier with an sklearn interface:
    fit(graphs, y=None) -> self
    predict_proba(graphs) -> (n_graphs, 2) array
Graphs are OmicsGraph objects (node features read with get_node_data(normalization_key), so a baseline can be pointed at
any normalization stored in the graphs) or torch_geometric Data objects with x, edge_index and y (e.g., the full torch
graphs of preprocess_subgraphs_for_torch / TorchOmicsDataset, whose normalization was fixed at preprocessing; their
normalization_key must be None). Labels default to the graph labels. Splits, hyperparameter sweeps and output files are
handled outside the baselines (see evaluation.py).
"""
from dataclasses import dataclass
from typing import Callable, List, Union
import weakref
import zlib

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    """Arrays of one graph: node features (cells x markers), undirected edge_index (both directions), label and a stable
    per-graph key (used to seed per-graph randomness identically across folds)
    """
    x: np.ndarray
    edge_index: np.ndarray
    label: int
    key: int

    @property
    def n_cells(self) -> int:
        return self.x.shape[0]

_edge_cache = weakref.WeakKeyDictionary() # OmicsGraph -> (edge_index, key); the networkx traversal is done once per graph

def _omicsgraph_edges(igraph) -> tuple:
    if igraph not in _edge_cache:
        vertex_mapping = {vertex: vidx for vidx, vertex in enumerate(igraph.vertices)}
        edges = np.array([[vertex_mapping[ei], vertex_mapping[ej]] for ei, ej in igraph.graph.edges()], dtype=int).reshape(-1, 2).T
        key = zlib.crc32(np.asarray(igraph.vertices).astype(str).astype(bytes).tobytes())
        _edge_cache[igraph] = (np.hstack([edges, edges[::-1]]), key)
    return _edge_cache[igraph]

def to_sample(graph, normalization_key: Union[str, Callable, None]) -> GraphSample:
    """GraphSample of an OmicsGraph (node data of normalization_key, or normalization_key(graph) -> cells x markers when
    callable) or of a torch_geometric Data object (normalization_key None)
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
    """Generator for per-graph randomness, seeded by the seed and the graph (not by its position in a split)
    """
    return np.random.default_rng([seed, sample.key, stream])

def adjacency(sample: GraphSample) -> sp.csr_matrix:
    """Binary adjacency with self-loops (A + I)
    """
    n, ei = sample.n_cells, sample.edge_index
    A = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)) + sp.identity(n, format='csr')
    A.data[:] = 1.0
    return A

def khop_balls(sample: GraphSample, centers: np.ndarray, n_hops: int, A: sp.csr_matrix = None) -> sp.csr_matrix:
    """Indicator matrix (centers x cells) of the n_hops-hop neighborhood of each center, the center included
    """
    A = adjacency(sample) if A is None else A
    B = sp.csr_matrix((np.ones(len(centers)), (np.arange(len(centers)), centers)), shape=(len(centers), sample.n_cells))
    for _ in range(n_hops):
        B = B @ A
        B.data[:] = 1.0
    return B

def pool_rows(X: np.ndarray, B: sp.csr_matrix, pooling: List[str]) -> np.ndarray:
    """Pooling statistics of X over the cells of each row of the indicator matrix B, concatenated in pooling order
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
    """Sample weights giving each group (graph) the same total weight (mean weight 1)
    """
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return w / w.mean()

def standardized_logistic(C: float):
    """StandardScaler + L2 logistic regression (inverse penalty C)
    """
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))

def fit_pipeline(model, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray = None):
    """Fits a pipeline, routing sample weights to its final estimator
    """
    if sample_weight is None: return model.fit(X, y)
    return model.fit(X, y, **{f'{model.steps[-1][0]}__sample_weight': sample_weight})

class GraphBaseline(ClassifierMixin, BaseEstimator):
    """Base class: converts graphs to GraphSamples and delegates to _fit(samples, y) / _predict(samples) -> P(y = 1).
    Subclasses define normalization_key as a constructor argument
    """
    def _samples(self, graphs) -> List[GraphSample]:
        return [to_sample(g, self.normalization_key) for g in graphs]

    def fit(self, graphs, y=None):
        return self.fit_samples(self._samples(graphs), y)

    def predict_proba(self, graphs) -> np.ndarray:
        """Per graph, [P(label 0), P(label 1)] (sklearn convention)
        """
        return self.predict_proba_samples(self._samples(graphs))

    def predict(self, graphs) -> np.ndarray:
        """Per graph, the predicted label (P(label 1) >= 0.5), so sklearn utilities (score, ...) work
        """
        return (self.predict_proba(graphs)[:, 1] >= 0.5).astype(int)

    def fit_samples(self, samples: List[GraphSample], y=None):
        y = np.array([s.label for s in samples]) if y is None else np.asarray(y).astype(int)
        assert set(np.unique(y)) <= {0, 1}, 'Binary labels (0 / 1) expected'
        self.classes_ = np.array([0, 1])
        self._fit(samples, y)
        return self

    def predict_proba_samples(self, samples: List[GraphSample]) -> np.ndarray:
        p = np.asarray(self._predict(samples), dtype=np.float64)
        return np.column_stack([1 - p, p])

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        raise NotImplementedError

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        raise NotImplementedError
