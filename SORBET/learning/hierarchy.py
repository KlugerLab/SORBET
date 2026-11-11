"""Hierarchical partitions of a cell graph (cells -> patches -> regions -> ...), computed from the cell graph alone.

Each level is a graph Voronoi partition of the level below:
    1. anchors: nodes visited in a (optionally marker-weighted) random order; a node becomes an anchor unless it lies
       within `spacing` (graph distance, edge lengths in um) of an accepted anchor (Poisson-disk sampling on the graph;
       every connected component gets at least one anchor)
    2. assignment: every node joins its nearest anchor (multi-source Dijkstra), so the partition covers all nodes
    3. fragments: disconnected components lighter than a minimum weight (e.g., isolated cells) join the patch of the
       spatially nearest node outside them
The next level is built on the coarsened graph: patches are adjacent when any of their nodes are, with edge lengths
between patch centroids, and anchor weights summed over the patch.

Used by the hierarchical datasets (dataset_hierarchical.py) of the patch models. Only numpy / scipy.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

def cell_center(p) -> np.ndarray:
    """(x, y) of a point, or the area centroid of a polygon (vertex mean when degenerate); nan when missing
    """
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0: return np.full(2, np.nan)
    if len(p) >= 3:
        x, y = p[:, 0], p[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        a = cross.sum() / 2
        if abs(a) > 1e-12:
            return np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6 * a)
    return p.mean(axis=0)

def undirected_edges(edge_index: np.ndarray) -> np.ndarray:
    """(E x 2) unique undirected edges, i < j, from a (2 x E) edge_index or (E x 2) array; self-loops dropped
    """
    e = np.asarray(edge_index)
    if e.ndim == 2 and e.shape[0] == 2 and e.shape[1] != 2: e = e.T
    e = np.sort(e.reshape(-1, 2), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0).reshape(-1, 2)

def adjacency(n: int, edges: np.ndarray, coords: np.ndarray = None) -> sp.csr_matrix:
    """Symmetric adjacency from (E x 2) edges; weights are edge lengths with coords (floored at 1e-6, since zero
    weights are not edges), else 1
    """
    w = np.ones(len(edges)) if coords is None else \
        np.maximum(np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1), 1e-6)
    return sp.csr_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))

def weighted_order(rng: np.random.Generator, n: int, weights: np.ndarray = None, floor: float = 0.0) -> np.ndarray:
    """Random order of n nodes; with weights, a weighted permutation (sampling without replacement, Efraimidis-Spirakis)
    with probabilities (1 - floor) * w / sum(w) + floor / n (uniform when the weights sum to 0). Nodes of probability 0
    (floor 0, weight 0) come last in a random order (drawn after the others: with all probabilities > 0, the default,
    the draws and the order are those of the plain permutation)
    """
    if weights is None: return rng.permutation(n)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0)
    p = (1 - floor) * w / w.sum() + floor / n if w.sum() > 0 else np.full(n, 1 / n)
    keys = np.full(n, -np.inf)
    pos = p > 0
    keys[pos] = np.log(rng.random(pos.sum())) / p[pos]
    order = np.argsort(-keys, kind='stable')
    if pos.all(): return order
    first, zero = order[:pos.sum()], order[pos.sum():]
    return np.concatenate([first, zero[rng.permutation(len(zero))]])

def poisson_voronoi(G: sp.csr_matrix, spacing: float, order: np.ndarray, coords: np.ndarray = None,
        weights: np.ndarray = None, min_fragment: float = 0) -> tuple:
    """Graph Voronoi partition (see module docstring). G: weighted adjacency (edge lengths). Disconnected components
    whose total weight (default: node count) is below min_fragment are merged into the patch of the nearest node
    (coordinates) outside them. Returns patch index per node (consecutive), distance to its anchor (Euclidean for merged
    nodes), anchors (node index per patch), and the merged-node mask
    """
    blocked, anchors = np.zeros(G.shape[0], dtype=bool), list()
    for c in order:
        if blocked[c]: continue
        anchors.append(c)
        blocked |= np.isfinite(csgraph.dijkstra(G, indices=c, limit=spacing))
    anchors = np.array(anchors)
    dist, _, src = csgraph.dijkstra(G, indices=anchors, min_only=True, return_predecessors=True)
    lookup = np.full(G.shape[0], -1)
    lookup[anchors] = np.arange(len(anchors))
    patch = lookup[src]
    assert (patch >= 0).all(), 'Voronoi assignment left nodes uncovered'
    merged = np.zeros(len(patch), dtype=bool)
    if min_fragment > 0 and coords is not None:
        w = np.ones(len(patch)) if weights is None else weights
        _, comp = csgraph.connected_components(G, directed=False)
        merged = np.bincount(comp, weights=w)[comp] < min_fragment # nodes of small disconnected components
        if merged.any() and not merged.all():
            keep = np.where(~merged)[0]
            _, nearest = cKDTree(coords[keep]).query(coords[merged])
            patch = patch.copy()
            patch[merged] = patch[keep[nearest]]
            dist = dist.copy()
            dist[merged] = np.linalg.norm(coords[merged] - coords[anchors[patch[merged]]], axis=1)
        else:
            merged[:] = False
        used = np.unique(patch)
        relabel = np.full(len(anchors), -1)
        relabel[used] = np.arange(len(used))
        patch, anchors = relabel[patch], anchors[used]
    return patch, dist, anchors, merged

def coarsen(A: sp.csr_matrix, patch: np.ndarray, coords: np.ndarray, weights: np.ndarray = None) -> tuple:
    """Patch graph: patches adjacent when any of their nodes are; edge weights = distance between patch centroids
    (weighted by node weights, e.g., cell counts). Returns adjacency, centroids, summed weights, (E x 2) edges
    """
    P = patch.max() + 1
    w = np.ones(len(patch)) if weights is None else weights
    sizes = np.bincount(patch, weights=w, minlength=P)
    centroids = np.column_stack([np.bincount(patch, weights=coords[:, j] * w, minlength=P) for j in range(2)]) / sizes[:, None]
    C = A.tocoo()
    edges = undirected_edges(np.column_stack([patch[C.row], patch[C.col]]))
    return adjacency(P, edges, centroids), centroids, sizes, edges

@dataclass
class Hierarchy:
    """Levels 1..L above the cells. For level l (index l - 1): parent[l - 1] maps each level-(l - 1) node to its level-l
    node (level 0 = cells); edges[l - 1] are the level-l (E x 2) edges; sizes[l - 1] the cells per node; centroids[l - 1]
    their cell-weighted centroids; merged[l - 1] the level-(l - 1) nodes merged as fragments; anchors[l - 1] the
    level-(l - 1) node anchoring each level-l node
    """
    parent: List[np.ndarray]
    edges: List[np.ndarray]
    sizes: List[np.ndarray]
    centroids: List[np.ndarray]
    merged: List[np.ndarray]
    anchors: List[np.ndarray]

    def cell_groups(self, level: int) -> np.ndarray:
        """Node index of each cell at a level (1 = patches)
        """
        g = self.parent[0]
        for l in range(1, level): g = self.parent[l][g]
        return g

    @property
    def n_levels(self) -> int:
        return len(self.parent)

def build_hierarchy(coords: np.ndarray, edges: np.ndarray, spacings: List[float], rng: np.random.Generator,
        anchor_weights: Optional[np.ndarray] = None, anchor_floor: float = 0.0, min_fragment: float = 5,
        min_region_cells: float = 20) -> Hierarchy:
    """Nested partitions, one per spacing (um, increasing). coords: cells x 2 (um); edges: the cell graph (E x 2 or
    2 x E). Level 1 merges fragments below min_fragment cells, higher levels below min_region_cells cells. Anchor
    weights (e.g., a tumor marker; per cell) order the anchors of level 1 and, summed per node, of higher levels
    """
    assert all(a < b for a, b in zip(spacings, spacings[1:])), 'spacings must increase'
    n = len(coords)
    e = undirected_edges(edges)
    A, xy, w_cells = adjacency(n, e, coords), coords, np.ones(n)
    aw = None if anchor_weights is None else np.asarray(anchor_weights, dtype=np.float64)
    out = Hierarchy(list(), list(), list(), list(), list(), list())
    for level, spacing in enumerate(spacings):
        order = weighted_order(rng, A.shape[0], aw, anchor_floor)
        groups, _, anchors, merged = poisson_voronoi(A, spacing, order, xy, w_cells, min_fragment if level == 0 else min_region_cells)
        A, xy, w_cells, e = coarsen(A, groups, xy, w_cells)
        if aw is not None: aw = np.bincount(groups, weights=aw, minlength=groups.max() + 1)
        out.parent.append(groups); out.edges.append(e); out.sizes.append(w_cells); out.centroids.append(xy); out.merged.append(merged)
        out.anchors.append(anchors)
    return out
