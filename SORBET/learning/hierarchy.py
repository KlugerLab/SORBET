"""Build hierarchical partitions of a cell graph.

The levels are cells -> patches -> regions -> ..., computed from the cell
graph and the cell coordinates alone. A node is a cell at level 0 and a
group of cells at every higher level. Each level is a graph Voronoi
partition of the level below:

1. Anchors. The nodes are visited in a random order, optionally weighted by
   their anchor weight. A node becomes an anchor unless it lies within
   spacing (graph distance, edge lengths in micrometers) of an accepted
   anchor. This is Poisson-disk sampling on the graph. Every connected
   component gets at least one anchor.
2. Assignment. Every node joins its nearest anchor (multi-source Dijkstra),
   so the partition covers all nodes.
3. Fragments. Disconnected components lighter than a minimum weight (for
   example isolated cells) join the patch of the spatially nearest node
   outside them.

The next level is built on the coarsened graph. Patches are adjacent when
any of their nodes are, the edge lengths are the distances between patch
centroids, and the anchor weights are summed over each patch.

SORBET.learning.dataset_hierarchical stores these partitions as banks of
draws for the patch models. This module needs only numpy and scipy.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

def cell_center(p) -> np.ndarray:
    """Return the center of a cell location.

    Args:
        p: A point (x, y) or the vertices of a polygon, shape (n, 2).

    Returns:
        Array of shape (2,). A point is returned as is. A polygon gives its
        area centroid, or the mean of its vertices when it is degenerate
        (fewer than three vertices, zero area, or an area so small against
        its extent that the centroid falls outside the bounding box of the
        vertices, as round-off gives for collinear vertices). An empty input
        gives (nan, nan).
    """
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0: return np.full(2, np.nan)
    if len(p) >= 3:
        x, y = p[:, 0], p[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        a = cross.sum() / 2
        if abs(a) > 1e-12:
            c = np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6 * a)
            # The centroid of a polygon lies within the bounding box of its
            # vertices. Outside it, the area is round-off (collinear vertices).
            if np.all(c >= p.min(axis=0)) and np.all(c <= p.max(axis=0)): return c
    return p.mean(axis=0)

def undirected_edges(edge_index: np.ndarray) -> np.ndarray:
    """Return the unique undirected edges of an edge array.

    Args:
        edge_index: Integer array of shape (2, E) or (E, 2). A (2, 2) array
            is ambiguous and is always read as (E, 2), that is, each row is
            one edge. Transpose a (2, E) array with E = 2 before the call.

    Returns:
        Integer array of shape (n_edges, 2) with one row (i, j), i < j, per
        edge, in lexicographic order. Self-loops are dropped.
    """
    e = np.asarray(edge_index)
    if e.ndim == 2 and e.shape[0] == 2 and e.shape[1] != 2: e = e.T
    e = np.sort(e.reshape(-1, 2), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0).reshape(-1, 2)

def adjacency(n: int, edges: np.ndarray, coords: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """Return the symmetric adjacency matrix of undirected edges.

    Args:
        n: Number of nodes.
        edges: Integer array of shape (E, 2), one row per undirected edge.
        coords: Optional node coordinates of shape (n, 2).

    Returns:
        Sparse matrix of shape (n, n). With coords the weights are the edge
        lengths, floored at 1e-6 because zero weights are not edges. Without
        coords the weights are 1.
    """
    w = np.ones(len(edges)) if coords is None else \
        np.maximum(np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1), 1e-6)
    return sp.csr_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))

def weighted_order(rng: np.random.Generator, n: int, weights: Optional[np.ndarray] = None, floor: float = 0.0) -> np.ndarray:
    """Return a random order of n nodes, optionally weighted.

    With weights the order is a weighted permutation (sampling without
    replacement, Efraimidis-Spirakis) with probabilities
    (1 - floor) * w / sum(w) + floor / n. Negative weights count as 0, and
    the probabilities are uniform when the weights sum to 0.

    Nodes of probability 0 (floor 0 and weight 0) come last, in a random
    order. They are drawn after the others. With all probabilities > 0 no
    extra draw is made and the order is that of the weighted permutation
    alone.

    Args:
        rng: Generator of the order.
        n: Number of nodes.
        weights: Optional anchor weights of shape (n,). None returns
            rng.permutation(n).
        floor: Uniform share of the probabilities, between 0 and 1.

    Returns:
        Integer array of shape (n,) with the node indices in visiting order.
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

def poisson_voronoi(G: sp.csr_matrix, spacing: float, order: np.ndarray, coords: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None, min_fragment: float = 0) -> tuple:
    """Partition a graph into Voronoi patches around Poisson-disk anchors.

    The nodes are visited in the given order, and a node becomes an anchor
    unless it lies within spacing of an accepted anchor. Every node then
    joins its nearest anchor (see the module docstring).

    With min_fragment > 0 and coords, the disconnected components whose
    total weight is below min_fragment are merged into the patch of the
    nearest node (by coordinates) outside them. Nothing is merged when every
    node lies in such a component. Patches emptied by the merge are removed
    and the remaining patches are renumbered.

    Args:
        G: Symmetric adjacency of shape (n, n), weighted by edge length.
        spacing: Graph distance within which an anchor blocks other anchors,
            in the units of the edge lengths.
        order: Node indices in visiting order (see weighted_order). It must
            contain every node.
        coords: Optional node coordinates of shape (n, 2). Needed for the
            merge.
        weights: Optional node weights of shape (n,) for the component
            weight. Defaults to 1 per node, so the weight is the node count.
        min_fragment: Minimum component weight. 0 disables the merge.

    Returns:
        A tuple (patch, dist, anchors, merged). patch, shape (n,), is the
        patch index per node, consecutive from 0. dist, shape (n,), is the
        graph distance of each node to its anchor, or the Euclidean distance
        for merged nodes. anchors, shape (n_patches,), is the anchor node of
        each patch. merged, shape (n,), is the boolean mask of the merged
        nodes.

    Raises:
        AssertionError: If a node is left without a patch, which happens
            when order omits all nodes of a connected component.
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
        # Nodes of small disconnected components.
        merged = np.bincount(comp, weights=w)[comp] < min_fragment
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

def coarsen(A: sp.csr_matrix, patch: np.ndarray, coords: np.ndarray, weights: Optional[np.ndarray] = None) -> tuple:
    """Return the patch graph of a partition.

    Patches are adjacent when any of their nodes are. The edge weights are
    the distances between the patch centroids, which are weighted means of
    the node coordinates.

    Args:
        A: Adjacency of the nodes, shape (n, n).
        patch: Patch index per node, shape (n,), consecutive from 0.
        coords: Node coordinates of shape (n, 2).
        weights: Optional node weights of shape (n,), for example the cells
            per node. Defaults to 1 per node.

    Returns:
        A tuple (adjacency, centroids, sizes, edges). adjacency is the
        sparse patch adjacency of shape (n_patches, n_patches). centroids
        has shape (n_patches, 2). sizes, shape (n_patches,), is the summed
        weight per patch. edges, shape (E, 2), are the undirected patch
        edges.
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
    """Hold the levels 1..L of a partition above the cells.

    Every field is a list with one entry per level. Entry l - 1 belongs to
    level l, and level 0 is the cells.

    Args:
        parent: parent[l - 1] maps each level-(l - 1) node to its level-l
            node.
        edges: edges[l - 1] are the undirected level-l edges, shape (E, 2).
        sizes: sizes[l - 1] is the number of cells per level-l node.
        centroids: centroids[l - 1] are the cell-weighted centroids of the
            level-l nodes, shape (n_nodes, 2).
        merged: merged[l - 1] is the boolean mask of the level-(l - 1) nodes
            merged as fragments.
        anchors: anchors[l - 1] is the level-(l - 1) node that anchors each
            level-l node.
    """
    parent: List[np.ndarray]
    edges: List[np.ndarray]
    sizes: List[np.ndarray]
    centroids: List[np.ndarray]
    merged: List[np.ndarray]
    anchors: List[np.ndarray]

    def cell_groups(self, level: int) -> np.ndarray:
        """Return the node of each cell at a level.

        Args:
            level: Level of the nodes. 1 gives the patches.

        Returns:
            Integer array of shape (n_cells,).
        """
        g = self.parent[0]
        for l in range(1, level): g = self.parent[l][g]
        return g

    @property
    def n_levels(self) -> int:
        """Return the number of partition levels above the cells."""
        return len(self.parent)

def build_hierarchy(coords: np.ndarray, edges: np.ndarray, spacings: List[float], rng: np.random.Generator,
        anchor_weights: Optional[np.ndarray] = None, anchor_floor: float = 0.0, min_fragment: float = 5,
        min_region_cells: float = 20) -> Hierarchy:
    """Build nested partitions of a cell graph, one per spacing.

    Level 1 partitions the cells. Every higher level partitions the
    coarsened graph of the level below (see the module docstring). The
    anchor weights order the anchors of level 1 and, summed per node, those
    of the higher levels.

    Args:
        coords: Cell coordinates in micrometers, shape (n_cells, 2).
        edges: Edges of the cell graph, shape (E, 2) or (2, E). A (2, 2)
            array is always read as (E, 2) (see undirected_edges).
        spacings: Anchor spacing of each level in micrometers, strictly
            increasing.
        rng: Generator of the anchor orders.
        anchor_weights: Optional anchor weight per cell, shape (n_cells,),
            for example a tumor marker. None gives uniform anchors.
        anchor_floor: Uniform share of the anchor probabilities (see
            weighted_order).
        min_fragment: Level 1 merges the disconnected components with fewer
            cells than this.
        min_region_cells: The higher levels merge the disconnected
            components with fewer cells than this.

    Returns:
        Hierarchy with one level per spacing.

    Raises:
        AssertionError: If the spacings do not increase strictly.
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
