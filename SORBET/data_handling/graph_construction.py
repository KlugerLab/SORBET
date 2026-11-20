"""Construct and rebuild spatial cell graphs from cell coordinates.

Use spatial_edges for edges between coordinate rows, spatial_edge_list to map
those rows to vertex IDs, and rebuild_graph_edges to replace the edges of an
OmicsGraph. Cells without an edge are dropped when the resulting OmicsGraph is
constructed.

Distances use the units of the supplied coordinates. For polygon locations,
SORBET.learning.data_loading uses point_mean to construct edges and
SORBET.learning.hierarchy.cell_center for partition positions. The loader
scales the partition positions to micrometers separately.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .graph_model import OmicsGraph, KEY_unnormalized_data, KEY_metadata

def spatial_edges(coords: np.ndarray, spec: str) -> np.ndarray:
    """Construct undirected edges between coordinate rows.

    Args:
        coords: Cell coordinates with shape (n_cells, 2).
        spec: "knn:K" joins each cell to up to K other cells before
            symmetrizing. K must be an integer of at least 1. "radius:R" joins
            all pairs at distance at most R. "delaunay[:max_length]"
            triangulates the points and optionally caps the edge length. Both
            cutoffs use the coordinate units.

    Returns:
        Integer array of shape (2, 2 * n_edges). The first half contains one
        pair of row indices (i, j), with i < j, for each edge. The second half
        contains those pairs reversed in the same order. Fewer than two cells
        yield an array of shape (2, 0), whatever the specification.

    Raises:
        ValueError: If the specification is unknown, its argument is not a
            number, or triangulation fails. With fewer than two cells the
            specification is not checked and no error is raised.
        IndexError: If K is 0 in "knn:K".
    """
    from scipy.spatial import cKDTree, Delaunay
    method, _, arg = spec.partition(':')
    n = len(coords)
    if n < 2: return np.zeros((2, 0), dtype=int) # no pairs
    if method == 'knn':
        k = min(int(arg), n - 1)
        _, nbrs = cKDTree(coords).query(coords, k=k + 1)
        # The k nearest other cells. The cell itself is usually first, but a
        # duplicate position can come first instead.
        own = nbrs == np.arange(n)[:, None]
        keep = ~own
        # A cell that is not among its own k + 1 nearest (more than k
        # duplicates): drop the farthest instead.
        keep[~own.any(1), -1] = False
        pairs = np.column_stack([np.repeat(np.arange(n), k), nbrs[keep].reshape(n, k).ravel()])
    elif method == 'radius':
        pairs = cKDTree(coords).query_pairs(float(arg), output_type='ndarray')
    elif method == 'delaunay':
        try:
            tri = Delaunay(coords).simplices
        except Exception as e: # fewer than 3 or collinear points
            raise ValueError(f'delaunay: cannot triangulate {n} cells ({type(e).__name__})') from e
        pairs = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
        if arg:
            pairs = pairs[np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1) <= float(arg)]
    else:
        raise ValueError(f'Unknown graph spec {spec}; use knn:K, radius:R or delaunay[:max_length]')
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]].T
    return np.hstack([pairs, pairs[::-1]])

def spatial_edge_list(vertices: Sequence, coords: np.ndarray, spec: str) -> List[Tuple]:
    """Return one vertex-ID pair per undirected spatial edge.

    Args:
        vertices: Vertex IDs in coordinate row order.
        coords: Coordinates with shape (n_cells, 2).
        spec: Edge specification accepted by spatial_edges.

    Returns:
        List of (vertex ID, vertex ID) tuples, one per edge, in the order of
        the first half of the spatial_edges result.

    Raises:
        ValueError: If spatial_edges rejects the specification.
    """
    ei = spatial_edges(np.asarray(coords, dtype=np.float64), spec)
    half = ei[:, :ei.shape[1] // 2]
    return [(vertices[i], vertices[j]) for i, j in half.T]

def point_mean(location) -> np.ndarray:
    """Return a point or the arithmetic mean of a polygon's vertices.

    Use SORBET.learning.hierarchy.cell_center for the area centroid of a
    polygon.

    Args:
        location: One (x, y) point, or polygon vertices as an array-like that
            reshapes to (n_points, 2).

    Returns:
        Array of shape (2,) in the original coordinate units.
    """
    return np.asarray(location, dtype=np.float64).reshape(-1, 2).mean(axis=0)

def rebuild_graph_edges(graph: OmicsGraph, coords: Dict, spec: str) -> OmicsGraph:
    """Build a new graph with spatial edges and aligned node data.

    Args:
        graph: OmicsGraph defining the candidate cell set.
        coords: Mapping from original vertex IDs to (x, y) coordinates. Every
            cell of the input graph needs a coordinate.
        spec: Edge specification accepted by spatial_edges.

    Returns:
        A new OmicsGraph with the original label and the retained cells in
        input order. Cells with no rebuilt edge are dropped from all node data
        keys, including metadata.

    Raises:
        AssertionError: If any cell of the input graph lacks coordinates.
        ValueError: If spatial_edges rejects the specification.
    """
    vertices = list(graph.vertices)
    missing = [v for v in vertices if v not in coords]
    assert not missing, f'{len(missing)} cells without coordinates (e.g. {missing[:3]})'
    edges = spatial_edge_list(vertices, np.array([coords[v] for v in vertices]), spec)
    markers, data = graph.get_node_data(KEY_unnormalized_data)
    meta = graph.node_attributes.get(KEY_metadata)
    new = OmicsGraph(vertices, edges, np.asarray(data), list(markers), graph.graph_label,
            None if meta is None else (list(meta[0]), np.asarray(meta[1])))
    keep = np.array([graph._vertex_indexing[v] for v in new.vertices], dtype=int)
    for key in graph.get_node_data_types():
        if key in (KEY_unnormalized_data, KEY_metadata) or graph.node_attributes[key] is None: continue
        mk, d = graph.get_node_data(key)
        new.set_node_data(np.asarray(d)[keep], key, list(mk))
    return new

def edge_lengths(graph: OmicsGraph, coords: Dict) -> np.ndarray:
    """Return the Euclidean length of every edge of a graph.

    Args:
        graph: OmicsGraph whose edges are measured.
        coords: Mapping from vertex ID to (x, y) coordinates. Every cell of the
            graph needs an entry. Further entries are ignored.

    Returns:
        Array of shape (n_edges,) in coordinate units, in the order of
        graph.graph.edges(). A graph without edges yields shape (0,).

    Raises:
        KeyError: If a cell of the graph lacks coordinates.
    """
    edges = list(graph.graph.edges())
    if len(edges) == 0: return np.zeros(0)
    a, b = (np.array([coords[e[i]] for e in edges], dtype=np.float64) for i in (0, 1))
    return np.linalg.norm(a - b, axis=1)

def offset_cores(core_ids: Sequence, x: np.ndarray, sample_ids: Sequence, gap: float) -> np.ndarray:
    """Lay out separately imaged cores side by side within each sample.

    Subtract the x minimum within each sample and core. Then add a stride of
    the global maximum core width plus gap per core, in sorted core ID order
    (IDs are compared as strings, so core 10 precedes core 2). The width
    calculation groups x values by core ID across the input, so IDs reused
    across samples share a width calculation.

    A radius or length cap smaller than the gap prevents cross-core edges under
    that specification. Uncapped kNN and Delaunay edges and partition fragment
    merging can still join cores.

    Args:
        core_ids: Core ID for each cell.
        x: Cell x coordinates in input row order.
        sample_ids: Sample ID for each cell in the same order.
        gap: Minimum horizontal spacing between cores, in x units.

    Returns:
        Shifted x coordinates of shape (n_cells,), in input row order and
        coordinate units.
    """
    core_ids, sample_ids = np.asarray(core_ids).astype(str), np.asarray(sample_ids).astype(str)
    x = np.asarray(x, dtype=np.float64)
    width = max(float(x[core_ids == c].max() - x[core_ids == c].min()) for c in np.unique(core_ids))
    out = x.copy()
    for s in np.unique(sample_ids):
        m = sample_ids == s
        for k, c in enumerate(sorted(np.unique(core_ids[m]))):
            mc = m & (core_ids == c)
            out[mc] = x[mc] - x[mc].min() + k * (width + gap)
    return out
