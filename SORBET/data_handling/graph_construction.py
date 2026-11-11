"""Spatial graph construction for OmicsGraph objects: cell graphs from cell coordinates.

The current analysis uses kNN graphs (spec "knn:6": each cell joined to its 6 nearest cells by centroid distance,
symmetrized) on the cells of each dataset's native graph (the graph shipped with / built from the raw data: IMC touching
neighbours, CosMx the 3x-radius graph, CODEX a distance threshold), so that the cell sets match the native graphs (an
OmicsGraph drops cells without edges). The preprocessing builds the native graph first and then replaces its edges
(rebuild_graph_edges); rebuilding at fit time (spatial_edges on the same coordinates) gives the same edges.

Samples imaged as several separate cores (CODEX: 4 TMA spots per patient, each in its own image coordinates) are laid
out side by side first (offset_cores), so that cores do not overlay.

Specs (spatial_edges): knn:K (symmetrized k nearest neighbours), radius:R (all pairs within R, in coordinate units),
delaunay[:max_length] (Delaunay triangulation, optionally without edges longer than max_length).
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .graph_model import OmicsGraph, KEY_unnormalized_data, KEY_metadata

def spatial_edges(coords: np.ndarray, spec: str) -> np.ndarray:
    """Undirected edges between rows of coords (n x 2), as a (2 x 2E) index array with both directions

    Args:
        coords: cell coordinates (rows in the order of the cells)
        spec: knn:K, radius:R or delaunay[:max_length] (see module docstring)

    Returns:
        Row-index pairs (i, j) and (j, i) of every edge; no self-loops, no duplicates
    """
    from scipy.spatial import cKDTree, Delaunay
    method, _, arg = spec.partition(':')
    n = len(coords)
    if n < 2: return np.zeros((2, 0), dtype=int) # no pairs
    if method == 'knn':
        k = min(int(arg), n - 1)
        _, nbrs = cKDTree(coords).query(coords, k=k + 1)
        # the k nearest other cells: the cell itself is usually first, but a duplicate position can come first instead
        own = nbrs == np.arange(n)[:, None]
        keep = ~own
        keep[~own.any(1), -1] = False # the cell not among the k + 1 (more than k duplicates): drop the farthest instead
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
    """The edges of spatial_edges as (vertex id, vertex id) tuples, one per undirected edge

    Args:
        vertices: vertex ids, in the order of the rows of coords
        coords: their coordinates (n x 2)
        spec: see spatial_edges
    """
    ei = spatial_edges(np.asarray(coords, dtype=np.float64), spec)
    half = ei[:, :ei.shape[1] // 2]
    return [(vertices[i], vertices[j]) for i, j in half.T]

def point_mean(location) -> np.ndarray:
    """(x, y) of a cell location: the point itself, or the mean of a polygon's vertices (as the edges of the fit script;
    the partitions use the polygon's area centroid, SORBET.learning.hierarchy.cell_center)
    """
    return np.asarray(location, dtype=np.float64).reshape(-1, 2).mean(axis=0)

def rebuild_graph_edges(graph: OmicsGraph, coords: Dict, spec: str) -> OmicsGraph:
    """A copy of graph with its edges replaced by spatial edges on its cells (the same vertices, node data of every key,
    metadata and label)

    Args:
        graph: the input OmicsGraph (its cells define the cell set)
        coords: vertex id -> (x, y) for (at least) every vertex of graph
        spec: see spatial_edges

    Returns:
        The new OmicsGraph (cells without any edge under spec are dropped, as by the OmicsGraph constructor; none for knn)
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

def offset_cores(core_ids: Sequence, x: np.ndarray, sample_ids: Sequence, gap: float) -> np.ndarray:
    """x coordinates with the cores (separately imaged pieces of tissue, e.g. TMA spots) of each sample laid out side by
    side: within a sample, the k-th core (in sorted order of its id) is shifted by k * (the widest core over all samples
    + gap) along x, so no cell graph edge or partition patch joins two cores when gap exceeds the largest partition
    spacing and the kNN neighbour distances. For data whose per-image coordinates would otherwise overlay the cores.

    Args:
        core_ids, x, sample_ids: per cell, its core id, x coordinate and sample (graph) id
        gap: space between neighbouring cores (coordinate units)

    Returns:
        The shifted x coordinates (y is unchanged)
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
