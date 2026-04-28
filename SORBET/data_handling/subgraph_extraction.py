"""Algorithms for subgraph exctraction. Primary algorithm implemented in _microenvironment_subgraph_extraction.
"""
from typing import List
from collections.abc import Callable
import numpy as np

from .graph_model import OmicsGraph

def subgraph_extraction(tissue_graph: OmicsGraph, extraction_method: str, extraction_args: dict = dict()) -> List[OmicsGraph]:
    """Implements a basic interface to access different subgraph extraction methods (below)

    Options for subgraph extaction include:
        "microenvironment": _microenvironment_subgraph_extraction,
        "microenvironment_weighted": _microenvironment_weighted_subgraph_extraction,
        "microenvironment_weighted_unrestricted": _microenvironment_weighted_subgraph_extraction_unrestricted,
        "arbitrary": _arbitrary_subgraph_extraction,
        
    Args:
        tissue_graph: OmicsGraph object, which the subgraph extraction algorithm will be applied on
        extraction_method: chosen method. Options defined above.
        extraction_args: dictionary with additional arguments passed to the subgraph extraction algorithm
    
    Returns:
        A list of OmicsGraph objects representing the extracted subgraphs. 
    """
    assert extraction_method in subgraph_extraction_methods
    return subgraph_extraction_methods[extraction_method](tissue_graph, **extraction_args)

def _microenvironment_subgraph_extraction(tissue_graph: OmicsGraph, marker: str, k: int, minimum_size: int, node_mask_key: str = None, overlap: int = 0) -> List[OmicsGraph]:
    """Subgraph extraction algorithm prioritzing by expression of a chosen marker. (See Algorithm 1 in manuscript)

    Args:
        tissue_graph: input OmicsGraph object
        marker: chosen marker to prioritize
        k: expansion size around each cell (i.e., neighborhood size)
        minimize_size: minimum size of extracte subgraphs (in number of cells) 
        overlap: change to the expansion size, k, for nodes to exclude. Calculated
            as `k + overlap`. Values can range from -k to infty. 

    Returns:
        A list of OmicsGraph objects representing the extracted subgraphs fitting the defined parameters.
    """
    subgraphs = list()
    
    vertices, marker_values = tissue_graph.get_marker(marker, node_mask_key=node_mask_key)
    T = np.median(marker_values)
    Q = [vertices[i] for i in np.argsort(marker_values)]
    
    m = Q.pop()
    while tissue_graph.get_marker(marker, nodes=[m], node_mask_key=node_mask_key)[1][0] >= T: # TODO: Very ugly. Fix.
        neighborhood_1 = list(tissue_graph.get_khop_neighborhood(m, 1))
        #print(len(neighborhood_1))
        if len(neighborhood_1) > 0:
            _, marker_values = tissue_graph.get_marker(marker, nodes=neighborhood_1, node_mask_key=node_mask_key)
            
            #print(np.median(marker_values) >= T)
            if np.median(marker_values) >= T:
                neighborhood_k = list(tissue_graph.get_khop_neighborhood(m, k))
                neighborhood_exclude = list(tissue_graph.get_khop_neighborhood(m, k + overlap))
                
                #print(len(neighborhood_k) > minimum_size, len(neighborhood_k))
                if len(neighborhood_k) > minimum_size:
                    neighborhood_k.append(m)
                    neighborhood_exclude.append(m)

                    subgraphs.append(neighborhood_k)

                    Q = [vi for vi in Q if vi not in neighborhood_exclude]

        if len(Q) == 0: break
        
        m = Q.pop()
    
    if len(subgraphs) == 0:
        subgraphs.append(vertices)

    return subgraphs


def _microenvironment_weighted_subgraph_extraction(
    tissue_graph: OmicsGraph,
    marker: str,
    k: int,
    minimum_size: int,
    n_subgraphs: int = 20,
    node_mask_key: str = None,
    overlap: int = 0,
    random_state: int = None,
) -> List[List[int]]:
    """Subgraph extraction with seed nodes sampled with probability proportional to marker expression.

    Seeds are drawn at random (without replacement) with P(cell) proportional to the marker
    (e.g. S100B) level. Extraction stops when n_subgraphs have been extracted or no valid
    candidates remain. Uses the same validity rules as microenvironment (median in 1-hop >= T,
    k-hop size > minimum_size).

    Args:
        tissue_graph: input OmicsGraph object
        marker: marker to use as weights (e.g. "Mean.S100B")
        k: expansion size around each cell (neighborhood size)
        minimum_size: minimum number of cells in a subgraph
        n_subgraphs: target number of subgraphs per tissue (default 20)
        node_mask_key: optional node mask for get_marker
        overlap: nodes within (k + overlap)-hop of a chosen seed are excluded from future seeds
        random_state: optional seed for reproducibility

    Returns:
        List of subgraphs, each a list of vertex ids.
    """
    if random_state is not None:
        rng = np.random.default_rng(random_state)
    else:
        rng = np.random.default_rng()

    vertices, marker_values = tissue_graph.get_marker(marker, node_mask_key=node_mask_key)
    vertices = np.asarray(vertices)
    marker_values = np.asarray(marker_values, dtype=float)

    # Weights: non-negative; use small epsilon to avoid zero total
    weights = np.maximum(marker_values, 0.0)
    total = weights.sum()
    if total <= 0:
        probs = np.ones(len(vertices)) / len(vertices)
    else:
        probs = weights / total

    T = np.median(marker_values)
    subgraphs = []
    # Candidate indices into vertices (we remove indices as we use/exclude nodes)
    candidate_indices = set(range(len(vertices)))

    while len(subgraphs) < n_subgraphs and candidate_indices:
        probs_cand = np.array([probs[i] for i in candidate_indices], dtype=float)
        total_cand = probs_cand.sum()
        if total_cand <= 0 or not np.isfinite(total_cand):
            probs_cand = np.ones(len(probs_cand)) / len(probs_cand)
        else:
            probs_cand /= total_cand
        idx_list = np.array(list(candidate_indices))
        chosen_idx = rng.choice(idx_list, p=probs_cand)
        m = vertices[chosen_idx]

        # Same validity as microenvironment: seed marker >= T, 1-hop median >= T, k-hop size > minimum_size
        if tissue_graph.get_marker(marker, nodes=[m], node_mask_key=node_mask_key)[1][0] < T:
            candidate_indices.discard(chosen_idx)
            continue

        neighborhood_1 = list(tissue_graph.get_khop_neighborhood(m, 1))
        if len(neighborhood_1) == 0:
            candidate_indices.discard(chosen_idx)
            continue
        _, n1_values = tissue_graph.get_marker(marker, nodes=neighborhood_1, node_mask_key=node_mask_key)
        if np.median(n1_values) < T:
            candidate_indices.discard(chosen_idx)
            continue

        neighborhood_k = list(tissue_graph.get_khop_neighborhood(m, k))
        if len(neighborhood_k) <= minimum_size:
            candidate_indices.discard(chosen_idx)
            continue

        neighborhood_exclude = set(tissue_graph.get_khop_neighborhood(m, k + overlap))
        neighborhood_exclude.add(m)
        neighborhood_k = list(neighborhood_k) + [m]

        subgraphs.append(neighborhood_k)
        # Remove any candidate whose vertex lies in the excluded neighborhood
        for i in list(candidate_indices):
            if vertices[i] in neighborhood_exclude:
                candidate_indices.discard(i)

    if len(subgraphs) == 0:
        subgraphs.append(list(vertices))

    return subgraphs


def _microenvironment_weighted_subgraph_extraction_unrestricted(
    tissue_graph: OmicsGraph,
    marker: str,
    k: int,
    minimum_size: int,
    n_subgraphs: int = 20,
    node_mask_key: str = None,
    random_state: int = None,
    require_1hop_median: bool = False,
) -> List[List[int]]:
    """Subgraph extraction with seed nodes sampled with probability proportional to marker expression.
    No restrictions: sampling WITH REPLACEMENT and OVERLAP allowed (same node can be seed multiple
    times, subgraphs may overlap).

    Validity: seed marker >= T, (optional) 1-hop median >= T if require_1hop_median,
    k-hop size > minimum_size. Invalid seeds are skipped; up to max_attempts draws per slot.

    Args:
        tissue_graph: input OmicsGraph object
        marker: marker to use as weights (e.g. "Mean.S100B")
        k: expansion size around each cell
        minimum_size: minimum number of cells in a subgraph
        n_subgraphs: target number of subgraphs per tissue
        node_mask_key: optional node mask for get_marker
        random_state: optional seed for reproducibility
        require_1hop_median: if True, require median marker in 1-hop neighborhood >= T (default False)

    Returns:
        List of subgraphs, each a list of vertex ids.
    """
    if random_state is not None:
        rng = np.random.default_rng(random_state)
    else:
        rng = np.random.default_rng()

    vertices, marker_values = tissue_graph.get_marker(marker, node_mask_key=node_mask_key)
    vertices = np.asarray(vertices)
    marker_values = np.asarray(marker_values, dtype=float)

    weights = np.maximum(marker_values, 0.0)
    total = weights.sum()
    if total <= 0:
        probs = np.ones(len(vertices)) / len(vertices)
    else:
        probs = weights / total

    T = np.median(marker_values)
    subgraphs = []
    n_vertices = len(vertices)
    max_attempts = max(n_subgraphs * 3, 100)

    for _ in range(n_subgraphs):
        for _ in range(max_attempts):
            chosen_idx = rng.choice(n_vertices, p=probs)
            m = vertices[chosen_idx]

            if tissue_graph.get_marker(marker, nodes=[m], node_mask_key=node_mask_key)[1][0] < T:
                continue
            neighborhood_1 = list(tissue_graph.get_khop_neighborhood(m, 1))
            if len(neighborhood_1) == 0:
                continue
            if require_1hop_median:
                _, n1_values = tissue_graph.get_marker(marker, nodes=neighborhood_1, node_mask_key=node_mask_key)
                if np.median(n1_values) < T:
                    continue
            neighborhood_k = list(tissue_graph.get_khop_neighborhood(m, k))
            if len(neighborhood_k) <= minimum_size:
                continue

            neighborhood_k = list(neighborhood_k) + [m]
            subgraphs.append(neighborhood_k)
            break
        else:
            continue

    if len(subgraphs) == 0:
        subgraphs.append(list(vertices))

    return subgraphs


def _arbitrary_subgraph_extraction(tissue_graph: OmicsGraph, k: int, minimum_size: int, node_mask_key: str = None, overlap: int = 0):
    """Subgraph extraction via an arbitrary selection of (minimally-overlapping) subgraphs.

    Nodes are chosen in vertex order.

    Args:
        tissue_graph: input OmicsGraph object
        marker: chosen marker to prioritize
        k: expansion size around each cell (i.e., neighborhood size)
        minimize_size: minimum size of extracte subgraphs (in number of cells) 
        overlap: change to the expansion size, k, for nodes to exclude. Calculated
            as `k + overlap`. Values can range from -k to infty. 

    Returns:
        A list of OmicsGraph objects representing the extracted subgraphs fitting the defined parameters.
    """

    subgraphs = list()
    vertices = tissue_graph.get_vertices() 
    Q = list(vertices)
    seen = set()
    
    overlap_size = k + overlap 

    pop_item = lambda v, Q: [vi for vi in Q if vi != v]

    while len(Q) > 0: 
        Vi = Q[np.random.choice(np.arange(len(Q)))]
        Q = pop_item(Vi, Q)
        
        if len(seen.intersection(tissue_graph.get_khop_neighborhood(Vi, overlap_size))) > 0:
            continue

        neighborhood_k = list(tissue_graph.get_khop_neighborhood(Vi, k))
        if len(neighborhood_k) >= minimum_size: 
            seen |= set(neighborhood_k)
            subgraphs.append(neighborhood_k)
    
    if len(subgraphs) == 0:
        subgraphs.append(vertices)

    return subgraphs

def _arbitrary_function_subgraph_extraction(tissue_graph: OmicsGraph, prioritize_nodes: Callable[[OmicsGraph], List], k: int, minimum_size: int, overlap: int = 0) -> List[OmicsGraph]:
    """Subgraph extraction via an arbitrary selection of (minimally-overlapping) subgraphs.

    Args:
        tissue_graph: input OmicsGraph object
        k: expansion size around each cell (i.e., neighborhood size)
        minimize_size: minimum size of extracte subgraphs (in number of cells) 
        overlap: change to the expansion size, k, for nodes to exclude. Calculated
            as `k + overlap`. Values can range from -k to infty. 

    Returns:
        A list of OmicsGraph objects representing the extracted subgraphs fitting the defined parameters.
    """
    subgraphs = list()
    
    Q = prioritize_nodes(tissue_graph)
    m = Q.pop()
    while len(Q) > 0:
        neighborhood_k = tissue_graph.get_khop_neighborhood(m, k)
        neighorbood_exclude = tissue_graph.get_khop_neighborhood(m, k + overlap)

        if len(neighborhood_k) >= minimum_size:
            subgraphs.append(list(neighborhood_k))
            Q = [mi for mi in Q if mi not in neighorbood_exclude]

        if len(Q) == 0: break
        
        m = Q.pop()
    
    if len(subgraphs) == 0:
        vertices = tissue_graph.get_vertices() 
        subgraphs.append(vertices)

    return subgraphs

# TODO: Use consistent style for global variables (convert to CAPITALS). See also normalize.py 
subgraph_extraction_methods = {
        "microenvironment": _microenvironment_subgraph_extraction,
        "microenvironment_weighted": _microenvironment_weighted_subgraph_extraction,
        "microenvironment_weighted_unrestricted": _microenvironment_weighted_subgraph_extraction_unrestricted,
        "arbitrary": _arbitrary_subgraph_extraction,
        "arbitrary_ranking": _arbitrary_function_subgraph_extraction 
        }
