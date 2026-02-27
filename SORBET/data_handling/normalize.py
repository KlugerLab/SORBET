"""Functions to pre-process raw omics data using standard pre-processing approaches.

Primarily wraps a number of functions in scanpy.pp
"""
from typing import List
from collections import defaultdict, Counter
from tqdm import tqdm as tqdm

import numpy as np
from anndata import AnnData
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .graph_model import OmicsGraph

def normalize_graph(tissue_graph: OmicsGraph, normalize_method: str, normalize_args: dict = dict(), 
        input_data_key: str = None, output_data_key: str = None) -> None:
    """Normalize a single sample. OmicsGraph objects are modified in place. 

    Shallow wrapper around _normalize_[x] methods. Multiple normalization methods included including: 
        'total_count': _normalize_by_total_count
        'log_normalize': _normalize_by_log,
        'pca': _normalize_by_pca,
        'z-normalize': _normalize_by_variance,
        'to-range': _normalize_to_range

    Additional args may be passed in the normalize_args dictionary. See specific functions for options.
    
    Args:
        tissue_graph: an OmicsGraph object to normalize
        normalize_method: the chosen method to normalize a graph
        normalize_args: dictionary including additional arguments, specific to each method.
        input_data_key: key used to specify inputs to normalization. Default: raw data
        output_data_key: key used to label data post-normalization. Default: normalize_method 
    """
    assert normalize_method in normalization_method_fns
  
    _, data = tissue_graph.get_node_data(input_data_key)
    normed_data = normalization_method_fns[normalize_method](data, normalize_method, **normalize_args) 
    
    _normalization_label = output_data_key if output_data_key is not None else normalize_method
    tissue_graph.set_node_data(normed_data, _normalization_label) 

def normalize_dataset(tissue_graphs: List[OmicsGraph], normalize_method: str, normalize_args: dict = dict(),
        input_data_key: str = None, output_data_key: str = None) -> None:
    """Normalizes across multiple samples. Shallow wrapper around _normalize_[x] methods.
    
    Can be helpful for methods that normalize across cells (e.g., PCA).

    Shallow wrapper around _normalize_[x] methods. Multiple normalization methods included including: 
        'total_count': _normalize_by_total_count
        'log_normalize': _normalize_by_log,
        'pca': _normalize_by_pca,
        'z-normalize': _normalize_by_variance,
        'to-range': _normalize_to_range

    Additional args may be passed in the normalize_args dictionary. See specific functions for options.
    
    Args:
        tissue_graph: an OmicsGraph object to normalize
        normalize_method: the chosen method to normalize a graph
        normalize_args: dictionary including additional arguments, specific to each method.
        input_data_key: key used to specify inputs to normalization. Default: raw data
        output_data_key: key used to label data post-normalization. Default: normalize_method 
    """
    assert normalize_method in normalization_method_fns
    _normalization_label = output_data_key if output_data_key is not None else normalize_method

    # Serialize data into single matrix:
    data, data_indices = list(), list()
    last_index = 0 
    for graph in tissue_graphs:
        _, graph_data = graph.get_node_data(input_data_key)
        
        sidx = last_index
        last_index = sidx + graph_data.shape[0]

        data_indices.append((sidx, last_index))
        data.append(graph_data)
    
    data = np.vstack(data)
    normed_data = normalization_method_fns[normalize_method](data, normalize_method, **normalize_args)
    
    _normalization_label = output_data_key if output_data_key is not None else normalize_method
    # De-serialize data matrix:
    for tissue_graph, (sidx, eidx) in zip(tissue_graphs, data_indices):
        sample_normed_data = normed_data[sidx:eidx]
        tissue_graph.set_node_data(sample_normed_data, _normalization_label)

# TODO: Remove normalize_method argument from _normalize_[x] sub-routines. Argument not used by methods.
def _normalize_by_total_count(data: np.ndarray, normalize_method: str, normalize_total_args: dict = dict()) -> np.ndarray:
    """Normalize each cell by total count. Wraps scanpy.pp.normalize_total

    Args:
        data: node data as a NumPy array
        normalize_method: either 'total_count' or 'log_normalize'.
            If 'log_normalize', scanpy.pp.log1p is applied first. 
        normalize_total_args: additional arguments passed as a dictionary. Options include:
                'exclude_highly_expressed', 'max_fraction', 'target_sum' 
            corresponding to scanpy.pp.normalize_total inputs. 

    Returns:
        Returns the data matrix with applied normalization.
    """

    #if normalize_method ==  'log_normalize':
    #    data = sc.pp.log1p(data, copy=True)

    adata = AnnData(data)
    
    default_args = {
            'exclude_highly_expressed': True,
            'max_fraction': 0.05,
            'target_sum': 1.0
            }
    default_args.update(normalize_total_args)
    default_args['inplace'] = False 
   
    normed_data = sc.pp.normalize_total(adata, **default_args)['X']
    normed_data = sc.pp.log1p(normed_data, copy=True)
    return normed_data

def _normalize_by_log(data: np.ndarray, normalize_method: str, normalize_log_args: dict = dict(), pseudocount: float = 1.0):
    """Normalize each cell by log(x+p). Wraps scanpy.pp.log1p, with an option for rescaling to total normalization
    
    NOTE: Can also normalize by log prior to counts normalization. See normalize_method passed to _normalize_by_total_count

    Args:
        data: node data as a NumPy array
        normalize_method: 'log_normalize'. Not used.
        normalize_log_args: additional arguments passed as a dictionary.
            'rescale': if included in dictionary, normalize by total count.
        pseudocount: if not 1.0, normalize by different normalization factor

    Returns:
        Returns the data matrix with applied normalization.
    """

    if pseudocount == 1.0:
        normed_data = sc.pp.log1p(data, copy=True)
    else:
        data_cp = np.copy(data)
        normed_data = np.log(data_cp + pseudocount)

    if 'rescale' in normalize_log_args:
        normed_data = normed_data / normalize_log_args['rescale']
    
    return normed_data

def _normalize_by_pca(data: np.ndarray, normalize_method: str, pca_args: dict = dict(), fraction_variance_explained: float = 0.9): 
    """Normalize each cell by projecting onto principle components. Wraps scanpy.pp.pca

    Args:
        data: node data as a NumPy array
        normalize_method: 'pca'. Not used.
        pca_args: additional arguments passed to scanpy.pp.pca. See ScanPy for documentation. 
        fraction_variance_explained: ratio of explained variance to cut-off included principle components.

    Returns:
        Returns the data matrix with applied normalization.
    """

    adata = AnnData(data)

    default_args = {}
    default_args.update(pca_args)
    default_args['inplace'] = False

    pca_results = sc.pp.pca(adata, **default_args)
    var = pca_results.uns['pca']['variance_ratio']
    
    idx = np.min(np.argwhere(np.cumsum(var) >= fraction_variance_explained))
    normed_data = pca_results.obsm['X_pca'][:,:idx]

    return normed_data

def _normalize_by_variance(data: np.ndarray, normalize_method: str, zero_center: bool = True): 
    """Scales data to unit variance and zero mean. Wraps scanpy.pp.scale

    Args:
        data: node data as a NumPy array
        normalize_method: 'z-normalize'. Not used.
        zero_center: boolean encoding whether data are centered.

    Returns:
        Returns the data matrix with applied normalization.
    """

    return sc.pp.scale(data, zero_center = zero_center, copy = True)

def _normalize_to_range(data: np.ndarray, normalize_method: str, robust: bool = False, alternate_max: float = 5.0):
    """Scales data to [0,1] range. Applied on each marker.

    For example, a measured marker, x_i would receive:
        (x_i - x_min) / (x_max - x_min)

    Args:
        data: node data as a NumPy array
        normalize_method: 'to-range'. Not used.

    Returns:
        Returns the data matrix with applied normalization.
    """
    mi, ma = np.min(data, axis=0), np.max(data, axis=0)
    if robust: 
        ma = np.minimum(ma, alternate_max)
        normed = (data - mi) / (ma - mi)
        normed[normed > 1.0] = 1.0
    else:
        normed = (data - mi) / (ma - mi)
    return normed 

def normalize_dataset_by_mnn(tissue_graphs: List[OmicsGraph], batch_idxes: list = None, 
        input_data_key: str = None, output_data_key: str = 'mnn') -> None:
    """Implements MNN batch-correction, as presented in Haghverdi et. al. (2018)

    Args:
        tissue_graph: an OmicsGraph object to normalize
        k: nearest neighbors to consider. Default: 20 (per Haghverdi)
        sigma: width of Gaussian kernel used for smoothing. Default: 1.0 (per Haghverdi)
        input_data_key: key used to specify inputs to normalization. Default: raw data
        output_data_key: key used to label data post-normalization. Default: "mnn" 

    """
    
    graph_data = [gi.get_node_data(input_data_key)[1] for gi in tissue_graphs]
    graph_sizes = [xs.shape[0] for xs in graph_data]
    if batch_idxes is None:
        graph_idxing = np.hstack([np.ones(gsi) * i for i, gsi in enumerate(graph_sizes)])
    else:
        graph_idxing = np.hstack([np.ones(gsi) * idx for idx, gsi in zip(batch_idxes, graph_sizes)])
    graph_data = np.vstack(graph_data)

    adata = AnnData(np.vstack(graph_data), obs={"batch": graph_idxing})
    import scvi
    scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
    model = scvi.model.SCVI(adata)
    model.train()
    
    corrected = model.get_normalized_expression(transform_batch=graph_idxing[0])

    offset = 0
    for graph, graph_size in zip(tissue_graphs, graph_sizes):
        lo, hi = offset, offset + graph_size
        _corrected_subset = corrected[lo:hi]
        graph.set_node_data(_corrected_subset, output_data_key)
        offset = hi
    
    assert offset == corrected.shape[0]


def normalize_graph_spatial_neighbor_median(tissue_graph: OmicsGraph, input_data_key: str,
        output_data_key: str = 'spanorm', k_hop: int = 1, use_log: bool = True) -> None:
    """Spatially-aware normalization using graph neighborhood (proxy for spatial proximity).

    Per cell: size factor = median total count over k-hop neighbors; normalized = count / size_factor.
    Optional log1p. Modifies the graph in place and sets node_data under output_data_key.

    Inspired by SpaNorm (spatially-aware size factors). Uses the spatial graph structure
    so that library size is smoothed by neighborhood before normalization.
    """
    _, data = tissue_graph.get_node_data(input_data_key)
    vertices = tissue_graph.vertices
    n_cells, n_marks = data.shape
    total = np.sum(data, axis=1)
    size_factors = np.zeros(n_cells, dtype=np.float64)
    for i, vi in enumerate(vertices):
        if k_hop == 1:
            neighbors = list(tissue_graph.graph.neighbors(vi))
        else:
            neighbors = tissue_graph.get_khop_neighborhood(vi, k_hop)
        if len(neighbors) == 0:
            size_factors[i] = max(total[i], 1e-8)
        else:
            idxs = [tissue_graph._vertex_indexing[v] for v in neighbors if v in tissue_graph._vertex_indexing]
            if len(idxs) == 0:
                size_factors[i] = max(total[i], 1e-8)
            else:
                size_factors[i] = max(np.median(total[idxs]), 1e-8)
    normed = data / size_factors[:, None]
    if use_log:
        normed = np.log1p(normed)
    tissue_graph.set_node_data(normed, output_data_key)


# TODO: Use consistent style for global variables (convert to CAPITALS).  
normalization_method_fns = {
        'total_count': _normalize_by_total_count,
        'log_normalize': _normalize_by_log,
        'pca': _normalize_by_pca,
        'z-normalize': _normalize_by_variance,
        'to-range': _normalize_to_range
        }
