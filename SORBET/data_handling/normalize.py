"""Normalizations of an OmicsGraph's node data, stored as new node data keys (OmicsGraph.set_node_data).

normalize_graph applies a method to one graph (per-graph statistics); normalize_dataset to the cells of several graphs
at once (statistics over all of them, e.g. the intensity correction). Methods (normalization_method_fns):
    'total_count'         scale each cell to target_sum total counts, then log1p (scanpy normalize_total + log1p)
    'log_normalize'       log(x + pseudocount)
    'asinh'               arcsinh(x / cofactor) (imaging / mass cytometry)
    'pearson-residuals'   analytic Pearson residuals of counts (per graph; RNA; Lause et al. 2021), optionally clipped
    'z-normalize'         per-marker zero mean / unit variance, optionally clipped
    'to-range'            per-marker scaling to [0, 1], optionally after clipping to percentiles
    'pca'                 projection on the principal components explaining a fraction of the variance
    'intensity-correct'   removes a per-cell intensity factor shared by all markers (use with normalize_dataset)
Keys of the current analysis (written by the 0_preprocess_* scripts): IMC asinh_c5_rq995 (asinh, cofactor 5, then
to-range at the 99.5 percentile; the fit adds --correct total = 'intensity-correct', also stored as
asinh_c5_rq995_ctot), CosMx pearson_c5 (Pearson residuals, theta 100, clipped to +-5), CODEX log_p100_zc4
(log(max(x, 0) + 100): negative values clipped to 0 first; then z-normalize clipped to +-4).
Also: normalize_graph_spatial_neighbor_median (graph-smoothed size factors; the legacy spanorm key).

Most methods are plain numpy; total_count and log_normalize follow scanpy.pp.normalize_total / log1p.
"""
from typing import List

import numpy as np
from anndata import AnnData
import scanpy as sc

from .graph_model import OmicsGraph

def normalize_graph(tissue_graph: OmicsGraph, normalize_method: str, normalize_args: dict = dict(), 
        input_data_key: str = None, output_data_key: str = None) -> None:
    """Normalize a single sample. OmicsGraph objects are modified in place. 

    Shallow wrapper around _normalize_[x] methods. Multiple normalization methods included including: 
        'total_count': _normalize_by_total_count
        'log_normalize': _normalize_by_log,
        'pca': _normalize_by_pca,
        'z-normalize': _normalize_by_variance,
        'to-range': _normalize_to_range,
        'asinh': _normalize_by_asinh,
        'pearson-residuals': _normalize_by_pearson_residuals,
        'intensity-correct': _normalize_by_intensity_factor (use with normalize_dataset)

    Additional args may be passed in the normalize_args dictionary. See specific functions for options.
    
    Args:
        tissue_graph: an OmicsGraph object to normalize
        normalize_method: the chosen method to normalize a graph
        normalize_args: dictionary including additional arguments, specific to each method.
        input_data_key: key used to specify inputs to normalization. Default: raw data
        output_data_key: key used to label data post-normalization. Default: normalize_method 
    """
    assert normalize_method in normalization_method_fns
  
    markers, data = tissue_graph.get_node_data(input_data_key)
    normed_data = normalization_method_fns[normalize_method](data, normalize_method, **normalize_args) 
    
    _normalization_label = output_data_key if output_data_key is not None else normalize_method
    tissue_graph.set_node_data(normed_data, _normalization_label, _output_markers(markers, normed_data, normalize_method))

def _output_markers(markers: list, normed_data: np.ndarray, normalize_method: str) -> list:
    """The column names of a normalization's output: the input markers when the column count is kept (e.g. a key
    derived from a key with another marker set), else <method>_<i> (e.g. pca components)
    """
    if normed_data.shape[1] == len(markers): return list(markers)
    return [f'{normalize_method}_{i + 1}' for i in range(normed_data.shape[1])]

def normalize_dataset(tissue_graphs: List[OmicsGraph], normalize_method: str, normalize_args: dict = dict(),
        input_data_key: str = None, output_data_key: str = None) -> None:
    """Normalizes across multiple samples. Shallow wrapper around _normalize_[x] methods.
    
    Can be helpful for methods that normalize across cells (e.g., PCA).

    Shallow wrapper around _normalize_[x] methods. Multiple normalization methods included including: 
        'total_count': _normalize_by_total_count
        'log_normalize': _normalize_by_log,
        'pca': _normalize_by_pca,
        'z-normalize': _normalize_by_variance,
        'to-range': _normalize_to_range,
        'asinh': _normalize_by_asinh,
        'pearson-residuals': _normalize_by_pearson_residuals,
        'intensity-correct': _normalize_by_intensity_factor (use with normalize_dataset)

    Additional args may be passed in the normalize_args dictionary. See specific functions for options.
    
    Args:
        tissue_graphs: the OmicsGraph objects to normalize together (same markers, same order)
        normalize_method: the chosen method to normalize a graph
        normalize_args: dictionary including additional arguments, specific to each method.
        input_data_key: key used to specify inputs to normalization. Default: raw data
        output_data_key: key used to label data post-normalization. Default: normalize_method 
    """
    assert normalize_method in normalization_method_fns

    # Serialize data into single matrix:
    data, data_indices = list(), list()
    last_index = 0 
    markers = None
    for graph in tissue_graphs:
        graph_markers, graph_data = graph.get_node_data(input_data_key)
        if markers is None: markers = list(graph_markers)
        assert list(graph_markers) == markers, f'normalize_dataset: a graph has other markers / marker order than the first ({input_data_key})'
        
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
        tissue_graph.set_node_data(sample_normed_data, _normalization_label, _output_markers(markers, sample_normed_data, normalize_method))

# TODO: Remove normalize_method argument from _normalize_[x] sub-routines. Argument not used by methods.
def _normalize_by_total_count(data: np.ndarray, normalize_method: str, normalize_total_args: dict = dict()) -> np.ndarray:
    """Normalize each cell by total count, then log1p (always: the 'total_count' key holds log-normalized data).
    Wraps scanpy.pp.normalize_total and scanpy.pp.log1p.

    Args:
        data: node data as a NumPy array (counts)
        normalize_method: 'total_count'. Not used.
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

def _normalize_by_log(data: np.ndarray, normalize_method: str, normalize_log_args: dict = dict(), pseudocount: float = 1.0,
        min_value: float = None):
    """Normalize each cell by log(x + pseudocount) (values below min_value set to it first), optionally divided by a constant
    (rescale)
    
    NOTE: Can also normalize by log prior to counts normalization. See normalize_method passed to _normalize_by_total_count

    Args:
        data: node data as a NumPy array
        normalize_method: 'log_normalize'. Not used.
        normalize_log_args: additional arguments passed as a dictionary.
            'rescale': if included in dictionary, normalize by total count.
        pseudocount: if not 1.0, normalize by different normalization factor
        min_value: if not None, values are first clipped below at min_value (e.g., 0.0 for background-subtracted data,
            where values below -pseudocount would otherwise give NaN)

    Returns:
        Returns the data matrix with applied normalization.
    """
    if min_value is not None:
        data = np.maximum(data, min_value)

    if pseudocount == 1.0:
        normed_data = sc.pp.log1p(data, copy=True)
    else:
        data_cp = np.copy(data)
        normed_data = np.log(data_cp + pseudocount)

    if 'rescale' in normalize_log_args:
        normed_data = normed_data / normalize_log_args['rescale']
    
    return normed_data

def _normalize_by_asinh(data: np.ndarray, normalize_method: str, cofactor: float = 5.0):
    """Applies arcsinh(x / cofactor) to each value. Standard variance-stabilizing transform for mass / imaging cytometry.

    Approximately linear for |x| << cofactor and logarithmic for |x| >> cofactor. Common cofactors are 5 for IMC / CyTOF
    counts and ~150 or more for fluorescence intensities (e.g., CODEX). Usually followed by 'to-range' with a quantile.

    Args:
        data: node data as a NumPy array
        normalize_method: 'asinh'. Not used.
        cofactor: scale dividing the data before the transform.

    Returns:
        Returns the data matrix with applied normalization.
    """
    return np.arcsinh(np.asarray(data, dtype=np.float64) / cofactor)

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
    
    reached = np.argwhere(np.cumsum(var) >= fraction_variance_explained).ravel()
    idx = int(reached.min()) + 1 if len(reached) else len(var) # the components up to the one reaching the fraction (all if never reached)
    normed_data = pca_results.obsm['X_pca'][:,:idx]

    return normed_data

def _normalize_by_variance(data: np.ndarray, normalize_method: str, zero_center: bool = True, max_value: float = None):
    """Scales data to unit variance and zero mean. Wraps scanpy.pp.scale

    Args:
        data: node data as a NumPy array
        normalize_method: 'z-normalize'. Not used.
        zero_center: boolean encoding whether data are centered.
        max_value: if not None, scaled values are clipped to [-max_value, max_value].
            Clipped here (rather than via scanpy) since scanpy versions differ in whether the lower bound is clipped.

    Returns:
        Returns the data matrix with applied normalization.
    """

    scaled = sc.pp.scale(data, zero_center = zero_center, copy = True)
    if max_value is not None:
        scaled = np.clip(scaled, -max_value, max_value)
    return scaled

def _normalize_to_range(data: np.ndarray, normalize_method: str, robust: bool = False, alternate_max: float = 5.0,
        quantile: float = None):
    """Scales data to [0,1] range. Applied on each marker.

    For example, a measured marker, x_i would receive:
        (x_i - x_min) / (x_max - x_min)

    Markers that are constant (x_max == x_min) are mapped to 0.

    Args:
        data: node data as a NumPy array
        normalize_method: 'to-range'. Not used.
        robust: if True, caps x_max at alternate_max (a single value shared by all markers).
        alternate_max: cap used when robust is True.
        quantile: if not None (e.g., 99.5), each marker is first clipped to its [100 - quantile, quantile] percentiles,
            so that x_min and x_max are set by those percentiles rather than the most extreme cells.

    Returns:
        Returns the data matrix with applied normalization.
    """
    if quantile is not None:
        lo, hi = np.percentile(data, 100 - quantile, axis=0), np.percentile(data, quantile, axis=0)
        data = np.clip(data, lo, hi)

    mi, ma = np.min(data, axis=0), np.max(data, axis=0)
    if robust:
        ma = np.minimum(ma, alternate_max)
        normed = (data - mi) / np.where(ma > mi, ma - mi, 1)
        normed[normed > 1.0] = 1.0
    else:
        normed = (data - mi) / np.where(ma > mi, ma - mi, 1)
    return normed

def _normalize_by_intensity_factor(data: np.ndarray, normalize_method: str, factor: str = 'total',
        max_pca_cells: int = 200000, seed: int = 0):
    """Removes a per-cell intensity factor shared by all markers (e.g., isotope spillover, nonspecific binding,
    segmentation / cell size effects) from each marker. Use with normalize_dataset, so the factor is fit on all cells.

    Each marker is standardized over all cells (z = (x - mean) / sd), and a per-cell score s is computed:
        'total': the mean of the standardized markers (overall brightness of the cell)
        'pcK':   the first K principal components of the standardized cells (e.g., 'pc1')
    Each marker is regressed on s over all cells (least squares, slope beta) and the fitted part is removed:
        x_corrected = x - sd * (s @ beta)
    Labels are not used. Markers keep their scale and mean; constant markers are unchanged.

    Args:
        data: node data as a NumPy array (cells x markers), e.g., asinh_c5_rq995 of all graphs
        normalize_method: 'intensity-correct'. Not used.
        factor: 'total' or 'pcK'
        max_pca_cells: cells subsampled to fit the principal components ('pcK' only)
        seed: seed of that subsample

    Returns:
        Returns the data matrix with applied normalization.
    """
    data = np.asarray(data, dtype=np.float64)
    return fit_intensity_factor(data, factor, max_pca_cells=max_pca_cells, seed=seed)[0](data)

def fit_intensity_factor(data: np.ndarray, factor: str = 'total', factor_idx: list = None, max_pca_cells: int = 200000,
        seed: int = 0):
    """The fit of the 'intensity-correct' normalization (see _normalize_by_intensity_factor), returned as a transform so
    the factor can be fit on all cells and applied per graph (the fits' --correct)

    Args:
        data: cells x markers of all graphs
        factor: 'total' or 'pcK'
        factor_idx: 'total' only: the factor is the mean of these markers (standardized) instead of all markers
        max_pca_cells, seed: the subsample of the principal components ('pcK' only)

    Returns:
        transform (x -> corrected x, any cells x markers) and r2 (per marker, the share of its standardized variance
        removed; 0 for constant markers)
    """
    data = np.asarray(data, dtype=np.float64)
    mu, sd = data.mean(axis=0), data.std(axis=0)
    sd[sd == 0] = 1
    Z = (data - mu) / sd
    assert factor_idx is None or factor == 'total', 'factor markers: total only'
    if factor == 'total':
        W = np.full((data.shape[1], 1), 1 / data.shape[1])
        if factor_idx is not None:
            W[:] = 0; W[list(factor_idx)] = 1 / len(factor_idx)
    elif factor.startswith('pc'):
        sub = Z[np.random.default_rng(seed).choice(len(Z), min(len(Z), max_pca_cells), replace=False)]
        W = np.linalg.svd(sub, full_matrices=False)[2][:int(factor[2:])].T
    else:
        raise ValueError(f'Unknown intensity factor {factor}; use total or pcK')

    S = Z @ W
    beta = np.linalg.lstsq(S, Z, rcond=None)[0]
    ss = (Z ** 2).sum(axis=0)
    r2 = np.where(ss > 0, 1 - ((Z - S @ beta) ** 2).sum(axis=0) / np.where(ss > 0, ss, 1), 0) # constant markers: 0
    return (lambda x: x - (((x - mu) / sd) @ W @ beta) * sd), r2

def _normalize_by_pearson_residuals(data: np.ndarray, normalize_method: str, theta: float = 100.0, clip: float = None):
    """Analytic Pearson residuals of counts (Lause, Berens & Kobak 2021; scanpy normalize_pearson_residuals): with
    expected counts mu_cg = total_c * p_g (p_g the gene's share of all counts of the data passed: per graph with
    normalize_graph), residual (x - mu) / sqrt(mu + mu^2 / theta) (negative binomial, overdispersion theta); genes
    without counts give 0. CosMx key pearson_c5: theta 100, clip 5.

    Args:
        data: node data as a NumPy array (raw counts, cells x genes)
        normalize_method: 'pearson-residuals'. Not used.
        theta: overdispersion
        clip: if not None, residuals are clipped to [-clip, clip]

    Returns:
        Returns the data matrix with applied normalization.
    """
    x = np.asarray(data, dtype=np.float64)
    props = x.sum(axis=0) / max(x.sum(), 1e-8)
    mu = x.sum(axis=1, keepdims=True) * props[None, :]
    r = np.divide(x - mu, np.sqrt(mu + mu ** 2 / theta), out=np.zeros_like(mu), where=mu > 0)
    return np.clip(r, -clip, clip) if clip is not None else r

def normalize_graph_spatial_neighbor_median(tissue_graph: OmicsGraph, k_hop: int = 1, use_log: bool = True,  
        input_data_key: str = None, output_data_key: str = 'spanorm') -> None:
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
        'to-range': _normalize_to_range,
        'asinh': _normalize_by_asinh,
        'pearson-residuals': _normalize_by_pearson_residuals,
        'intensity-correct': _normalize_by_intensity_factor
        }
