"""Normalize the node data of OmicsGraph objects.

Each normalization is stored as a new node data key (see
OmicsGraph.set_node_data). normalize_graph applies a method to one graph, so
its statistics are computed per graph. normalize_dataset applies a method to
the stacked cells of several graphs, so its statistics are computed over all of
them (for example, the intensity correction).

Methods (the keys of normalization_method_fns):

- 'total_count': Scale each cell by its total count, then apply log1p
  (scanpy.pp.normalize_total and scanpy.pp.log1p). By default the total
  excludes highly expressed markers (see _normalize_by_total_count).
- 'log_normalize': log(x + pseudocount). A pseudocount of 1 uses
  scanpy.pp.log1p.
- 'asinh': arcsinh(x / cofactor), for imaging and mass cytometry.
- 'pearson-residuals': Analytic Pearson residuals of counts (RNA; Lause et al.
  2021), optionally clipped. Use normalize_graph for residuals per graph.
- 'z-normalize': Zero mean and unit variance per marker, optionally clipped
  (scanpy.pp.scale).
- 'to-range': Scaling of each marker to [0, 1], optionally after clipping to
  percentiles.
- 'pca': Projection on the principal components that explain a given fraction
  of the variance (scanpy.pp.pca).
- 'intensity-correct': Removal of a per-cell intensity factor shared by all
  markers. Use with normalize_dataset.

Methods without a scanpy function named above are plain NumPy.

Methods can be chained by using the output key of one step as the
input_data_key of the next. Examples are arcsinh followed by 'to-range' with a
quantile, optionally followed by 'intensity-correct', and 'log_normalize' with
min_value 0 (negative values are set to 0 before the log) followed by
'z-normalize' with max_value.

normalize_graph_spatial_neighbor_median is a separate normalization with size
factors smoothed over the graph.
"""
from typing import List, Optional

import numpy as np
from anndata import AnnData
import scanpy as sc

from .graph_model import OmicsGraph

def normalize_graph(tissue_graph: OmicsGraph, normalize_method: str, normalize_args: Optional[dict] = None,
        input_data_key: Optional[str] = None, output_data_key: Optional[str] = None) -> None:
    """Normalize the node data of one graph in place.

    The method is applied to the cells of this graph only. See the module
    docstring for the methods and the _normalize_* functions for their options.
    The output keeps the input markers when the number of columns is unchanged.
    Otherwise its columns are named <method>_<i>, counting from 1.

    Args:
        tissue_graph: OmicsGraph to normalize.
        normalize_method: Method name, a key of normalization_method_fns.
        normalize_args: Keyword arguments of the method function, which is
            called as fn(data, normalize_method, **normalize_args). Scalar
            options are passed directly, for example {'cofactor': 5.0} for
            'asinh'. Options that a method takes as a dictionary must be nested
            under the name of that argument, for example
            normalize_args={'normalize_total_args': {...}}, and likewise
            'pca_args' and 'normalize_log_args'.
        input_data_key: Node data key of the input. By default, the
            unnormalized data.
        output_data_key: Node data key of the output. By default,
            normalize_method.

    Raises:
        AssertionError: If normalize_method or input_data_key is unknown.
        TypeError: If normalize_args names an argument that the method function
            does not accept.
    """
    assert normalize_method in normalization_method_fns

    markers, data = tissue_graph.get_node_data(input_data_key)
    normed_data = normalization_method_fns[normalize_method](data, normalize_method, **(normalize_args or {}))

    _normalization_label = output_data_key if output_data_key is not None else normalize_method
    tissue_graph.set_node_data(normed_data, _normalization_label, _output_markers(markers, normed_data, normalize_method))

def _output_markers(markers: list, normed_data: np.ndarray, normalize_method: str) -> list:
    """Return the column names of the output of a normalization.

    The input markers are kept when the number of columns is unchanged (for
    example, a key derived from a key with another marker set). Otherwise the
    columns are named <method>_<i>, counting from 1 (for example, pca
    components).
    """
    if normed_data.shape[1] == len(markers): return list(markers)
    return [f'{normalize_method}_{i + 1}' for i in range(normed_data.shape[1])]

def normalize_dataset(tissue_graphs: List[OmicsGraph], normalize_method: str, normalize_args: Optional[dict] = None,
        input_data_key: Optional[str] = None, output_data_key: Optional[str] = None) -> None:
    """Normalize the node data of several graphs together, in place.

    The cells of all graphs are stacked into one matrix, the method is applied
    once, and the result is split back per graph. This helps for methods whose
    statistics should be computed across the cells of all graphs (for example
    'pca' or 'intensity-correct'). See the module docstring for the methods.

    Args:
        tissue_graphs: OmicsGraph objects to normalize together. Their input
            data must have the same markers in the same order.
        normalize_method: Method name, a key of normalization_method_fns.
        normalize_args: Keyword arguments of the method function. Dictionary
            options must be nested (see normalize_graph).
        input_data_key: Node data key of the input. By default, the
            unnormalized data.
        output_data_key: Node data key of the output. By default,
            normalize_method.

    Raises:
        AssertionError: If normalize_method or input_data_key is unknown, or if
            a graph has other markers or another marker order than the first.
        TypeError: If normalize_args names an argument that the method function
            does not accept.
    """
    assert normalize_method in normalization_method_fns

    # Stack the data of all graphs into one matrix.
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
    normed_data = normalization_method_fns[normalize_method](data, normalize_method, **(normalize_args or {}))

    _normalization_label = output_data_key if output_data_key is not None else normalize_method
    # Split the normalized matrix back into the graphs.
    for tissue_graph, (sidx, eidx) in zip(tissue_graphs, data_indices):
        sample_normed_data = normed_data[sidx:eidx]
        tissue_graph.set_node_data(sample_normed_data, _normalization_label, _output_markers(markers, sample_normed_data, normalize_method))

def _normalize_by_total_count(data: np.ndarray, normalize_method: str, normalize_total_args: Optional[dict] = None) -> np.ndarray:
    """Scale each cell by its total count, then apply log1p.

    Wraps scanpy.pp.normalize_total and scanpy.pp.log1p. The log is always
    applied, so the 'total_count' key holds log-normalized data.

    Args:
        data: Counts of shape (n_cells, n_markers).
        normalize_method: Unused ('total_count').
        normalize_total_args: Options of scanpy.pp.normalize_total, such as
            'exclude_highly_expressed', 'max_fraction' and 'target_sum'. They
            update the defaults used here: exclude_highly_expressed True,
            max_fraction 0.05, target_sum 1.0. With these defaults, markers
            above 5 % of a cell's counts are left out of the size factor, so a
            cell that has such a marker does not sum to target_sum. From
            normalize_graph or normalize_dataset, pass the options nested:
            normalize_args={'normalize_total_args': {...}}.

    Returns:
        Normalized array of shape (n_cells, n_markers).
    """

    adata = AnnData(data)

    default_args = {
            'exclude_highly_expressed': True,
            'max_fraction': 0.05,
            'target_sum': 1.0
            }
    default_args.update(normalize_total_args or {})
    default_args['inplace'] = False

    normed_data = sc.pp.normalize_total(adata, **default_args)['X']
    normed_data = sc.pp.log1p(normed_data, copy=True)
    return normed_data

def _normalize_by_log(data: np.ndarray, normalize_method: str, normalize_log_args: Optional[dict] = None, pseudocount: float = 1.0,
        min_value: Optional[float] = None):
    """Apply log(x + pseudocount) to each value.

    Values below min_value are first set to it, and the result is optionally
    divided by a constant.

    Args:
        data: Node data of shape (n_cells, n_markers).
        normalize_method: Unused ('log_normalize').
        normalize_log_args: Dictionary of further options. With the key
            'rescale', the logged data are divided by that constant.
        pseudocount: Constant added before the log. The value 1.0 uses
            scanpy.pp.log1p.
        min_value: If not None, values are first clipped below at min_value
            (for example 0.0 for background-subtracted data, where values below
            -pseudocount would otherwise give NaN).

    Returns:
        Normalized array of shape (n_cells, n_markers).
    """
    if min_value is not None:
        data = np.maximum(data, min_value)

    if pseudocount == 1.0:
        normed_data = sc.pp.log1p(data, copy=True)
    else:
        data_cp = np.copy(data)
        normed_data = np.log(data_cp + pseudocount)

    if normalize_log_args and 'rescale' in normalize_log_args:
        normed_data = normed_data / normalize_log_args['rescale']

    return normed_data

def _normalize_by_asinh(data: np.ndarray, normalize_method: str, cofactor: float = 5.0):
    """Apply arcsinh(x / cofactor) to each value.

    This is the standard variance-stabilizing transform for mass and imaging
    cytometry. It is approximately linear for |x| << cofactor and logarithmic
    for |x| >> cofactor. Common cofactors are 5 for mass cytometry counts and
    about 150 or more for fluorescence intensities. It is usually followed by
    'to-range' with a quantile.

    Args:
        data: Node data of shape (n_cells, n_markers).
        normalize_method: Unused ('asinh').
        cofactor: Scale dividing the data before the transform.

    Returns:
        Normalized array of shape (n_cells, n_markers).
    """
    return np.arcsinh(np.asarray(data, dtype=np.float64) / cofactor)

def _normalize_by_pca(data: np.ndarray, normalize_method: str, pca_args: Optional[dict] = None, fraction_variance_explained: float = 0.9):
    """Project cells onto their leading principal components.

    Wraps scanpy.pp.pca. The components up to and including the first one at
    which the cumulative explained variance ratio reaches
    fraction_variance_explained are kept. All computed components are kept if
    the fraction is never reached.

    Args:
        data: Node data of shape (n_cells, n_markers).
        normalize_method: Unused ('pca').
        pca_args: Options passed to scanpy.pp.pca (see the scanpy
            documentation). 'inplace' is ignored and 'copy' is set to False.
            From normalize_graph or normalize_dataset, pass the options nested:
            normalize_args={'pca_args': {...}}.
        fraction_variance_explained: Cumulative explained variance ratio at
            which the components are cut off.

    Returns:
        Array of shape (n_cells, n_components).
    """

    adata = AnnData(data)

    options = dict(pca_args or {})
    options.pop('inplace', None)
    options['copy'] = False

    sc.pp.pca(adata, **options)
    var = adata.uns['pca']['variance_ratio']

    reached = np.argwhere(np.cumsum(var) >= fraction_variance_explained).ravel()
    # The components up to the one reaching the fraction (all if it is
    # never reached).
    idx = int(reached.min()) + 1 if len(reached) else len(var)
    normed_data = adata.obsm['X_pca'][:, :idx]

    return normed_data

def _normalize_by_variance(data: np.ndarray, normalize_method: str, zero_center: bool = True, max_value: Optional[float] = None):
    """Scale each marker to unit variance and, by default, zero mean.

    Wraps scanpy.pp.scale.

    Args:
        data: Node data of shape (n_cells, n_markers).
        normalize_method: Unused ('z-normalize').
        zero_center: Whether the markers are centered.
        max_value: If not None, scaled values are clipped to [-max_value,
            max_value]. The clipping is done here rather than by scanpy,
            because scanpy versions differ in whether the lower bound is
            clipped.

    Returns:
        Normalized array of shape (n_cells, n_markers).
    """

    scaled = sc.pp.scale(data, zero_center = zero_center, copy = True)
    if max_value is not None:
        scaled = np.clip(scaled, -max_value, max_value)
    return scaled

def _normalize_to_range(data: np.ndarray, normalize_method: str, robust: bool = False, alternate_max: float = 5.0,
        quantile: Optional[float] = None):
    """Scale each marker to the range [0, 1].

    A value x of a marker becomes

        (x - x_min) / (x_max - x_min)

    with the minimum and maximum of that marker over the cells passed. Constant
    markers (x_max == x_min) are mapped to 0.

    Args:
        data: Node data of shape (n_cells, n_markers).
        normalize_method: Unused ('to-range').
        robust: If True, x_max is capped at alternate_max (a single value
            shared by all markers) and results above 1 are set to 1.
        alternate_max: Cap used when robust is True.
        quantile: If not None (for example 99.5), each marker is first clipped
            to its [100 - quantile, quantile] percentiles, so that x_min and
            x_max are set by those percentiles rather than by the most extreme
            cells.

    Returns:
        Normalized array of shape (n_cells, n_markers).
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
    """Remove a per-cell intensity factor shared by all markers.

    Such a factor can come from, for example, isotope spillover, nonspecific
    binding, or segmentation and cell size effects. Use with normalize_dataset,
    so that the factor is fit on the cells of all graphs.

    Each marker is standardized over all cells, z = (x - mean) / sd, and a
    per-cell score s is computed:

    - 'total': The mean of the standardized markers (the overall brightness of
      the cell).
    - 'pcK': The first K principal components of the standardized cells (for
      example 'pc1').

    Each marker is regressed on s over all cells (least squares, slope beta)
    and the fitted part is removed:

        x_corrected = x - sd * (s @ beta)

    Labels are not used. Markers keep their units and their mean, but not their
    standard deviation. Constant markers are unchanged.

    Args:
        data: Node data of shape (n_cells, n_markers), for example an arcsinh
            key of all graphs.
        normalize_method: Unused ('intensity-correct').
        factor: 'total' or 'pcK' with an integer K.
        max_pca_cells: Number of cells subsampled to fit the principal
            components ('pcK' only).
        seed: Seed of that subsample.

    Returns:
        Normalized array of shape (n_cells, n_markers).

    Raises:
        ValueError: If factor is neither 'total' nor 'pcK' with an integer K.
    """
    data = np.asarray(data, dtype=np.float64)
    return fit_intensity_factor(data, factor, max_pca_cells=max_pca_cells, seed=seed)[0](data)

def fit_intensity_factor(data: np.ndarray, factor: str = 'total', factor_idx: Optional[list] = None, max_pca_cells: int = 200000,
        seed: int = 0):
    """Fit the 'intensity-correct' normalization as a reusable transform.

    See _normalize_by_intensity_factor for the model. Returning a transform
    allows the factor to be fit on the cells of all graphs and then applied to
    each graph separately.

    Args:
        data: Array of shape (n_cells, n_markers) with the cells of all graphs.
        factor: 'total' or 'pcK' with an integer K.
        factor_idx: Column indices of the markers whose standardized mean
            defines the factor, instead of all markers. Only allowed with
            factor 'total'.
        max_pca_cells: Number of cells subsampled to fit the principal
            components ('pcK' only).
        seed: Seed of that subsample.

    Returns:
        A pair (transform, r2). transform maps an array of shape (n,
        n_markers), with any number of cells n, to its corrected values. r2 has
        shape (n_markers,) and holds, per marker, the share of its standardized
        variance removed by the fit (0 for constant markers).

    Raises:
        AssertionError: If factor_idx is given with a factor other than
            'total'.
        ValueError: If factor is neither 'total' nor 'pcK' with an integer K.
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
    # Constant markers get an r2 of 0.
    r2 = np.where(ss > 0, 1 - ((Z - S @ beta) ** 2).sum(axis=0) / np.where(ss > 0, ss, 1), 0)
    return (lambda x: x - (((x - mu) / sd) @ W @ beta) * sd), r2

def _normalize_by_pearson_residuals(data: np.ndarray, normalize_method: str, theta: float = 100.0, clip: Optional[float] = None):
    """Compute analytic Pearson residuals of counts.

    Follows Lause, Berens & Kobak (2021), as in scanpy's
    normalize_pearson_residuals. The expected count is mu_cg = total_c * p_g,
    where p_g is the share of gene g in all counts of the data passed (per
    graph with normalize_graph). The residual is

        (x - mu) / sqrt(mu + mu^2 / theta)

    from a negative binomial model with overdispersion theta. Genes without
    counts give 0.

    Args:
        data: Raw counts of shape (n_cells, n_genes).
        normalize_method: Unused ('pearson-residuals').
        theta: Overdispersion of the negative binomial model.
        clip: If not None, residuals are clipped to [-clip, clip].

    Returns:
        Residuals of shape (n_cells, n_genes).
    """
    x = np.asarray(data, dtype=np.float64)
    props = x.sum(axis=0) / max(x.sum(), 1e-8)
    mu = x.sum(axis=1, keepdims=True) * props[None, :]
    r = np.divide(x - mu, np.sqrt(mu + mu ** 2 / theta), out=np.zeros_like(mu), where=mu > 0)
    return np.clip(r, -clip, clip) if clip is not None else r

def normalize_graph_spatial_neighbor_median(tissue_graph: OmicsGraph, k_hop: int = 1, use_log: bool = True,
        input_data_key: Optional[str] = None, output_data_key: str = 'spanorm') -> None:
    """Normalize counts by neighborhood-smoothed size factors, in place.

    The size factor of a cell is the median total count over its k-hop
    neighbors on the graph, which serves as a proxy for spatial proximity. Each
    cell is divided by its size factor (at least 1e-8), optionally followed by
    log1p. The approach is inspired by SpaNorm (spatially aware size factors):
    the library size is smoothed over the neighborhood before normalization.

    For k_hop == 1 the neighborhood excludes the cell itself. For k_hop >= 2 it
    includes the cell (see OmicsGraph.get_khop_neighborhood).

    Args:
        tissue_graph: OmicsGraph to normalize.
        k_hop: Neighborhood radius in graph hops.
        use_log: Whether log1p is applied after the scaling.
        input_data_key: Node data key of the input. By default, the
            unnormalized data. The key must hold the raw marker set, because
            the output is stored with the marker names of the unnormalized
            data.
        output_data_key: Node data key of the output.

    Raises:
        AssertionError: If input_data_key is unknown, or if its number of
            columns differs from the number of raw markers.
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

# Method name -> function. The module docstring describes the methods.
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
