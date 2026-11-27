"""Load spatial omics graphs for patch-model training and inference.

load_dataset applies the feature and edge settings of a fit, then builds a
HierarchicalGraphs dataset with partition banks. The module also supports
graph rewiring, label permutations and training-set subsampling.
SORBET.reasoning.load_combined uses the same loader to rebuild a dataset
from saved model options.

A graph key is the string that identifies a graph in the dataset. It is the
name of the graph's OmicsGraph file with the extension replaced by ".pt".
The locations pickle, the label CSV and the cell-type CSV name a graph by
its key without the ".pt" suffix.
"""
from typing import Optional
import os, pickle, zlib

import numpy as np
import torch

import SORBET.data_handling as data_handling
from SORBET.data_handling import spatial_edges, point_mean
from .hierarchy import cell_center
from .dataset import omicsgraph_to_torch
from .dataset_hierarchical import HierarchicalGraphs, bank_tag

def intensity_correction(xs: list, method: str, factor_idx: Optional[list] = None):
    """Fit a label-free intensity factor and return its correction.

    The factor is fitted on all cells with
    SORBET.data_handling.fit_intensity_factor and regressed out of every
    marker. The function prints the variance removed per marker.

    Args:
        xs: Expression arrays of all graphs, each of shape
            (n_cells, n_markers).
        method: "total" uses the mean standardized marker as the factor.
            "pcK" uses the first K principal components.
        factor_idx: Optional column indices for "total". The factor is then
            the mean of these standardized markers instead of all markers.

    Returns:
        A function that maps an array of shape (n_cells, n_markers) to the
        corrected array of the same shape.

    Raises:
        AssertionError: If factor_idx is given with a method other than
            "total".
        ValueError: If the method is unknown.
    """
    transform, r2 = data_handling.fit_intensity_factor(np.vstack(xs), method, factor_idx)
    print(f'--correct {method}: variance removed per marker, median {np.median(r2):.2f} (range {r2.min():.2f}-{r2.max():.2f})')
    return transform

def anchor_distribution(igraph, key: str, mask_key: Optional[str] = None) -> np.ndarray:
    """Return the anchor weight of every cell of a graph.

    The anchor weight of a cell is its share of the graph's total of one
    marker, with negative values set to 0. The partitions place their
    anchors by it.

    Args:
        igraph: OmicsGraph of the graph.
        key: Name of the marker.
        mask_key: Optional node data key. The marker is read from it when
            that key has the marker. Otherwise, and with None, the marker
            is read from the raw data or, failing that, from the cell
            metadata (for example a cell-level stain intensity that is not
            part of the expression panel).

    Returns:
        Float64 array of shape (n_cells,) that sums to 1. It is all zero
        when the graph has no positive value.

    Raises:
        AssertionError: If mask_key is not a node data key of the graph.
        ValueError: If the marker is in neither the raw data nor the
            metadata.
    """
    in_key = mask_key is not None and key in list(igraph.get_node_data(mask_key)[0])
    _, expression = igraph.get_marker(key, node_mask_key=mask_key if in_key else None)
    expression = np.copy(np.asarray(expression, dtype=np.float64))
    expression[expression < 0] = 0.0
    total = np.sum(expression)
    # No positive value in the graph gives zero weights. The partitions then
    # use uniform anchors and the cell share (hierarchy.weighted_order and
    # HierarchicalGraphs._patch_mass). load_dataset prints these graphs.
    return np.nan_to_num(expression / total) if total > 0 else np.zeros_like(expression)

def load_dataset(opts) -> HierarchicalGraphs:
    """Build a patch-model dataset from OmicsGraph files and cell locations.

    Graphs must share the same ordered markers under normalization_key.
    Every cell needs a finite location. Edge construction uses points or
    polygon vertex means in the original coordinate units. Partition
    coordinates use points or polygon area centroids, scaled to micrometers
    by px_size.

    The function prints a summary of the dataset and of every optional step
    it applies.

    Args:
        opts: An object with the following attributes. Attributes described
            as optional may be absent.

            Inputs and model:
                graphs_dirpath: Directory of OmicsGraph files.
                locations: Path of a pickle that maps each graph key,
                    without its ".pt" suffix, to a mapping from cell IDs
                    to points or polygons.
                normalization_key: Node data key to load as expression.
                model: Model name. "kern" enables positions in batches.
                graph_store: Optional. "device" (the default) keeps device
                    copies of the graphs and draws after their first use.
                    Any other value, such as "cpu", keeps them on the host
                    and moves them to the device for each batch (see
                    HierarchicalGraphs.device_cache).

            Edges and partitions:
                graph: Spatial edge specification (see
                    SORBET.data_handling.spatial_edges), or None to keep
                    the stored cell edges.
                keep_edges: Include stored edges when rebuilding edges.
                partition_graph: Optional separate edge specification
                    for partitions. Defaults to the model's cell graph.
                px_size: Micrometers per location coordinate unit.
                partition: Partition spacings in micrometers, sorted
                    before use.
                marker: Marker of the anchor weights, or "none" for
                    uniform anchors.
                anchor_raw: Look up the anchor marker in raw data or
                    metadata instead of preferring normalization_key.
                anchor_floor: Uniform per-cell share in the anchor mixture.
                min_fragment: Minimum component size in cells at the
                    patch level before fragment merging.
                min_region_cells: Minimum component weight in cells at
                    higher levels before fragment merging.
                partition_bank: Number of draws per graph and seed.
                partition_cache: Cache directory, "none" to disable,
                    or None to use learning_dirpath/partition_cache.
                learning_dirpath: Base directory for the default cache.

            Features and labels:
                correct: Intensity factor to remove, or None. It is fitted
                    on all loaded cells before markers are dropped.
                correct_markers: Marker subset for the total intensity
                    factor, or None to use the full panel. Required as
                    an attribute when correct is set.
                drop_markers, drop_markers_file: Optional marker
                    exclusions, applied after intensity correction. The
                    file has one marker per line. Lines that start with
                    "#" are ignored.
                project_file: Optional CSV of marker directions. Project
                    expression after standardizing over all loaded cells
                    (see project_inputs).
                features: Optional input representation. Defaults to
                    "expression". "types" uses cell_types, and "geometry"
                    uses graph and coordinate features (see
                    cell_features). Alternate features cannot be combined
                    with project_file.
                cell_types: CSV required when features is "types".
                null: Optional feature shuffling ("shuffle_cells") or
                    cell graph rewiring ("rewire"). Rewiring preserves
                    the pre-rewire edges for partitioning. Fold-specific
                    label permutations are applied by the caller (see
                    fold_permuted_labels).
                null_seed, rewire_swaps: Optional null RNG seed and
                    rewiring swaps per edge. Defaults are 0 and 1.
                label_file: Optional CSV with the columns graph and label,
                    with a binary label for each graph and both classes
                    represented. The labels replace the stored ones.

    Returns:
        A HierarchicalGraphs dataset keyed by graph key. Its markers list
        follows the final feature-column order, and its vertex_ids arrays
        map tensor rows to the original OmicsGraph cell IDs.

    Raises:
        AssertionError: If a graph lacks normalization_key, the graphs
            differ in markers or marker order, a graph or a cell has no
            finite location, a name in correct_markers, drop_markers or
            project_file matches no marker, features is unknown or is
            combined with project_file, cell_types is missing or lacks a
            graph, or label_file does not give every graph a 0 / 1 label
            with both classes present.
        ValueError: If an edge specification or the intensity factor is
            unknown, or the anchor marker is not found.
    """
    with open(opts.locations, 'rb') as ifile:
        locations = pickle.load(ifile)
    graphs, coords, anchors, vertex_ids, markers = dict(), dict(), dict(), dict(), None
    # Optional edge specification of the partitions' own cell graph.
    pspec, pedges = getattr(opts, 'partition_graph', None), dict()
    for gfname in data_handling.graph_files(opts.graphs_dirpath):
        gid = os.path.splitext(gfname)[0]
        gf = f'{gid}.pt'
        igraph = data_handling.load_omicsgraph(os.path.join(opts.graphs_dirpath, gfname))
        assert opts.normalization_key in igraph.get_node_data_types(), \
            f'{gid}: no node data key {opts.normalization_key} (keys: {sorted(igraph.get_node_data_types())})'
        gm = list(igraph.get_node_data(opts.normalization_key)[0])
        if markers is None: markers = gm
        assert gm == markers, f'{gid}: other markers / marker order than the first graph in {opts.normalization_key}'

        # Converted in memory, without a temporary copy of the dataset.
        g = omicsgraph_to_torch(igraph, opts.normalization_key)
        vertices = igraph.vertices
        assert gid in locations, f'{gid}: not in --locations {opts.locations} (regenerate the locations for these graphs)'
        missing = [v for v in vertices if v not in locations[gid]]
        assert len(missing) == 0, f'{gid}: {len(missing)} cells without coordinates (e.g., {missing[:3]})'
        # Coordinates for the edges.
        pts = np.array([point_mean(locations[gid][v]) for v in vertices])
        # Coordinates for the partitions.
        centers = np.array([cell_center(locations[gid][v]) for v in vertices])
        bad = [v for v, ok in zip(vertices, np.isfinite(pts).all(1) & np.isfinite(centers).all(1)) if not ok]
        assert not bad, f'{gid}: {len(bad)} cells with missing / non-finite coordinates in --locations (e.g. {bad[:3]})'
        # Rebuild the edges from the point or polygon-vertex means.
        if opts.graph is not None:
            ei = spatial_edges(pts, opts.graph)
            if opts.keep_edges: ei = np.unique(np.hstack([g.edge_index.numpy(), ei]), axis=1)
            g.edge_index = torch.tensor(ei, dtype=torch.long)
        # The partitions are built on this graph whatever the model's graph,
        # so opts.graph changes the model's cell graph only.
        if pspec:
            pedges[gf] = torch.tensor(spatial_edges(pts, pspec), dtype=torch.long)
        graphs[gf] = g
        vertex_ids[gf] = np.asarray(vertices)
        coords[gf] = centers * opts.px_size
        if opts.marker.lower() != 'none':
            anchors[gf] = anchor_distribution(igraph, opts.marker, None if opts.anchor_raw else opts.normalization_key)
            # Report once where the anchor marker is read from. A marker
            # outside normalization_key falls back to the raw data or the
            # metadata.
            if len(anchors) == 1:
                src = opts.normalization_key if not opts.anchor_raw and opts.marker in list(igraph.get_node_data(opts.normalization_key)[0]) else 'the raw data / metadata'
                print(f'anchor {opts.marker}: from {src}')
    no_anchor = [gf[:-3] for gf, w in anchors.items() if not w.sum() > 0]
    if no_anchor: print(f'anchor {opts.marker}: no positive value in {len(no_anchor)} graphs (uniform anchors there): ' + ', '.join(no_anchor[:10]) + (' ...' if len(no_anchor) > 10 else ''))
    if opts.correct is not None:
        names = [m.decode() if isinstance(m, bytes) else str(m) for m in markers]
        factor_idx = None
        if opts.correct_markers:
            factor_idx = [next((i for i, n in enumerate(names) if n == f or n.endswith('_' + f)), None) for f in opts.correct_markers]
            assert None not in factor_idx, f'--correct_markers: no marker matches {[f for f, i in zip(opts.correct_markers, factor_idx) if i is None]}' 
        correct = intensity_correction([g.x.numpy() for g in graphs.values()], opts.correct, factor_idx)
        for g in graphs.values(): g.x = torch.tensor(correct(g.x.numpy().astype(np.float64)), dtype=torch.float)
    markers = [m.decode() if isinstance(m, bytes) else str(m) for m in markers]
    drop = list(getattr(opts, 'drop_markers', None) or [])
    if getattr(opts, 'drop_markers_file', None):
        with open(opts.drop_markers_file) as marker_file:
            drop += [line.strip() for line in marker_file if line.strip() and not line.startswith('#')]
    # Markers are dropped after the correction, which is fitted on all
    # markers. The anchor weights were computed in the loading loop and are
    # unaffected.
    if drop:
        hit = [i for i, m in enumerate(markers) if any(m == d or m.endswith('_' + d) for d in drop)]
        unmatched = [d for d in drop if not any(m == d or m.endswith('_' + d) for m in markers)]
        assert not unmatched, f'--drop_markers: no marker matches {unmatched[:5]}'
        keep = torch.tensor([i for i in range(len(markers)) if i not in set(hit)])
        for g in graphs.values(): g.x = g.x[:, keep]
        print(f'dropped {len(hit)} markers: ' + ', '.join(markers[i] for i in hit[:20]) + (' ...' if len(hit) > 20 else ''))
        markers = [markers[i] for i in keep.tolist()]
    # Optional projection of the inputs onto directions (project_inputs).
    if getattr(opts, 'project_file', None):
        assert getattr(opts, 'features', 'expression') == 'expression', '--project_file replaces the expression inputs: not with --features'
        x, markers = project_inputs(graphs, markers, opts.project_file)
        for gf, g in graphs.items(): g.x = torch.tensor(x[gf], dtype=torch.float)
        print(f'--project_file {opts.project_file}: {len(markers)} columns per cell ({", ".join(markers[:8])}{" ..." if len(markers) > 8 else ""})')
    features = getattr(opts, 'features', 'expression')
    # Other cell inputs. The cell graph, positions, partitions and anchors
    # are unchanged.
    if features != 'expression':
        x, markers = cell_features(features, graphs, coords, vertex_ids, getattr(opts, 'cell_types', None))
        for gf, g in graphs.items(): g.x = torch.tensor(x[gf], dtype=torch.float)
        print(f'--features {features}: {len(markers)} columns per cell ({", ".join(markers[:8])}{" ..." if len(markers) > 8 else ""})')
    null, null_seed = getattr(opts, 'null', 'none'), getattr(opts, 'null_seed', 0)
    # Permute the features across the cells of each graph. Positions, edges,
    # anchors and partitions are kept.
    if null == 'shuffle_cells':
        for gf, g in graphs.items():
            g.x = g.x[torch.from_numpy(np.random.default_rng([null_seed, zlib.crc32(gf.encode())]).permutation(g.x.shape[0]))]
    # The label-permutation null is not applied here. The caller relabels the
    # graphs of each repeat (fold_permuted_labels).
    anchors = anchors or None
    levels = sorted(opts.partition)
    cache = None
    # Banks are cached per settings (bank_tag) and per graph inputs
    # (HierarchicalGraphs.fingerprint).
    if (opts.partition_cache or '').lower() != 'none':
        edge_source = repr((os.path.abspath(opts.graphs_dirpath), opts.normalization_key, pspec or opts.graph, False if pspec else opts.keep_edges))
        cache = os.path.join(opts.partition_cache or os.path.join(opts.learning_dirpath, 'partition_cache'),
                bank_tag(edge_source, levels, opts.anchor_floor, opts.min_fragment, opts.min_region_cells,
                    opts.px_size, opts.locations, anchors))
    dataset = HierarchicalGraphs(graphs, coords, levels, anchors, opts.anchor_floor, opts.min_fragment,
            opts.min_region_cells, opts.partition_bank, cache)
    dataset.with_positions = opts.model == 'kern'
    # With a graph_store other than "device" the graphs stay on the host.
    dataset.device_cache = getattr(opts, 'graph_store', 'device') == 'device'
    dataset.markers, dataset.vertex_ids = markers, vertex_ids
    if pspec: dataset.partition_edges = pedges
    # Degree-preserving random rewiring of the model's graph. The partitions
    # keep the spatial edges.
    if null == 'rewire':
        if dataset.partition_edges is None: dataset.partition_edges = {gf: g.edge_index for gf, g in graphs.items()}
        for gf, g in graphs.items():
            g.edge_index = rewire_edges(g.edge_index, g.x.shape[0], [null_seed, zlib.crc32(gf.encode())],
                    # Options without rewire_swaps use one swap per edge.
                    getattr(opts, 'rewire_swaps', 1))
    if null != 'none': print(f'null: {null} (seed {null_seed})')
    # Replace the graph labels by other 0 / 1 labels.
    if getattr(opts, 'label_file', None):
        import csv
        with open(opts.label_file) as f: other = {f'{r_["graph"]}.pt': int(r_["label"]) for r_ in csv.DictReader(f)}
        missing = [gf for gf in graphs if gf not in other]
        assert not missing and set(other[gf] for gf in graphs) == {0, 1}, f'--label_file: 0 / 1 labels for every graph (missing {missing[:3]})'
        dataset.set_labels({gf: other[gf] for gf in graphs})
        print(f'labels from {opts.label_file}: {sum(other[gf] for gf in graphs)} of {len(graphs)} graphs label 1')
    deg = [g.edge_index.shape[1] / g.x.shape[0] for g in graphs.values()]
    print(f'{len(graphs)} graphs, {sum(g.x.shape[0] for g in graphs.values())} cells, {len(markers)} markers; mean degree median '
          f'{np.median(deg):.2f}; partitions {levels} um{f" on {pspec}" if pspec else ""}, anchors {opts.marker}{" (raw)" if opts.anchor_raw else ""}; bank cache {cache}')
    return dataset

def read_cell_types(fpath: str) -> dict:
    """Read a cell-type CSV into a nested mapping.

    The CSV has the columns graph, vertex and state (or type).
    SORBET.reasoning.niches.write_states writes such a file.

    Args:
        fpath: Path of the CSV.

    Returns:
        A mapping from the value of the graph column (the graph key without
        its ".pt" suffix) to a mapping from cell ID (str) to cell type.
    """
    import csv
    out = dict()
    with open(fpath) as f:
        for r in csv.DictReader(f): out.setdefault(r["graph"], dict())[str(r["vertex"])] = r.get("state", r.get("type"))
    return out

def _vertex_str(v) -> str:
    """Return a cell ID as str (numpy scalars unwrapped, bytes decoded)."""
    v = v.item() if hasattr(v, "item") else v
    return v.decode() if isinstance(v, bytes) else str(v)

def project_inputs(graphs: dict, markers: list, fpath: str):
    """Project the cell inputs onto marker directions.

    Each marker is z-scored over all cells of all graphs. This is
    transductive and label-free, like
    SORBET.learning.train_sgc.input_standardization over all graphs.
    Constant markers are centered only. The z-scores are then multiplied by
    the directions.

    Args:
        graphs: Mapping from graph key to torch graph, with x of shape
            (n_cells, n_markers).
        markers: Marker names of the columns of x.
        fpath: CSV with a marker column and one column per direction. A
            marker of the file matches the input marker of the same name
            or, failing that, the first input marker that ends with "_"
            plus the name. Input markers absent from the file get weight 0.

    Returns:
        A mapping from graph key to a float64 array of shape
        (n_cells, n_directions), and the column names "proj:<direction>".

    Raises:
        AssertionError: If the file has no marker column or no direction
            column, names a marker that is not in the inputs, or has
            several rows that match the same input marker.
    """
    import pandas as pd
    P = pd.read_csv(fpath)
    assert 'marker' in P.columns and len(P.columns) > 1, f'--project_file {fpath}: needs a marker column and direction columns'
    dirs = [c for c in P.columns if c != 'marker']
    exact = {m: i for i, m in enumerate(markers)}
    # Match the exact name first, then the suffix after '_'.
    idx = [exact.get(str(f), next((i for i, m in enumerate(markers) if m.endswith('_' + str(f))), None)) for f in P.marker]
    missing = [str(f) for f, i in zip(P.marker, idx) if i is None]
    assert not missing, f'--project_file {fpath}: {len(missing)} markers not in the inputs (e.g. {missing[:5]})'
    assert len(set(idx)) == len(idx), f'--project_file {fpath}: several rows name the same input marker'
    W = np.zeros((len(markers), len(dirs)))
    for i, row in zip(idx, P[dirs].values): W[i] = row
    allx = np.vstack([g.x.numpy().astype(np.float64) for g in graphs.values()])
    mu, sd = allx.mean(0), allx.std(0); sd[sd == 0] = 1.0
    return {gf: ((g.x.numpy().astype(np.float64) - mu) / sd) @ W for gf, g in graphs.items()}, [f'proj:{d}' for d in dirs]

def cell_features(features: str, graphs: dict, coords: dict, vertex_ids: dict, cell_types_fpath: Optional[str] = None):
    """Build cell inputs that replace the expression.

    Args:
        features: Input representation.

            "types": One-hot cell types. Cells without a type, and cells
                typed "unassigned", "?" or "", are all zero. The model then
                sees which cell types are where, not the expression
                profiles. Its graph-derived columns hold the type
                composition of the neighborhoods.
            "geometry": No omics. The columns are log(1 + degree in the
                cell graph), log(1 + number of other cells within 25
                micrometers) and the log of the mean distance to the 6
                nearest cells in micrometers (floored at 1e-3). This is
                the spatial structure of the tissue alone.
        graphs: Mapping from graph key to torch graph.
        coords: Mapping from graph key to cell coordinates in micrometers,
            shape (n_cells, 2).
        vertex_ids: Mapping from graph key to the cell IDs in row order.
        cell_types_fpath: CSV read by read_cell_types. Required for
            "types".

    Returns:
        A mapping from graph key to a float64 array of shape
        (n_cells, n_columns), and the column names. The names are
        "type:<name>" in sorted order for "types", and log_degree,
        log_density_25um and log_nn6_distance for "geometry".

    Raises:
        AssertionError: If features is neither "types" nor "geometry", if
            "types" has no cell_types_fpath, or if the file has no rows for
            a graph.
    """
    from scipy.spatial import cKDTree
    out = dict()
    if features == 'types':
        assert cell_types_fpath, "features 'types' needs cell_types_fpath (a CSV with columns graph, vertex, state)"
        types = read_cell_types(cell_types_fpath)
        names = sorted({t for d in types.values() for t in d.values()} - {'unassigned', '?', '', None})
        index = {t: i for i, t in enumerate(names)}
        missing = [gf for gf in graphs if gf[:-3] not in types]
        assert not missing, f'cell_types_fpath {cell_types_fpath}: no types for {len(missing)} graphs (e.g. {missing[:3]})'
        typed = 0
        for gf in graphs:
            d = types[gf[:-3]]; x = np.zeros((len(vertex_ids[gf]), len(names)))
            for i, v in enumerate(vertex_ids[gf]):
                j = index.get(d.get(_vertex_str(v)))
                if j is not None: x[i, j] = 1.0; typed += 1
            out[gf] = x
        n = sum(len(v) for v in vertex_ids.values())
        print(f'--features types: {len(names)} types, {typed} of {n} cells typed ({typed / n:.1%})')
        return out, [f'type:{t}' for t in names]
    assert features == 'geometry', f'--features {features}: expression, types or geometry'
    for gf, g in graphs.items():
        c = np.asarray(coords[gf], dtype=np.float64); tree = cKDTree(c)
        deg = np.bincount(g.edge_index[0].numpy(), minlength=len(c))
        dens = np.array([len(n_) - 1 for n_ in tree.query_ball_point(c, 25.0)])
        k = min(7, len(c))
        dist = tree.query(c, k)[0][:, 1:].mean(1) if k > 1 else np.zeros(len(c))
        out[gf] = np.column_stack([np.log1p(deg), np.log1p(dens), np.log(np.maximum(dist, 1e-3))])
    return out, ['log_degree', 'log_density_25um', 'log_nn6_distance']

def rewire_edges(edge_index: torch.Tensor, n: int, seed, swaps_per_edge: float = 10) -> torch.Tensor:
    """Return a degree-preserving random rewiring of an undirected graph.

    The rewiring uses networkx double-edge swaps. Each swap replaces two
    edges, so about exp(-2 * swaps_per_edge) of the original edges survive
    at small swaps_per_edge (about 13% at 1). At 10 the overlap with the
    original edges is comparable to that of a random graph with the same
    degrees (about 0.2-0.3% for a 6-nearest-neighbor graph).

    Args:
        edge_index: Edges of shape (2, E). Both directions of an edge count
            once, and self-loops are dropped.
        n: Number of cells.
        seed: Seed of numpy.random.default_rng, an int or a sequence of
            ints.
        swaps_per_edge: Number of swaps per undirected edge.

    Returns:
        Int64 tensor of shape (2, 2 * n_edges). The first half has every
        rewired edge once, and the second half has the same edges reversed.

    Raises:
        networkx.NetworkXException: If the graph has more than one edge and
            fewer than four cells, or the swaps are not completed within
            100 attempts per swap.
    """
    import networkx as nx
    pairs = set(tuple(sorted(e)) for e in edge_index.numpy().T.tolist() if e[0] != e[1])
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(pairs)
    m = G.number_of_edges()
    k = int(round(swaps_per_edge * m))
    if m > 1 and k > 0: nx.double_edge_swap(G, nswap=k, max_tries=100 * k, seed=int(np.random.default_rng(seed).integers(2 ** 31)))
    e = np.array(list(G.edges()), dtype=np.int64).T.reshape(2, -1)
    return torch.from_numpy(np.hstack([e, e[::-1]]))

def subsample_train(train_ids: list, labels: list, fraction: float, seed) -> list:
    """Return a stratified subsample of the training graphs.

    Per label, max(2, round(fraction * n)) of its n graphs are kept, at most
    all n. The order of train_ids is kept.

    Args:
        train_ids: Graph keys of the training graphs.
        labels: Label of each graph, in the order of train_ids.
        fraction: Share of the graphs of each label to keep.
        seed: Seed of numpy.random.default_rng.

    Returns:
        The graph keys of the kept graphs.
    """
    rng = np.random.default_rng(seed)
    keep = set()
    for y in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == y]
        keep |= set(rng.choice(idx, size=min(len(idx), max(2, int(round(fraction * len(idx))))), replace=False).tolist())
    return [gf for i, gf in enumerate(train_ids) if i in keep]

def fold_permuted_labels(labels: dict, test_folds: list, seed) -> dict:
    """Permute the graph labels within the test folds of one repeat.

    This is the label-permutation null of one repeat. The label of each
    graph is permuted among the graphs of its test fold, each fold
    independently (a restricted permutation with the folds as blocks).

    Every test fold, and so every training set, keeps the class counts of
    the true labels. No test fold becomes single-class, and the class
    balance is that of the fit on the true labels. Fold membership is
    independent of the features beyond the stratification, so the permuted
    labels are too.

    Args:
        labels: Mapping from graph key to label.
        test_folds: Graph keys of the test graphs of each split of the
            repeat. The folds must be disjoint.
        seed: Seed of numpy.random.default_rng.

    Returns:
        A mapping from graph key to permuted label (int) for the graphs of
        the folds only. Graphs outside the folds are never fitted or tested
        in the repeat.

    Raises:
        AssertionError: If the folds overlap or contain a graph that is not
            in labels.
    """
    rng = np.random.default_rng(seed)
    flat = [gf for fold in test_folds for gf in fold]
    assert len(flat) == len(set(flat)) and set(flat) <= set(labels), 'the test folds must be disjoint graphs of the dataset'
    out = dict()
    for fold in test_folds:
        ys = rng.permutation([labels[gf] for gf in fold])
        out.update({gf: int(y) for gf, y in zip(fold, ys)})
    return out
