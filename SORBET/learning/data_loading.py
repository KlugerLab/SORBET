"""Loading the patch models' dataset (moved unchanged from scripts/1_1_fit_sgc_model.py, which imports it; also used to
rebuild the dataset of a saved model, SORBET.reasoning.load_combined): the OmicsGraphs of a directory as torch graphs
with the fit's cell graph, intensity correction, dropped markers and nulls, and their HierarchicalGraphs (partition
banks anchored by a marker, cached per settings); plus the rewiring and label-permutation nulls and the training-set
subsampling of the fit.
load_dataset takes the fit's options (1_1_fit_sgc_model.py; any object with those attributes, e.g. a saved model's
data_opts).
"""
import os, pickle, zlib

import numpy as np
import torch

import SORBET.data_handling as data_handling
from SORBET.data_handling import spatial_edges, point_mean # the cell-graph construction of the preprocessing scripts
from .hierarchy import cell_center
from .dataset import omicsgraph_to_torch
from .dataset_hierarchical import HierarchicalGraphs, bank_tag

def intensity_correction(xs: list, method: str, factor_idx: list = None):
    """Label-free per-cell intensity factor fit on all cells (data_handling.fit_intensity_factor: total, the mean
    standardized marker, or of the factor_idx markers; pcK: the first K principal components), regressed out of every
    marker; returns the transform x -> corrected x
    """
    transform, r2 = data_handling.fit_intensity_factor(np.vstack(xs), method, factor_idx)
    print(f'--correct {method}: variance removed per marker, median {np.median(r2):.2f} (range {r2.min():.2f}-{r2.max():.2f})')
    return transform

def anchor_distribution(igraph, key: str, mask_key: str = None) -> np.ndarray:
    """Per cell, the marker's (negative values: 0) share of the graph's total (the anchor weights of the partitions):
    from the node data key mask_key if it has the marker, else from the raw data or the metadata (e.g. CosMx Mean.S100B,
    a cell-level stain that is not a gene of the expression keys)
    """
    in_key = mask_key is not None and key in list(igraph.get_node_data(mask_key)[0])
    _, expression = igraph.get_marker(key, node_mask_key=mask_key if in_key else None)
    expression = np.copy(np.asarray(expression, dtype=np.float64))
    expression[expression < 0] = 0.0
    return np.nan_to_num(expression / np.sum(expression))

def load_dataset(opts) -> HierarchicalGraphs:
    """The HierarchicalGraphs dataset (see module docstring)
    """
    with open(opts.locations, 'rb') as ifile:
        locations = pickle.load(ifile)
    graphs, coords, anchors, vertex_ids, markers = dict(), dict(), dict(), dict(), None
    pspec, pedges = getattr(opts, 'partition_graph', None), dict() # --partition_graph: the partitions' own cell graph
    for gfname in sorted(os.listdir(opts.graphs_dirpath)):
        gid = os.path.splitext(gfname)[0]
        gf = f'{gid}.pt'
        igraph = data_handling.load_omicsgraph(os.path.join(opts.graphs_dirpath, gfname))
        gm = list(igraph.get_node_data(opts.normalization_key)[0])
        if markers is None: markers = gm
        assert gm == markers, f'{gid}: other markers / marker order than the first graph in {opts.normalization_key}'

        g = omicsgraph_to_torch(igraph, opts.normalization_key) # in memory (no temporary copy of the dataset)
        vertices = igraph.vertices
        assert gid in locations, f'{gid}: not in --locations {opts.locations} (regenerate the locations for these graphs)'
        missing = [v for v in vertices if v not in locations[gid]]
        assert len(missing) == 0, f'{gid}: {len(missing)} cells without coordinates (e.g., {missing[:3]})'
        if opts.graph is not None: # edges from the point / polygon-vertex means (as the preprocessing)
            ei = spatial_edges(np.array([point_mean(locations[gid][v]) for v in vertices]), opts.graph)
            if opts.keep_edges: ei = np.unique(np.hstack([g.edge_index.numpy(), ei]), axis=1)
            g.edge_index = torch.tensor(ei, dtype=torch.long)
        if pspec: # the patches cut on this graph whatever the model's graph (--graph rows change the operator only)
            pedges[gf] = torch.tensor(spatial_edges(np.array([point_mean(locations[gid][v]) for v in vertices]), pspec), dtype=torch.long)
        graphs[gf] = g
        vertex_ids[gf] = np.asarray(vertices)
        coords[gf] = np.array([cell_center(locations[gid][v]) for v in vertices]) * opts.px_size
        if opts.marker.lower() != 'none':
            anchors[gf] = anchor_distribution(igraph, opts.marker, None if opts.anchor_raw else opts.normalization_key)
            if len(anchors) == 1: # where the anchor comes from (a gene outside the key, or a stain, falls back to the raw data / metadata)
                src = opts.normalization_key if not opts.anchor_raw and opts.marker in list(igraph.get_node_data(opts.normalization_key)[0]) else 'the raw data / metadata'
                print(f'anchor {opts.marker}: from {src}')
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
        drop += [l.strip() for l in open(opts.drop_markers_file) if l.strip() and not l.startswith('#')]
    if drop: # after the correction (fit on all markers); the anchor marker comes from the raw data and is unaffected
        hit = [i for i, m in enumerate(markers) if any(m == d or m.endswith('_' + d) for d in drop)]
        unmatched = [d for d in drop if not any(m == d or m.endswith('_' + d) for m in markers)]
        assert not unmatched, f'--drop_markers: no marker matches {unmatched[:5]}'
        keep = torch.tensor([i for i in range(len(markers)) if i not in set(hit)])
        for g in graphs.values(): g.x = g.x[:, keep]
        print(f'dropped {len(hit)} markers: ' + ', '.join(markers[i] for i in hit[:20]) + (' ...' if len(hit) > 20 else ''))
        markers = [markers[i] for i in keep.tolist()]
    features = getattr(opts, 'features', 'expression')
    if features != 'expression': # other cell inputs (the cell graph, positions, partitions and anchors unchanged)
        x, markers = cell_features(features, graphs, coords, vertex_ids, getattr(opts, 'cell_types', None))
        for gf, g in graphs.items(): g.x = torch.tensor(x[gf], dtype=torch.float)
        print(f'--features {features}: {len(markers)} columns per cell ({", ".join(markers[:8])}{" ..." if len(markers) > 8 else ""})')
    null, null_seed = getattr(opts, 'null', 'none'), getattr(opts, 'null_seed', 0)
    if null == 'shuffle_cells': # features permuted across the cells of each graph (positions, edges, anchors, partitions kept)
        for gf, g in graphs.items():
            g.x = g.x[torch.from_numpy(np.random.default_rng([null_seed, zlib.crc32(gf.encode())]).permutation(g.x.shape[0]))]
    # permute_labels: per repeat, within its test folds (fold_permuted_labels; the fit script relabels before each repeat)
    anchors = anchors or None
    levels = sorted(opts.partition)
    cache = None
    if (opts.partition_cache or '').lower() != 'none': # banks cached per settings (bank_tag) and graph inputs (fingerprint)
        edge_source = repr((os.path.abspath(opts.graphs_dirpath), opts.normalization_key, pspec or opts.graph, False if pspec else opts.keep_edges))
        cache = os.path.join(opts.partition_cache or os.path.join(opts.learning_dirpath, 'partition_cache'),
                bank_tag(edge_source, levels, opts.anchor_floor, opts.min_fragment, opts.min_region_cells,
                    opts.px_size, opts.locations, anchors))
    dataset = HierarchicalGraphs(graphs, coords, levels, anchors, opts.anchor_floor, opts.min_fragment,
            opts.min_region_cells, opts.partition_bank, cache)
    dataset.with_positions = opts.model == 'kern'
    dataset.markers, dataset.vertex_ids = markers, vertex_ids
    if pspec: dataset.partition_edges = pedges
    if null == 'rewire': # the model's graph: degree-preserving random rewiring (the partitions keep the spatial edges)
        if dataset.partition_edges is None: dataset.partition_edges = {gf: g.edge_index for gf, g in graphs.items()}
        for gf, g in graphs.items():
            g.edge_index = rewire_edges(g.edge_index, g.x.shape[0], [null_seed, zlib.crc32(gf.encode())],
                    getattr(opts, 'rewire_swaps', 1)) # options saved before --rewire_swaps: one swap per edge
    if null != 'none': print(f'null: {null} (seed {null_seed})')
    if getattr(opts, 'label_file', None): # other 0 / 1 graph labels (e.g. the slide; 1_9_clinical_confounding.py)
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
    """graph -> {vertex (str): type} from a CSV graph,vertex,state (or type), e.g. 4_0_cell_states.py's output
    """
    import csv
    out = dict()
    with open(fpath) as f:
        for r in csv.DictReader(f): out.setdefault(r["graph"], dict())[str(r["vertex"])] = r.get("state", r.get("type"))
    return out

def _vertex_str(v) -> str:
    v = v.item() if hasattr(v, "item") else v
    return v.decode() if isinstance(v, bytes) else str(v)

def cell_features(features: str, graphs: dict, coords: dict, vertex_ids: dict, cell_types_fpath: str = None):
    """The cell inputs of --features (graph -> cells x columns, the column names):
        types     one-hot cell types (cell_types_fpath; unassigned / untyped cells: all zero): the model then sees which
                  cell types are where (with the graph columns: the types' neighbourhood compositions), not the profiles
        geometry  no omics: log(1 + degree in the cell graph), log(1 + cells within 25 um), log mean distance to the 6
                  nearest cells (um): the tissue's spatial structure alone
    """
    from scipy.spatial import cKDTree
    out = dict()
    if features == 'types':
        assert cell_types_fpath, '--features types: needs --cell_types (graph,vertex,state; 4_0_cell_states.py)'
        types = read_cell_types(cell_types_fpath)
        names = sorted({t for d in types.values() for t in d.values()} - {'unassigned', '?', '', None})
        index = {t: i for i, t in enumerate(names)}
        missing = [gf for gf in graphs if gf[:-3] not in types]
        assert not missing, f'--cell_types {cell_types_fpath}: no types for {len(missing)} graphs (e.g. {missing[:3]})'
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
    """A degree-preserving random rewiring of an undirected graph (networkx double-edge swaps, swaps_per_edge per edge),
    both directions. Each swap replaces two edges, so about exp(-2 swaps_per_edge) of the original edges survive at small
    swaps_per_edge (13% at 1, the default before 2026-11-05); at 10 the overlap with the original edges is at the level of
    a random graph of the same degrees (~0.2-0.3% for kNN-6)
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
    """A stratified subsample of the training graphs: per label, max(2, round(fraction * n)) graphs (order kept)
    """
    rng = np.random.default_rng(seed)
    keep = set()
    for y in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == y]
        keep |= set(rng.choice(idx, size=min(len(idx), max(2, int(round(fraction * len(idx))))), replace=False).tolist())
    return [gf for i, gf in enumerate(train_ids) if i in keep]

def fold_permuted_labels(labels: dict, test_folds: list, seed) -> dict:
    """The label-permutation null of one repeat: each graph's label permuted among the graphs of its test fold, each
    fold independently (a restricted permutation, the folds as blocks). Every test fold, and so every training set,
    keeps the class counts of the true labels (no single-class test fold, the same class balance as the reference);
    fold membership is independent of the features beyond the stratification, so the permuted labels are too.
    labels: graph -> label; test_folds: the repeat's test graphs per split (disjoint). Only the graphs of the folds are
    returned (graphs outside the repeat's splits are never fitted or tested in it)
    """
    rng = np.random.default_rng(seed)
    flat = [gf for fold in test_folds for gf in fold]
    assert len(flat) == len(set(flat)) and set(flat) <= set(labels), 'the test folds must be disjoint graphs of the dataset'
    out = dict()
    for fold in test_folds:
        ys = rng.permutation([labels[gf] for gf in fold])
        out.update({gf: int(y) for gf, y in zip(fold, ys)})
    return out
