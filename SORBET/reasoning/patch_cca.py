"""Pair cell profiles with patch representations for sparse CCA.

Use graph_pairs to construct the weighted pairing for one graph,
fold_statistics to summarize pairs by fold, and graph_variates to
project the pairs onto fitted components.

X contains cell profiles with the model's input standardization. By
default Y contains the standardized patch statistics used by the
model's head, including its learned mixture of statistics. Across D
partition draws, each cell has one pair per draw with weight 1 / D.
The sparse pairing matrix stores these weights without expanding the
paired arrays. Folds are assigned at graph level.

Graph centering pools within-graph variation. Global centering includes
between-graph differences. A profile permutation shuffles cell rows
within each graph and cell group, then recomputes patch representations
with the same model, edges, and assignments. The cell profiles that
enter X also contribute to their paired patches in Y under the null.

The CCA notation (X, Y, canonical weight vectors, canonical variates,
components) is defined in SORBET.reasoning.cca_model.
"""
import os, csv, json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .cca_model._statistics import CCASufficientStatistics, combine_statistics

def assign_graph_folds(ids: Sequence[str], labels: Sequence[int], K: int, seed: int = 0) -> np.ndarray:
    """Assign each graph to one of K folds, stratified by label.

    The graphs of each label are shuffled and dealt to the folds in
    turn. The deal continues from one label to the next.

    Args:
        ids: Graph IDs.
        labels: Label of each graph.
        K: Number of folds.
        seed: Seed of the shuffles.

    Returns:
        Integer array of shape (len(ids),) with a fold in [0, K) per
        graph.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    folds = np.empty(len(ids), dtype=int)
    start = 0
    for y in np.unique(labels):
        idx = rng.permutation(np.where(labels == y)[0])
        folds[idx] = (start + np.arange(len(idx))) % K
        start += len(idx)
    return folds

def standardized_inputs(model, x: torch.Tensor) -> torch.Tensor:
    """Apply the model's input standardization to cell profiles.

    Args:
        model: Fitted patch model with input_mean and input_sd.
        x: Cell profiles of shape (n_cells, in_channel). No columns are
            selected here, so x must already have exactly the model's
            in_channel input columns.

    Returns:
        (x - input_mean) / input_sd, of the same shape as x.
    """
    return (x - model.input_mean) / model.input_sd

def expression_clusters(model, graphs, ids: Sequence[str], k: int = 15, n_pcs: int = 30, seed: int = 0,
        max_fit_cells: int = 200000) -> Dict[str, np.ndarray]:
    """Fit expression clusters for use as cell permutation groups.

    Sample up to max_fit_cells from the pooled cells of the supplied
    graphs. Fit PCA when the input has more than n_pcs columns, then fit
    MiniBatchKMeans on the sampled cells. Assign every cell of each
    supplied graph to a cluster, in that graph's cell row order. Graph
    labels are unused. The caller controls which graphs enter the fit.

    Args:
        model: Fitted patch model, used for its input standardization.
        graphs: Dataset containing the graphs.
        ids: Dataset graph keys.
        k: Number of clusters.
        n_pcs: Number of principal components.
        seed: Seed of the subsample, PCA and k-means.
        max_fit_cells: Maximum number of cells used for the fit.

    Returns:
        A mapping from graph key to the cluster code of each cell.
    """
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    with torch.no_grad():
        Xs = {gf: standardized_inputs(model, graphs.graphs[gf].x.to(model.input_mean.device)).cpu().numpy() for gf in ids}
    rng = np.random.default_rng(seed)
    allx = np.vstack([Xs[gf] for gf in ids])
    fit = allx[rng.choice(len(allx), min(max_fit_cells, len(allx)), replace=False)]
    pca = PCA(n_components=n_pcs, random_state=seed).fit(fit) if allx.shape[1] > n_pcs else None
    tr = (lambda A: pca.transform(A)) if pca is not None else (lambda A: A)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3).fit(tr(fit))
    return {gf: km.predict(tr(Xs[gf])) for gf in ids}

def load_cell_types(fpath: str, graphs, ids: Sequence[str]) -> Dict[str, np.ndarray]:
    """Map annotated cell types to codes in graph cell row order.

    The CSV uses graph stems in graph, original OmicsGraph IDs in vertex,
    and annotations in type or state. The result is keyed by dataset
    graph name, including its extension. Unmatched and "unassigned"
    cells receive code -1 and stay fixed in within_group_permutation.
    """
    from .niches import vertex_key
    types = dict()
    with open(fpath) as f:
        for r in csv.DictReader(f):
            t = r.get("type", r.get("state"))
            assert t is not None, f'{fpath}: needs a type or state column'
            if t != "unassigned": types[(r["graph"], str(r["vertex"]))] = t
    codes = {t: i for i, t in enumerate(sorted(set(types.values())))}
    out = dict()
    for gf in ids:
        gid = gf.rsplit('.', 1)[0]
        out[gf] = np.array([codes.get(types.get((gid, vertex_key(v))), -1) for v in graphs.vertex_ids[gf]])
    return out

def within_group_permutation(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return source row indices for a within-group cell permutation.

    Index the feature matrix by the result to shuffle profiles among
    positions with the same group code. Cells with negative codes stay
    fixed.
    """
    perm = np.arange(len(groups))
    for g in np.unique(groups):
        if g < 0: continue
        idx = np.where(groups == g)[0]
        perm[idx] = idx[rng.permutation(len(idx))]
    return perm

@torch.no_grad()
def graph_pairs(model, graphs, gf: str, draws: Sequence[int], device: torch.device, y_key: str = "standardized",
        perm: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, sp.csr_matrix]:
    """Pair each cell of a graph with its patch in every draw.

    Args:
        model: Fitted patch model providing input scaling and embeddings.
        graphs: Dataset containing the graph and its partition bank.
        gf: Dataset graph key.
        draws: Nonempty sequence of partition draw indices.
        device: Device for computing representations.
        y_key: Output key of the patch representation to pair with cells.
        perm: Optional source row indices for cell profiles. Graph edges
            and patch assignments still refer to the original positions.

    Returns:
        (X, Y, M). X has one standardized feature row per cell position.
        Y has one row per patch, grouped by draw in the supplied order.
        M is a CSR matrix of shape (n_patch_rows, n_cells) with weight
        1 / len(draws) for each cell-to-patch pair.
    """
    Ys, rows, cols, offset = list(), list(), list(), 0
    for d in draws:
        data = graphs.batch([gf], [d], device)
        hk = data.hierarchy_kwargs()
        x = data.x if perm is None else data.x[torch.as_tensor(perm, device=data.x.device)]
        pe = model.patch_embedding(x, data.edge_index, data.batch, **hk)
        a1 = hk["assign_1"].cpu().numpy()
        Ys.append(pe[y_key].double().cpu().numpy())
        rows.append(a1 + offset); cols.append(np.arange(len(a1)))
        offset += Ys[-1].shape[0]
    X = standardized_inputs(model, x).double().cpu().numpy()
    M = sp.csr_matrix((np.full(sum(len(r) for r in rows), 1.0 / len(draws)), (np.concatenate(rows), np.concatenate(cols))),
            shape=(offset, X.shape[0]))
    return X, np.vstack(Ys), M

def fold_statistics(model, graphs, ids: Sequence[str], folds: np.ndarray, K: int, draws: Sequence[int], device: torch.device,
        center: str = "graph", y_key: str = "standardized", groups: Optional[Dict[str, np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None) -> List[CCASufficientStatistics]:
    """Return sufficient statistics in fold-index order.

    Supply one fold index per graph in ids. Each of the K folds must
    contain a graph. Use center="graph" to pool within-graph moments or
    center="global" to retain between-graph variation. Supplying groups
    and rng independently permutes profiles within each graph and
    its cell groups before computing the fold statistics.

    The remaining arguments are passed to graph_pairs.

    Returns:
        A list of K CCASufficientStatistics.

    Raises:
        AssertionError: If a fold contains no graph.
    """
    acc = [None] * K
    for gf, k in zip(ids, folds):
        perm = within_group_permutation(groups[gf], rng) if groups is not None else None
        X, Y, M = graph_pairs(model, graphs, gf, draws, device, y_key, perm)
        s = CCASufficientStatistics.from_pairs(X, Y, M)
        acc[k] = s if acc[k] is None else combine_statistics([acc[k], s], center)
    assert all(a is not None for a in acc), 'a fold without graphs'
    return acc

@torch.no_grad()
def graph_variates(cca, model, graphs, ids: Sequence[str], draws: Sequence[int], device: torch.device,
        y_key: str = "standardized") -> Dict[str, Dict[str, np.ndarray]]:
    """Project cell and patch pairs onto fitted canonical components.

    Each graph's result contains the canonical variates u and v with
    shape (n_cells, n_components). u contains the cell variates. v
    averages the variates of the patches that contain the cell over the
    supplied draws. rho contains one within-graph correlation per
    component, calculated over the weighted cell-to-patch pairs before
    averaging the patch variates. n_cells gives the row count.

    Args:
        cca: Fitted CCA model with canonical_weight_vectors.
        model: Fitted patch model.
        graphs: Dataset containing the graphs.
        ids: Dataset graph keys.
        draws: Partition draw indices.
        device: Device for computing representations.
        y_key: Output key of the patch representation paired with cells.
    """
    a, b = cca.canonical_weight_vectors
    out = dict()
    for gf in ids:
        X, Y, M = graph_pairs(model, graphs, gf, draws, device, y_key)
        U, V = X @ a.T, Y @ b.T
        s = CCASufficientStatistics.from_pairs(U, V, M)
        rho = np.diag(s.Mxy) / np.sqrt(np.maximum(np.diag(s.Mxx) * np.diag(s.Myy), np.finfo(float).tiny))
        out[gf] = {"u": U, "v": np.asarray(M.T @ V) / np.asarray(M.sum(0)).reshape(-1, 1), "rho": rho, "n_cells": X.shape[0]}
    return out

def kept_components(model_dir: str, n_fitted: int, all_components: bool = False) -> int:
    """Return the number of components to keep.

    Read n_kept from scca_selection.json in model_dir and cap it at
    n_fitted. Return n_fitted when all_components is true or the file is
    missing.
    """
    fp = os.path.join(model_dir, 'scca_selection.json')
    if all_components or not os.path.exists(fp): return n_fitted
    with open(fp) as f: return min(int(json.load(f)["n_kept"]), n_fitted)
