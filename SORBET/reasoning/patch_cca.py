"""Sparse CCA between each cell and the patches that contain it (stage 5; scripts 5_1-5_3).

Pairs: X = a cell's standardized input profile x (the model's input standardization; in_channel columns), Y = the
representation of a patch containing it (default "standardized": rn, the patch's mixed statistics after the patch
standardization, the head's input; the model's F columns, "<marker>|<block>"). A patch is not a single cell: rn mixes
max / mean / quantiles of the cells' columns h = [x | Sx | S^2 x] with the learned per-column weights. Each cell is paired
with its patch in each of D partition draws, each pair with weight 1 / D, so every cell counts once (a patch's weight is
its cell count / D). The pairs are never expanded: per graph, CCASufficientStatistics.from_pairs over the (patches x
cells) assignment.

Centering: "graph" (default) centers X and Y within each graph and pools the within-graph (co)variances, so the
components describe coupling within tissues, not composition differences between patients; "global" centers on the
pooled means (between-graph differences included).

Null (5_2): the cells' profiles are permuted within each graph and within groups of cells (default: expression
clusters, k-means of x; or annotated cell types), the patches recomputed by the model on the same partitions, and the
same CV repeated. It keeps the composition of each graph and where each kind of cell lies, and breaks the coupling of a
cell's profile with its surroundings beyond that; the cell's own share of its patch (about 1 / patch size, more for
max / quantile columns it sets) is in both the data and the null.

The model enters through the pairing (its partitions and patch statistics); CCA is invariant to per-column affine maps,
so the patch standardization and the head weight do not change the fit, only the interpretation (5_3 compares the Y
loadings with the head weights).
"""
import os, csv, json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .cca_model._statistics import CCASufficientStatistics, combine_statistics

def assign_graph_folds(ids: Sequence[str], labels: Sequence[int], K: int, seed: int = 0) -> np.ndarray:
    """A fold in [0, K) per graph, stratified by label (each label's graphs shuffled, then dealt round-robin)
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
    """The model's input standardization of the cells' profiles (the first in_channel cell columns)
    """
    return (x - model.input_mean) / model.input_sd

def expression_clusters(model, graphs, ids: Sequence[str], k: int = 15, n_pcs: int = 30, seed: int = 0,
        max_fit_cells: int = 200000) -> Dict[str, np.ndarray]:
    """Label-free cell groups for the null: k-means (MiniBatchKMeans) of the standardized profiles (on n_pcs PCs when
    there are more markers), fit on up to max_fit_cells sampled cells. Returns graph file name -> cluster per cell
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
    """Cell groups for the null from a CSV with columns graph (graph id, the file name without extension), vertex
    (OmicsGraph vertex id) and type or state (4_0_cell_states.py writes state). Returns graph file name -> type code
    per cell (cells without a type, or "unassigned": code -1, each left in place by the permutation)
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
    """A permutation of the cells that moves each cell's profile only among cells of its group (group -1: fixed)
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
    """One graph's cells (X: n x in_channel), its patches over the draws (Y: sum of patches x F) and their pairing
    (patches x cells, weight 1 / len(draws)); perm: the cells' profiles permuted first (the null), same partitions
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
    """Per fold, the combined statistics of its graphs (combine_statistics: within-graph pooled or global); with
    groups and rng, of the permuted data (within_group_permutation per graph; the null)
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
    """Per graph, with the fitted canonical vectors (a: C x in_channel, b: C x F): "u" (cells x C) the cells' X
    variates, "v" (cells x C) the mean Y variate of the patches containing each cell, "rho" (C) the within-graph
    correlation of the paired variates (the pair weights of the fit), "n_cells"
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
    """The number of leading components 5_2 kept (models/scca_selection.json n_kept, at most n_fitted); every fitted one
    with all_components or without the file
    """
    fp = os.path.join(model_dir, 'scca_selection.json')
    if all_components or not os.path.exists(fp): return n_fitted
    with open(fp) as f: return min(int(json.load(f)["n_kept"]), n_fitted)
