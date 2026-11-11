"""Inverse-distance weighted score (IDWS) of each cell against the model's patches.

Representations (patch_embeddings.compute_patch_model_embeddings, the cell / patch files of 2_2): a cell's
representation u is its input to the patches, h_i (SGCSorbet: [x | Sx | S^2 x]); a patch's representation u' pools
the h_i of its cells through the model's statistics and mixture. Both pass through the patch standardization (times the
head weight for the "embeddings" key), so the cells (one-cell patches) and patches live in one space and the score
compares the patches with their inputs. (2_2 --niche_hops k > 0: u is the cell's k-hop niche pooled as a patch.)
Distances are in the full representation space by default; optionally on the leading n_pcs principal components of the
cells (one PCA, fit on the cells and applied to the patches).

The space: per column j, a row is e_j = w_j * (r_j - mu_j) / sigma_j ("embeddings"; "standardized" without w_j), where
r is h_i for a cell and the mixed statistics of its cells for a patch, mu / sigma the patch BatchNorm running
statistics and w the head weight (rows clipped at head_clip before w). The euclidean distance is then
    d^2 = sum_j (w_j / sigma_j)^2 (r_j - r'_j)^2
a diagonal metric weighting each column by how strongly the head uses it (sign-free; w_j = 0 columns drop out).

The score of cell c_j over the anchor graphs G (their patches g_i, n_G of them), for a distance exponent p:
    IDWS_p(c_j) = sum_G W_G(c_j) u_G / sum_G W_G(c_j),    W_G(c_j) = (1 / n_G) sum_{i in G} d(g_i, c_j)^{-p}  (euclidean d)
each graph weighted by the mean of its patches' weights, so every sample counts once whatever its number of patches;
u_G = 2 v - 1 for the graph's anchor value v in [0, 1] (its label, u = -1 / 1). With anchor values varying within a
graph (predicted probabilities), u_G is the weighted mean of its patches' values: each patch weight d^{-p} / n_G. Large p:
the nearest patches dominate; p -> 0: the mean over the anchor graphs (the graph base rate).
All patches are anchors, including those of the cell's own graph (default here; 3_1 excludes it by default). With
exclude_own_graph (and cell_graphs), a cell's own graph's patches get no weight: the score asks which other samples'
tissue the cell resembles; the null then holds the cell's own label fixed and permutes the others' (excluding a graph
of the cell's own label shifts the remaining anchors' label mix against it: at low p, where the weights are nearly
uniform, that leave-one-out shift alone ranks the cells against their labels, AUROC 0.04-0.09). With cell
rows that pool a niche (2_2 --niche_hops 2), a cell's niche overlaps the patches containing it, so its nearest patches
are mostly its own graph's and, at large p, the score's sign follows the cell's own label (scripts/REPRODUCE.md, Notes,
IDWS).

With label anchors, u is constant within a graph, so the score is share(c_j) . u_graph, where share(c_j)[g] is the
fraction of c_j's total weight on graph g, W_g / sum_G W_G (saved: an n x G matrix). The null keeps the shares and permutes
the graph labels (or the labels of groups of graphs, e.g. the ROIs of one patient): it asks whether a cell's score is
larger than expected if the labels were unrelated to where the patches lie in the embedding. Per cell: the null mean
and sd (the null mean is the label base rate seen by that cell, not 0), z = (score - null mean) / null sd, and the
one-sided permutation p-values p_high = P(null >= score), p_low = P(null <= score) (add-one estimates). Cells (and
their overlapping niches) are not independent: compare the per-cell values descriptively, and test across graphs /
patients.

Memory: the cell x patch distances are float64, roughly 3 * 8 * n_cells * n_patches bytes at peak without chunking (e.g.
150k cells x 23k patches: ~85 GB). Pass chunk (cells per block; 3_1 default 2000) to bound it; the scores do not depend
on it. Time grows with n_cells * n_patches * columns (CosMx, 65k cells x 23k patches x 2,880 columns, 7 p, 1000
permutations: ~10 minutes on a laptop CPU; --n_pcs reduces it).
"""
from typing import Optional, Sequence, Dict, Tuple, Union

import numpy as np
from sklearn.decomposition import PCA

def idws_space(cell_embedding: np.ndarray, patch_embedding: np.ndarray, n_pcs: Optional[int] = None, seed: int = 0
        ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """The shared space: the representations as they are (n_pcs None / 0), or the leading n_pcs principal components of
    the cells, applied to the patches

    Returns:
        The cell and patch coordinates, and the PCs' explained variance ratios (None without projection)
    """
    X, P = np.asarray(cell_embedding, dtype=np.float64), np.asarray(patch_embedding, dtype=np.float64)
    if not n_pcs:
        return X, P, None
    pca = PCA(n_components=min(int(n_pcs), *X.shape), svd_solver='randomized', random_state=seed)
    return pca.fit_transform(X), pca.transform(P), pca.explained_variance_ratio_

def euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(len(A) x len(B)) euclidean distances without the (len(A) x len(B) x d) difference array
    """
    D = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(D, 0, out=D), out=D)

def _relative_weights(D: np.ndarray, p: float) -> np.ndarray:
    """d^{-p} rescaled per row by the row's nearest distance, (d_min / d)^p in (0, 1] (no overflow for large p; the
    scores are ratios, so the row scale cancels). A row with a zero distance puts all its weight on those anchors
    """
    dmin = D.min(1, keepdims=True)
    zero = dmin[:, 0] <= 0
    R = np.empty_like(D)
    R[~zero] = (dmin[~zero] / D[~zero]) ** p
    R[zero] = D[zero] <= 0
    return R

def cell_niche_idws(cell_embedding: np.ndarray, patch_embedding: np.ndarray, patch_graphs: Sequence[str], patch_values: np.ndarray,
        p: Union[float, Sequence[float]] = 2, n_pcs: Optional[int] = None, n_permutations: int = 1000,
        graph_groups: Optional[Dict[str, str]] = None, seed: int = 0, chunk: Optional[int] = None, perm_batch: int = 100,
        cell_graphs: Optional[Sequence[str]] = None, exclude_own_graph: bool = False
        ) -> Tuple[Dict[float, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    """IDWS of each cell for each p, with the label-permutation null (see the module docstring): each anchor graph
    weighted by the mean of its patches' weights d^{-p}; shares and null use the same graph weights

    Args:
        cell_embedding: (n x d) cell representations u
        patch_embedding: (m x d) patch representations u' (same columns)
        patch_graphs: length m, the graph of each patch
        patch_values: length m anchor values in [0, 1]: graph labels (the null requires them constant within a graph)
            or predicted probabilities (scores only)
        p: one or several distance exponents
        n_pcs: None / 0 (default): the full representation space; k > 0: the leading k PCs of the cells
        n_permutations: label permutations of the null (0: none)
        graph_groups: graph -> group; the null permutes the labels of the groups (one label per group) instead of the
            graphs (default: each graph its own group)
        seed: of the PCA and the permutations
        chunk: cells per block (None: all at once)
        perm_batch: permutations evaluated per matrix product
        cell_graphs: length n, the graph of each cell (named as patch_graphs; needed for exclude_own_graph)
        exclude_own_graph: a cell's own graph's patches get no weight (default False: every patch is an anchor); its
            null is conditional on the cell's own group label (that label fixed, the other groups' permuted): the
            remaining anchors lack one graph of the cell's own label, so an unconditional null would read that
            leave-one-out shift as signal

    Returns:
        Per p, a dictionary with "score" (n), "share" (n x G, float32; columns in info["graphs"] order) and, with the
        null, "null_mean", "null_sd", "z", "p_high", "p_low" (n each); and info: "graphs" (the G anchor graphs),
        "graph_values" (their label, NaN if not constant), "n_pcs", "explained_variance_ratio", "p",
        "n_permutations", "null" (whether the null was computed)
    """
    ps = [float(p)] if np.isscalar(p) else [float(pi) for pi in p]
    patch_graphs = np.asarray(patch_graphs).astype(str)
    u = 2 * np.asarray(patch_values, dtype=np.float64) - 1
    assert len(u) == len(patch_graphs) == len(patch_embedding), 'one graph and one value per patch'

    graphs, gidx = np.unique(patch_graphs, return_inverse=True)
    G = len(graphs)
    onehot = np.zeros((len(u), G)); onehot[np.arange(len(u)), gidx] = 1
    inv_n = 1.0 / np.bincount(gidx, minlength=G)[gidx] # per patch: 1 / its graph's patch count (graph weight = mean patch weight)
    gmin, gmax = np.full(G, np.inf), np.full(G, -np.inf)
    np.minimum.at(gmin, gidx, u); np.maximum.at(gmax, gidx, u)
    constant = np.allclose(gmin, gmax)
    graph_u = np.where(np.isclose(gmin, gmax), gmin, np.nan)

    null = constant and n_permutations > 0
    if n_permutations > 0 and not constant:
        print('cell_niche_idws: anchor values vary within graphs (probabilities); no label-permutation null')
    if null:
        if graph_groups:
            from .niches import check_groups
            check_groups(sorted(set(map(str, graphs))), graph_groups, 'graph_groups')
        groups = np.array([graph_groups.get(g, g) for g in graphs] if graph_groups else graphs).astype(str)
        ugroups, grp = np.unique(groups, return_inverse=True)
        group_u = np.array([graph_u[grp == k][0] for k in range(len(ugroups))])
        mixed = [ugroups[k] for k in range(len(ugroups)) if not np.allclose(graph_u[grp == k], group_u[k])]
        assert not mixed, f'graph labels differ within groups {mixed[:5]}'
        rng = np.random.default_rng(seed)
        U_null = np.stack([group_u[rng.permutation(len(group_u))][grp] for _ in range(n_permutations)], 1) # G x B
        U_cond = None
        if exclude_own_graph: # the null given the cell's own group: its label fixed, the other groups' labels permuted
            U_cond = []
            for k in range(len(group_u)):
                other = np.flatnonzero(np.arange(len(group_u)) != k)
                Uk = np.empty((G, n_permutations))
                for b in range(n_permutations):
                    lab = group_u.copy(); lab[other] = group_u[other][rng.permutation(len(other))]; Uk[:, b] = lab[grp]
                U_cond.append(Uk)

    C, P, evr = idws_space(cell_embedding, patch_embedding, n_pcs, seed)
    n = C.shape[0]
    own = None
    if exclude_own_graph:
        assert cell_graphs is not None and len(cell_graphs) == n, 'exclude_own_graph: needs cell_graphs (one per cell)'
        index = {g: i for i, g in enumerate(graphs)}
        own = np.array([index.get(str(g), -1) for g in cell_graphs])
        assert (own >= 0).any(), 'exclude_own_graph: no cell graph is an anchor graph (other graph names?)'
        assert G > 1, 'exclude_own_graph: needs anchors of more than one graph'
    keys = ["score", "share"] + (["null_mean", "null_sd", "p_high", "p_low"] if null else [])
    out = {pi: {k: (np.zeros((n, G), dtype=np.float32) if k == "share" else np.zeros(n)) for k in keys} for pi in ps}

    step = n if not chunk else int(chunk)
    for a in range(0, n, step):
        rows = slice(a, min(a + step, n))
        D = euclidean_distances(C[rows], P)
        if own is not None: D[gidx[None, :] == own[rows][:, None]] = np.inf # the own graph's patches: weight 0
        for pi in ps:
            R = _relative_weights(D, pi); R *= inv_n[None, :] # in place (R is chunk x patches)
            o = out[pi]
            o["score"][rows] = (R @ u) / R.sum(1)
            share = R @ onehot
            share /= share.sum(1, keepdims=True)
            o["share"][rows] = share
            if null:
                s, ss, hi, lo = (np.zeros(rows.stop - rows.start) for _ in range(4))
                obs = o["score"][rows][:, None]
                # per own group (exclude_own_graph): its conditional null; otherwise (or cells of no anchor graph) the plain one
                unit = grp[own[rows]] if U_cond is not None else np.full(rows.stop - rows.start, -1)
                unit = np.where(own[rows] >= 0, unit, -1) if U_cond is not None else unit
                for k in np.unique(unit):
                    sel = np.flatnonzero(unit == k); Un = U_null if k < 0 else U_cond[k]
                    for b in range(0, n_permutations, perm_batch):
                        Z = share[sel] @ Un[:, b:b + perm_batch]
                        s[sel] += Z.sum(1); ss[sel] += (Z * Z).sum(1)
                        hi[sel] += (Z >= obs[sel] - 1e-12).sum(1); lo[sel] += (Z <= obs[sel] + 1e-12).sum(1)
                mean = s / n_permutations
                o["null_mean"][rows] = mean
                o["null_sd"][rows] = np.sqrt(np.maximum(ss / n_permutations - mean ** 2, 0))
                o["p_high"][rows] = (1 + hi) / (1 + n_permutations)
                o["p_low"][rows] = (1 + lo) / (1 + n_permutations)
        del D
    if null:
        for o in out.values():
            # a null without spread (every permutation gives the same score, e.g. equal weights on every anchor): z 0,
            # not floating-point noise divided by ~0
            o["z"] = np.where(o["null_sd"] > 1e-9, (o["score"] - o["null_mean"]) / np.maximum(o["null_sd"], 1e-12), 0.0)

    info = {"graphs": graphs, "graph_values": (graph_u + 1) / 2, "n_pcs": np.array(C.shape[1] if n_pcs else 0),
            "explained_variance_ratio": evr if evr is not None else np.zeros(0), "p": np.array(ps),
            "n_permutations": np.array(n_permutations if null else 0), "null": np.array(null), "exclude_own_graph": np.array(bool(exclude_own_graph))}
    return out, info

def sample_shares(share: np.ndarray, cell_graphs: Sequence[str], anchor_graphs: Sequence[str], mask: Optional[np.ndarray] = None,
        min_cells: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per anchor graph (sample): the mean share row (over G anchor graphs) of its cells (those in mask); returns (S x G
    means, the cells counted per sample, whether a sample has at least min_cells)
    """
    anchor_graphs = [str(a) for a in anchor_graphs]
    index = {a: i for i, a in enumerate(anchor_graphs)}
    cg = np.array([index.get(str(g), -1) for g in cell_graphs])
    keep = (cg >= 0) & (np.ones(len(cg), bool) if mask is None else np.asarray(mask, bool))
    G = len(anchor_graphs)
    M = np.zeros((G, share.shape[1])); n = np.bincount(cg[keep], minlength=G)
    np.add.at(M, cg[keep], share[keep].astype(np.float64))
    M /= np.maximum(n, 1)[:, None]
    return M, n, n >= min_cells

def _auroc_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC of each column of x (S x B) against the 0 / 1 labels of the same column of y (Mann-Whitney, average ranks)
    """
    from scipy.stats import rankdata
    r = rankdata(x, axis=0)
    n1 = y.sum(0); n0 = y.shape[0] - n1
    return ((r * y).sum(0) - n1 * (n1 + 1) / 2) / np.where(n1 * n0 > 0, n1 * n0, np.nan)

def sample_level_test(M: np.ndarray, has: np.ndarray, anchor_u: np.ndarray, exclude_own_graph: bool, n_permutations: int = 10000,
        seed: int = 0, reference: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Whether samples of label 1 resemble the other label-1 samples more than the label mix predicts, across samples:
    per sample s (rows of M: its cells' mean shares, sample_shares) the excess e_s = M_s . u - E[score | its label]
    (E: with exclude_own_graph the mean label of the other samples, (sum u - u_s) / (G - 1); otherwise the mean
    label); the AUROC of e against the sample labels (samples with has), and its one-sided permutation p: the graph
    labels permuted, e and the labels recomputed (the shares fixed), so the dependence between the samples' scores (they
    share the anchors) is in the null. Units: the anchor graphs (graphs = patients here)

    reference (S x G, e.g. the mean shares of the sample's other cells): the relative contrast e_s = (M_s - R_s) . u
    instead, a within-sample comparison (the expectation given the label cancels): AUROC > 0.5 when, in both labels,
    these cells resemble same-label samples more than the sample's other cells do
    """
    u = np.asarray(anchor_u, dtype=np.float64); G = len(u)
    def excess(U): # U: G x B label columns
        if reference is not None: return np.round((M - reference) @ U, 12)
        E = (U.sum(0, keepdims=True) - U) / (G - 1) if exclude_own_graph else U.mean(0, keepdims=True)
        return np.round(M @ U - E, 12) # exact ties stay ties (floating-point noise)
    e = excess(u[:, None])[:, 0]
    y = (u > 0).astype(float)
    auroc = float(_auroc_columns(e[has][:, None], y[has][:, None])[0])
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    for b in range(0, n_permutations, 1000):
        k = min(1000, n_permutations - b)
        U = np.stack([u[rng.permutation(G)] for _ in range(k)], 1)
        a = _auroc_columns(excess(U)[has], (U[has] > 0).astype(float))
        hits += int(np.sum(a >= auroc - 1e-12)); done += k
    return {"excess": e, "auroc": auroc, "p": (1 + hits) / (1 + done), "n_1": int(((y == 1) & has).sum()), "n_0": int(((y == 0) & has).sum())}
