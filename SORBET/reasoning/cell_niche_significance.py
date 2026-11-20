"""Score cell-to-patch similarity with inverse-distance weighting (IDWS).

Use cell_niche_idws for cell-level scores, sample_shares to aggregate
weights per graph, and sample_level_test to test contrasts across graphs.

Cell and patch representations from patch_embeddings share columns and
use the patch model's standardization. The embeddings field multiplies
each standardized column by the corresponding head weight. Without
clipping or PCA, this gives a squared Euclidean distance of
sum_j (w_j / sigma_j)^2 * (r_j - r'_j)^2 in terms of the raw columns r,
head weights w, and effective patch standard deviations sigma. Optional
PCA is fit on the supplied cell rows and applied to the patch rows.

Each patch contributes its inverse-distance weight divided by the
number of patches in its graph. For constant anchor values within a
graph, this yields the graph weight W_g(c) = mean_{i in g} d(c, i)^(-p)
for the exponent p. The score is sum_g share_g(c) * u_g, where
share_g(c) = W_g(c) / sum_g W_g(c) and u_g is the anchor value rescaled
from [0, 1] to [-1, 1]. If any eligible patches are at zero distance,
only those patches receive weight. Otherwise p = 0 gives equal weight to
each eligible graph.

The null permutes graph or group anchor values while keeping
representations, distances, and weights fixed. The embedding model is
not refit. If the supplied embeddings were learned using the tested
labels, the null is conditional on that fitted representation.
Overlapping cell niches are dependent, so cell-level results are
descriptive. Graph-level comparisons use graphs as the independent
units and assume one graph per patient for patient-level inference.

Distance arrays are float64 and grow with cells times patches. Use
chunk to limit the number of cell rows held in memory at once.
"""
from typing import Optional, Sequence, Dict, Tuple, Union

import numpy as np
from sklearn.decomposition import PCA

def idws_space(cell_embedding: np.ndarray, patch_embedding: np.ndarray, n_pcs: Optional[int] = None, seed: int = 0
        ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return cell and patch coordinates in the shared IDWS space.

    With n_pcs None or 0, the representations are used as they are.
    Otherwise a PCA with min(n_pcs, n, d) components is fit on the cell
    rows and applied to the patch rows.

    Args:
        cell_embedding: Cell representations of shape (n, d).
        patch_embedding: Patch representations of shape (m, d), with the
            same columns as cell_embedding.
        n_pcs: Number of leading principal components of the cells to
            keep. None or 0 keeps the full space.
        seed: Random state of the randomized PCA solver.

    Returns:
        The cell coordinates of shape (n, k), the patch coordinates of
        shape (m, k), and the explained variance ratios of the k
        components. Without projection, k = d and the ratios are None.
        Coordinates are float64.
    """
    X, P = np.asarray(cell_embedding, dtype=np.float64), np.asarray(patch_embedding, dtype=np.float64)
    if not n_pcs:
        return X, P, None
    pca = PCA(n_components=min(int(n_pcs), *X.shape), svd_solver='randomized', random_state=seed)
    return pca.fit_transform(X), pca.transform(P), pca.explained_variance_ratio_

def euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return Euclidean distances between the rows of A and the rows of B.

    The result has shape (len(A), len(B)). It is computed from squared
    norms and one matrix product, without the (len(A), len(B), d)
    difference array. Negative squared distances from rounding are set
    to zero.
    """
    D = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(D, 0, out=D), out=D)

def _relative_weights(D: np.ndarray, p: float) -> np.ndarray:
    """Return inverse-distance weights relative to each row's nearest anchor.

    The weight is (d_min / d)^p in (0, 1], which is d^(-p) rescaled per
    row by the row's nearest distance. It does not overflow for large p,
    and the row scale cancels because the scores are ratios. A row with
    a zero distance puts all its weight on the anchors at zero distance.
    An infinite distance marks an excluded anchor (a patch of the cell's
    own graph with exclude_own_graph) and gets weight 0 for every p. At
    p = 0, (d_min / inf)^0 would otherwise be 1.

    Args:
        D: Distances of shape (n_rows, n_anchors).
        p: The exponent p.

    Returns:
        Weights of the same shape as D.
    """
    dmin = D.min(1, keepdims=True)
    zero = dmin[:, 0] <= 0
    R = np.empty_like(D)
    R[~zero] = (dmin[~zero] / D[~zero]) ** p
    R[zero] = D[zero] <= 0
    R[np.isinf(D)] = 0
    return R

def cell_niche_idws(cell_embedding: np.ndarray, patch_embedding: np.ndarray, patch_graphs: Sequence[str], patch_values: np.ndarray,
        p: Union[float, Sequence[float]] = 2, n_pcs: Optional[int] = None, n_permutations: int = 1000,
        graph_groups: Optional[Dict[str, str]] = None, seed: int = 0, chunk: Optional[int] = None, perm_batch: int = 100,
        cell_graphs: Optional[Sequence[str]] = None, exclude_own_graph: bool = False
        ) -> Tuple[Dict[float, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    """Compute IDWS for each cell with an optional permutation null.

    Args:
        cell_embedding: Cell representations h of shape (n, d).
        patch_embedding: Patch representations g of shape (m, d), with
            the same columns as cell_embedding.
        patch_graphs: Graph ID of each patch (length m).
        patch_values: One anchor value in [0, 1] per patch. The null
            requires values to be constant within each graph. Varying
            values, such as patch probabilities, yield scores only.
        p: The exponent p of the distance, or a sequence of exponents.
        n_pcs: Number of leading principal components of the cells to
            use (see idws_space). None or 0 uses the full space.
        n_permutations: Number of label permutations for the null. 0
            computes no null.
        graph_groups: Optional mapping from graph ID to permutation group.
            Anchor values must agree within each group for the null.
            Anchor graphs missing from a mapping that covers other
            anchor graphs are reported and act as their own groups.
        seed: Seed of the PCA solver and of the permutations.
        chunk: Number of cell rows per block. None processes all cells
            at once.
        perm_batch: Number of permutations evaluated per matrix product.
        cell_graphs: Graph ID of each cell (length n), named as in
            patch_graphs. Required for exclude_own_graph.
        exclude_own_graph: Give zero weight to patches from the cell's
            graph. For cells belonging to an anchor graph, hold its
            group value fixed and permute the other groups. Cells
            outside the anchor graphs use the unconditional null.

    Returns:
        A result dictionary keyed by p and a metadata dictionary.
        Each result has one score per cell and share of shape (n, G),
        with columns in metadata["graphs"] order. When a null is
        computed, results also contain null_mean, null_sd, z, p_high
        and p_low per cell. Tail probabilities are one-sided add-one
        estimates, (1 + count) / (1 + n_permutations), where p_high
        counts null scores at or above the observed score and p_low
        those at or below it. z is zero when null_sd is at most 1e-9.

        Metadata records the anchor graphs, graph_values (NaN for
        graphs with varying values), n_pcs, explained_variance_ratio,
        p, n_permutations, null, and exclude_own_graph.

    Raises:
        AssertionError: If patch_graphs, patch_values and
            patch_embedding differ in length. If a null is computed
            and anchor values differ within a group, or graph_groups
            contains none of the anchor graphs. If exclude_own_graph
            is set and cell_graphs is missing or not of length n, no
            cell belongs to an anchor graph, or there is only one
            anchor graph.
    """
    ps = [float(p)] if np.isscalar(p) else [float(pi) for pi in p]
    patch_graphs = np.asarray(patch_graphs).astype(str)
    u = 2 * np.asarray(patch_values, dtype=np.float64) - 1
    assert len(u) == len(patch_graphs) == len(patch_embedding), 'one graph and one value per patch'

    graphs, gidx = np.unique(patch_graphs, return_inverse=True)
    G = len(graphs)
    onehot = np.zeros((len(u), G)); onehot[np.arange(len(u)), gidx] = 1
    # Per patch: 1 / the patch count of its graph, so that the graph weight
    # is the mean patch weight.
    inv_n = 1.0 / np.bincount(gidx, minlength=G)[gidx]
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
        # U_null has shape (G, B).
        U_null = np.stack([group_u[rng.permutation(len(group_u))][grp] for _ in range(n_permutations)], 1)
        U_cond = None
        # The null given the cell's own group: its label is fixed and the
        # labels of the other groups are permuted.
        if exclude_own_graph:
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
        # Patches of the cell's own graph get weight 0.
        if own is not None: D[gidx[None, :] == own[rows][:, None]] = np.inf
        for pi in ps:
            # Scaled in place. R has shape (chunk, patches).
            R = _relative_weights(D, pi); R *= inv_n[None, :]
            o = out[pi]
            o["score"][rows] = (R @ u) / R.sum(1)
            share = R @ onehot
            share /= share.sum(1, keepdims=True)
            o["share"][rows] = share
            if null:
                offset, s, ss, hi, lo = (np.zeros(rows.stop - rows.start) for _ in range(5))
                obs = o["score"][rows][:, None]
                # Cells of an anchor graph use the conditional null of their
                # own group (exclude_own_graph). All other cells use the plain
                # null.
                unit = grp[own[rows]] if U_cond is not None else np.full(rows.stop - rows.start, -1)
                unit = np.where(own[rows] >= 0, unit, -1) if U_cond is not None else unit
                for k in np.unique(unit):
                    sel = np.flatnonzero(unit == k); Un = U_null if k < 0 else U_cond[k]
                    # Center on the first null draw to avoid cancellation for
                    # nearly constant nulls.
                    offset[sel] = share[sel] @ Un[:, 0]
                    for b in range(0, n_permutations, perm_batch):
                        Z = share[sel] @ Un[:, b:b + perm_batch]
                        hi[sel] += (Z >= obs[sel] - 1e-12).sum(1); lo[sel] += (Z <= obs[sel] + 1e-12).sum(1)
                        Z -= offset[sel, None]
                        s[sel] += Z.sum(1); ss[sel] += (Z * Z).sum(1)
                mean = s / n_permutations
                o["null_mean"][rows] = mean + offset
                o["null_sd"][rows] = np.sqrt(np.maximum(ss / n_permutations - mean ** 2, 0))
                o["p_high"][rows] = (1 + hi) / (1 + n_permutations)
                o["p_low"][rows] = (1 + lo) / (1 + n_permutations)
        del D
    if null:
        for o in out.values():
            # A null without spread (every permutation gives the same score,
            # e.g. equal weights on every anchor) gets z = 0, not
            # floating-point noise divided by about 0.
            o["z"] = np.where(o["null_sd"] > 1e-9, (o["score"] - o["null_mean"]) / np.maximum(o["null_sd"], 1e-12), 0.0)

    info = {"graphs": graphs, "graph_values": (graph_u + 1) / 2, "n_pcs": np.array(C.shape[1] if n_pcs else 0),
            "explained_variance_ratio": evr if evr is not None else np.zeros(0), "p": np.array(ps),
            "n_permutations": np.array(n_permutations if null else 0), "null": np.array(null), "exclude_own_graph": np.array(bool(exclude_own_graph))}
    return out, info

def sample_shares(share: np.ndarray, cell_graphs: Sequence[str], anchor_graphs: Sequence[str], mask: Optional[np.ndarray] = None,
        min_cells: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate selected cell share rows for each anchor graph.

    Rows and columns of the returned means follow anchor_graphs order
    when share has a column for each anchor in that order. Cells from
    unknown graphs and cells excluded by mask are omitted. Also return
    cell counts and a mask for counts at least min_cells. Graphs with
    no retained cells have an all-zero mean row.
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
    """Return the AUROC of each column of x against the same column of y.

    x and y have shape (S, B), and y holds 0 / 1 labels. The AUROC is the
    Mann-Whitney statistic on average ranks. A column lacking either
    class gives NaN.
    """
    from scipy.stats import rankdata
    r = rankdata(x, axis=0)
    n1 = y.sum(0); n0 = y.shape[0] - n1
    return ((r * y).sum(0) - n1 * (n1 + 1) / 2) / np.where(n1 * n0 > 0, n1 * n0, np.nan)

def sample_level_test(M: np.ndarray, has: np.ndarray, anchor_u: np.ndarray, exclude_own_graph: bool, n_permutations: int = 10000,
        seed: int = 0, reference: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Test graph-level excess similarity between negative and positive labels.

    M has shape (n_graphs, n_graphs), with rows and columns aligned to
    anchor_u. Each row holds mean cell shares for one graph. The excess
    is M_s @ anchor_u minus the mean anchor value, omitting the graph's
    own value when exclude_own_graph is enabled. With reference, use the
    within-graph contrast (M_s - reference_s) @ anchor_u.

    The AUROC ranks excess values among graphs selected by has. An
    upper-tail permutation test shuffles anchor values across all
    graphs, then recomputes excess and labels on the same selected
    rows. M, has, and any reference stay fixed.

    Returns:
        Per-graph excess, observed auroc, permutation p, counts n_1 and
        n_0 among selected graphs, and n_valid. AUROC is NaN when the
        selected rows lack either class, and p is then NaN as well. A
        permutation that leaves the selected rows with one class has
        no AUROC and is left out: p is (1 + hits) / (1 + n_valid),
        where n_valid is the number of permutations with both classes
        among the selected rows.
    """
    u = np.asarray(anchor_u, dtype=np.float64); G = len(u)
    def excess(U): # U: G x B label columns
        if reference is not None: return np.round((M - reference) @ U, 12)
        E = (U.sum(0, keepdims=True) - U) / (G - 1) if exclude_own_graph else U.mean(0, keepdims=True)
        # Rounding keeps exact ties as ties despite floating-point noise.
        return np.round(M @ U - E, 12)
    e = excess(u[:, None])[:, 0]
    y = (u > 0).astype(float)
    auroc = float(_auroc_columns(e[has][:, None], y[has][:, None])[0])
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    for b in range(0, n_permutations, 1000):
        k = min(1000, n_permutations - b)
        U = np.stack([u[rng.permutation(G)] for _ in range(k)], 1)
        a = _auroc_columns(excess(U)[has], (U[has] > 0).astype(float))
        valid = ~np.isnan(a)
        hits += int(np.sum(a[valid] >= auroc - 1e-12)); done += int(valid.sum())
    p = (1 + hits) / (1 + done) if np.isfinite(auroc) else np.nan
    return {"excess": e, "auroc": auroc, "p": p, "n_1": int(((y == 1) & has).sum()), "n_0": int(((y == 0) & has).sum()), "n_valid": done}
