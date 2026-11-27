"""Compare per-marker scores across model fits or interpretation methods.

A score vector gives each marker one signed number, positive toward
label 1 where the source is label-oriented. The agreement of two
vectors over their common markers is read three ways: the Spearman
correlation of the signed scores (direction and order), the Spearman
correlation of their magnitudes (which markers matter, in either
direction), and the overlap of the top-k markers by magnitude (the
Jaccard index, with its expectation for two random k-sets of the same
n).

head_marker_scores reduces the head of a patch model to one score per
marker. It sums, over the marker's column blocks (own, hop1, hop2,
...), the head weight per SD of the standardized patch column, and
also sums the absolute values.

selection_overlap tests whether one marker set (for example a model's
top-k markers) is over-represented in another (for example the markers
a sparse method selects), by the one-sided hypergeometric test.
"""
from typing import Dict, Sequence, Tuple
import numpy as np
from scipy.stats import hypergeom, rankdata

def default_top_k(n: int) -> int:
    """Return the default top-k size for n markers.

    The size is 10% of the markers, at least 5 and at most n.
    """
    return int(min(n, max(5, round(0.1 * n))))

def rank_columns(S: np.ndarray) -> np.ndarray:
    """Return the average ranks within each row of S.

    S has shape (n_vectors, n_markers) and must not contain NaN.
    """
    return np.apply_along_axis(rankdata, 1, np.asarray(S, dtype=np.float64))

def spearman_matrix(S: np.ndarray) -> np.ndarray:
    """Return the Spearman correlations between the rows of S.

    S has shape (n_vectors, n_markers) and must not contain NaN. The
    result has shape (n_vectors, n_vectors). A constant row gives NaN.
    """
    R = rank_columns(S)
    R = R - R.mean(1, keepdims=True)
    sd = np.sqrt((R * R).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (R @ R.T) / np.outer(sd, sd)

def top_k_sets(S: np.ndarray, k: int) -> np.ndarray:
    """Mark the k markers of largest absolute score in each row of S.

    Ties are broken by position, earlier markers first.

    Returns:
        Boolean array of shape (n_vectors, n_markers).
    """
    A = np.abs(np.asarray(S, dtype=np.float64))
    idx = np.argsort(-A, axis=1, kind='stable')[:, :k]
    T = np.zeros(A.shape, dtype=bool)
    np.put_along_axis(T, idx, True, axis=1)
    return T

def jaccard_matrix(T: np.ndarray) -> np.ndarray:
    """Return the Jaccard index between the rows of a boolean matrix.

    T has shape (n_vectors, n_markers), and the result has shape
    (n_vectors, n_vectors). Two empty rows give NaN.
    """
    T = T.astype(np.float64)
    inter = T @ T.T
    size = T.sum(1)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(invalid='ignore', divide='ignore'):
        return inter / union

def expected_jaccard(n: int, k: int) -> float:
    """Return the expected Jaccard index of two random k-subsets.

    The subsets are independent and uniformly random among n markers.
    The expectation is exact, summed over the hypergeometric
    distribution of the overlap.
    """
    from scipy.stats import hypergeom
    j = np.arange(max(0, 2 * k - n), k + 1)
    return float(np.sum(hypergeom.pmf(j, n, k, k) * j / (2 * k - j)))

def pair_agreement(a: np.ndarray, b: np.ndarray, k: int) -> Dict[str, float]:
    """Measure the agreement of two score vectors.

    Only the markers where both scores are finite are used.

    Args:
        a: Scores of shape (n_markers,).
        b: Scores of shape (n_markers,), in the same marker order.
        k: Top-k size. It is capped at n.

    Returns:
        A dictionary with n (the number of markers finite in both), k
        (the top-k size used), rho (Spearman correlation of the signed
        scores), rho_abs (Spearman correlation of the magnitudes),
        jaccard (Jaccard index of the two top-k sets by magnitude),
        jaccard_random (its expectation for random sets, see
        expected_jaccard), sign_agreement (the fraction of markers in
        both top-k sets whose signs agree, NaN if there is none) and
        n_shared_top (the number of markers in both top-k sets). With
        n < 3, k and n_shared_top are 0 and the other statistics NaN.
    """
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.asarray(a, dtype=np.float64)[ok], np.asarray(b, dtype=np.float64)[ok]
    n = int(ok.sum())
    if n < 3: return dict(n=n, k=0, rho=np.nan, rho_abs=np.nan, jaccard=np.nan, jaccard_random=np.nan, sign_agreement=np.nan, n_shared_top=0)
    k = min(k, n)
    rho = spearman_matrix(np.stack([a, b]))[0, 1]
    rho_abs = spearman_matrix(np.stack([np.abs(a), np.abs(b)]))[0, 1]
    T = top_k_sets(np.stack([a, b]), k)
    both = T[0] & T[1]
    sign = float(np.mean(np.sign(a[both]) == np.sign(b[both]))) if both.any() else np.nan
    return dict(n=n, k=k, rho=float(rho), rho_abs=float(rho_abs), jaccard=float(jaccard_matrix(T)[0, 1]),
                jaccard_random=expected_jaccard(n, k), sign_agreement=sign, n_shared_top=int(both.sum()))

def split_column(name: str) -> Tuple[str, str]:
    """Split a representation column name into marker and block.

    Column names are "<marker>|<block>". Learned units, named
    "layer<l>|<u>" or "proj<k>|<u>", belong to no single marker.

    Returns:
        (marker, block), or (None, block) for a learned unit, with
        block the part before the bar.
    """
    a, b = str(name).rsplit('|', 1)
    return (None, a) if a.startswith(('layer', 'proj')) else (a, b)

def head_marker_scores(head_weight: Sequence[float], columns: Sequence[str], markers: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce head weights to a signed and an absolute score per marker.

    Args:
        head_weight: One head weight per representation column.
        columns: Column names, "<marker>|<block>" (see split_column).
        markers: Marker names, which set the order of the result.

    Returns:
        Two arrays of shape (n_markers,). The first is the sum of the
        head weights of the marker's columns, signed, with positive
        values toward label 1. The second is the sum of their absolute
        values. Columns of learned units and of markers not in markers
        are left out. A marker without columns gets 0.
    """
    w = np.asarray(head_weight, dtype=np.float64)
    pos = {m: i for i, m in enumerate(markers)}
    signed, mag = np.zeros(len(markers)), np.zeros(len(markers))
    for j, c in enumerate(columns):
        m, _ = split_column(c)
        if m is not None and m in pos:
            signed[pos[m]] += w[j]; mag[pos[m]] += abs(w[j])
    return signed, mag

def summarize(values: np.ndarray) -> Dict[str, float]:
    """Summarize the finite values.

    Returns:
        A dictionary with n, median, q25 and q75 (the 25th and 75th
        percentiles). Without finite values, n is 0 and the others NaN.
    """
    v = np.asarray(values, dtype=np.float64); v = v[np.isfinite(v)]
    if not len(v): return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))

def selection_overlap(top: Sequence[str], selected: Sequence[str], universe: Sequence[str]) -> Dict[str, float]:
    """Test the over-representation of one marker set in another.

    Under the null, the selected set is a random subset of the universe of
    its size. The test is the one-sided hypergeometric test of the overlap
    with the top set.

    Args:
        top: Markers of the first set, such as a model's top-k markers.
        selected: Markers of the second set, such as the markers a sparse
            method selects.
        universe: Every marker that either set could contain. Both sets
            must lie in it.

    Returns:
        A dictionary with N (the universe size), k (the size of top), n
        (the size of selected), overlap, expected (k n / N), ratio
        (overlap / expected) and p, the probability of at least the
        observed overlap.

    Raises:
        ValueError: If a set has markers outside the universe.
    """
    U = set(map(str, universe)); T = set(map(str, top)); S = set(map(str, selected))
    if not T <= U or not S <= U: raise ValueError(f'markers outside the universe: {sorted((T | S) - U)[:5]}')
    N, k, n, x = len(U), len(T), len(S), len(T & S)
    expected = k * n / N if N else np.nan
    return dict(N=N, k=k, n=n, overlap=x, expected=float(expected), ratio=float(x / expected) if expected else np.nan,
                p=float(hypergeom.sf(x - 1, N, k, n)) if N else np.nan)
