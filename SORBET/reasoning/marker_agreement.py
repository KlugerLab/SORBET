"""Agreement between per-marker scores, shared by the interpretation stability (3_5_attribution_stability.py) and
cross-method concordance (5_5_marker_concordance.py) analyses.

A score vector gives each marker one signed number (positive: toward label 1 where the source is label-oriented). The
agreement of two vectors over their common markers is read three ways: Spearman correlation of the signed scores
(direction and order), Spearman correlation of their magnitudes (which markers matter, either direction), and the
overlap of the top-k markers by magnitude (Jaccard index, with its expectation for two random k-sets of the same n).
head_marker_scores reduces a patch model's head to one score per marker: the sum over the marker's column blocks (own,
hop1, hop2, ...) of the head weight per SD of the standardized patch column, and the sum of their absolute values.
"""
from typing import Dict, Sequence, Tuple
import numpy as np
from scipy.stats import rankdata

def default_top_k(n: int) -> int:
    """Top-k size used when none is given: 10% of the markers, at least 5 (and at most n)
    """
    return int(min(n, max(5, round(0.1 * n))))

def rank_columns(S: np.ndarray) -> np.ndarray:
    """Average ranks of each row of S (vectors x markers), NaN-free input
    """
    return np.apply_along_axis(rankdata, 1, np.asarray(S, dtype=np.float64))

def spearman_matrix(S: np.ndarray) -> np.ndarray:
    """Spearman correlations between the rows of S (vectors x markers; no NaN)
    """
    R = rank_columns(S)
    R = R - R.mean(1, keepdims=True)
    sd = np.sqrt((R * R).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (R @ R.T) / np.outer(sd, sd)

def top_k_sets(S: np.ndarray, k: int) -> np.ndarray:
    """Boolean (vectors x markers): each row's k markers of largest |score| (ties broken by position)
    """
    A = np.abs(np.asarray(S, dtype=np.float64))
    idx = np.argsort(-A, axis=1, kind='stable')[:, :k]
    T = np.zeros(A.shape, dtype=bool)
    np.put_along_axis(T, idx, True, axis=1)
    return T

def jaccard_matrix(T: np.ndarray) -> np.ndarray:
    """Jaccard index between the rows of a boolean matrix (vectors x markers)
    """
    T = T.astype(np.float64)
    inter = T @ T.T
    size = T.sum(1)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(invalid='ignore', divide='ignore'):
        return inter / union

def expected_jaccard(n: int, k: int) -> float:
    """Expected Jaccard index of two independent uniformly random k-subsets of n markers (exact, over the overlap's
    hypergeometric distribution)
    """
    from scipy.stats import hypergeom
    j = np.arange(max(0, 2 * k - n), k + 1)
    return float(np.sum(hypergeom.pmf(j, n, k, k) * j / (2 * k - j)))

def pair_agreement(a: np.ndarray, b: np.ndarray, k: int) -> Dict[str, float]:
    """Agreement of two score vectors over the markers where both are finite: n, rho (signed), rho_abs (magnitudes),
    jaccard of the top-k by magnitude (k capped at n), its random expectation, and sign agreement over the markers in
    both top-k sets (NaN if none)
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
    """(marker, block) of a representation column "<marker>|<block>"; learned units ("layer<l>|<u>", "proj<k>|<u>")
    give (None, block): they belong to no single marker
    """
    a, b = str(name).rsplit('|', 1)
    return (None, a) if a.startswith(('layer', 'proj')) else (a, b)

def head_marker_scores(head_weight: Sequence[float], columns: Sequence[str], markers: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Per marker (in the order of markers): the sum of its columns' head weights (signed; positive toward label 1) and
    the sum of their absolute values. Columns of learned units are left out; a marker without columns gets 0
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
    """n, median, 25th and 75th percentiles of the finite values
    """
    v = np.asarray(values, dtype=np.float64); v = v[np.isfinite(v)]
    if not len(v): return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))
