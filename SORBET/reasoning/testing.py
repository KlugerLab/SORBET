"""Compute unit-level statistics and permutation tests for niche analysis.

A unit is the statistical unit of a test: a graph or a group of graphs
(e.g. a patient). Use one row per independent unit. For moderated_t
and permanova_two_group, pass a label matrix with units on rows and
observed or permuted assignments on columns. permutation_matrix
constructs this layout with the observed labels in column 0. These
statistics use fixed input features across the label columns.

Use omnibus_p for permutation tail probabilities, benjamini_bogomolov
for selected-family adjustment, and gsea_permutation for enrichment
scores from observed and permuted marker rankings.

moderated_t follows limma (Smyth 2004; Law et al. 2014 for limma-trend
on log counts per million). Per marker, the residual variance s^2 of a
two-group model, on d = n - 2 degrees of freedom, is shrunk towards a
prior s0^2 on d0 degrees of freedom. fit_f_dist estimates the prior
from all markers by the moments of log s^2. The shrunk variance is
s~^2 = (d0 s0^2 + d s^2) / (d0 + d), and the statistic
t = (mean_1 - mean_0) / (s~ * sqrt(1/n1 + 1/n0)) has d0 + d degrees of
freedom, capped at d times the number of markers as in limma. With trend, the prior s0^2 follows the marker's mean value
through a natural spline, as in limma-trend, which suits count data
whose variance falls with abundance.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import digamma, polygamma
from scipy.stats import t as t_dist

from .enrichment import bh, enrichment_scores

def permutation_matrix(y: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Return observed labels followed by unrestricted permutations.

    The result has shape (n_units, 1 + n_perm). Column 0 contains y in
    unit order. Each later column shuffles labels across all units,
    preserving class counts. Use a caller-supplied label matrix for
    blocked or otherwise restricted permutations.
    """
    y = np.asarray(y).astype(np.float64)
    return np.stack([y] + [y[rng.permutation(len(y))] for _ in range(n_perm)], 1)

def trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """Return y such that trigamma(y) = x, elementwise.

    Uses Newton's method as limma's trigammaInverse, for at most 50
    iterations. Values of x above 1e7 return 1 / sqrt(x) and values
    below 1e-6 return 1 / x without iteration.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.where(x > 1e7, 1 / np.sqrt(np.maximum(x, 1e-300)), np.where(x < 1e-6, 1 / np.maximum(x, 1e-300), 0.5 + 1 / np.maximum(x, 1e-300)))
    mid = (x >= 1e-6) & (x <= 1e7)
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1 - tri / x) / polygamma(2, y)
        y = np.where(mid, y + dif, y)
        if not mid.any() or np.max(np.where(mid, -dif / y, 0)) < 1e-8: break
    return y

def natural_spline_basis(x: np.ndarray, df: int) -> np.ndarray:
    """Return a natural cubic spline basis with an intercept.

    The knots are df evenly spaced quantiles of x: boundary knots at the
    range and df - 2 interior knots. The basis spans the same space as
    R's splines::ns(x, df, intercept = TRUE) (Hastie et al., The Elements
    of Statistical Learning, eq. 5.4-5.5).

    Args:
        x: Values of length n.
        df: Number of basis columns, at least 2.

    Returns:
        The basis of shape (n, df). Column 0 is the constant and column
        1 is x.
    """
    x = np.asarray(x, dtype=np.float64)
    knots = np.quantile(x, np.linspace(0, 1, df))
    K = len(knots)
    dk = lambda k: (np.maximum(x - knots[k], 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3) / max(knots[-1] - knots[k], 1e-12)
    return np.stack([np.ones_like(x), x] + [dk(k) - dk(K - 2) for k in range(K - 2)], 1)

def fit_f_dist(s2: np.ndarray, d: float, covariate: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate the prior variance and prior degrees of freedom.

    Follows limma's fitFDist, by the moments of log s^2. Each row of s2
    is fit separately. Before the logarithm, variances are raised to a
    floor of 1e-5 times the row median (1e-5 when the median is zero),
    so zero variances stay finite.

    Args:
        s2: Residual variances of shape (B, G), with one fit per row
            and one marker per column. A 1-D array is one row.
        d: Residual degrees of freedom of the variances.
        covariate: Optional covariate of length G, such as the markers'
            mean value. With it, log s0^2 is a function of the covariate
            as in limma-trend: a constant, a line or a natural spline
            with 1 to 4 basis columns, chosen by the number of markers
            as in limma and capped at the number of distinct covariate
            values.

    Returns:
        s0^2 of shape (B, G) and d0 of shape (B,). d0 is inf for a row
        whose variances vary no more than expected by chance. For such a
        row s0^2 is the common variance: the row mean of s2 without a
        covariate, or the fitted trend with one.
    """
    s2 = np.atleast_2d(np.asarray(s2, dtype=np.float64))
    B, G = s2.shape
    med = np.median(s2, 1, keepdims=True)
    # As limma: variances are floored so that the logarithm stays finite.
    floor = 1e-5 * np.where(med > 0, med, 1.0)
    z = np.log(np.maximum(s2, floor))
    e = z - digamma(d / 2) + np.log(d / 2)
    if covariate is not None:
        a = np.asarray(covariate, dtype=np.float64)
        sdf = 1 + (G >= 3) + (G >= 6) + (G >= 30) # limma's splinedf
        sdf = min(sdf, len(np.unique(a)))
        X = natural_spline_basis(a, sdf) if sdf > 2 else np.vander(a, sdf, increasing=True)
        coef, *_ = np.linalg.lstsq(X, e.T, rcond=None)
        emean = (X @ coef).T
        # As limma: the rank of the basis (tied covariate values can make it
        # smaller than the number of columns).
        k = int(np.linalg.matrix_rank(X))
    else:
        emean = np.repeat(e.mean(1, keepdims=True), G, 1); k = 1
    evar = ((e - emean) ** 2).sum(1) / max(G - k, 1) - polygamma(1, d / 2)
    d0 = np.full(B, np.inf)
    ok = evar > 0
    d0[ok] = 2 * trigamma_inverse(evar[ok])
    # As limma when d0 is inf.
    s02 = np.exp(emean) if covariate is not None else np.repeat(s2.mean(1, keepdims=True), G, 1)
    fin = np.isfinite(d0)
    s02[fin] = np.exp(emean[fin] + digamma(d0[fin, None] / 2) - np.log(d0[fin, None] / 2))
    return s02, d0

def moderated_t(P: np.ndarray, Y: np.ndarray, trend: bool = False) -> Dict[str, np.ndarray]:
    """Compute moderated t statistics for label 1 versus label 0.

    Args:
        P: Fixed measurements of shape (n_units, n_markers).
        Y: Binary assignments of shape (n_units, n_assignments), with
            rows in the same unit order as P. At least three units are
            required.
        trend: Fit the variance prior as a function of marker abundance
            over the supplied units.

    Returns:
        t, p, and difference have shape (n_assignments, n_markers).
        p contains two-sided model-based p-values from a t distribution
        on df degrees of freedom. df is the residual plus the prior
        degrees of freedom, d + d0, capped at the residual degrees of
        freedom pooled over markers, d * n_markers, as in limma. It is
        therefore finite when d0 is infinite. difference is the
        mean for label 1 minus the mean for label 0. Variance priors
        are fit separately for each assignment. s02 holds prior
        variances of the same shape, and df and d0 have one value per
        assignment. An assignment missing a class has NaN for t, p,
        and difference. Constant markers have t = 0 and p = NaN for
        assignments containing both classes.

    Raises:
        AssertionError: If Y and P differ in their number of rows or
            there are fewer than three units.
    """
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    n = P.shape[0]; assert Y.shape[0] == n and n > 2, 'moderated_t: one label row per unit, at least 3 units'
    n1 = Y.sum(0); n0 = n - n1
    bad = (n1 < 1) | (n0 < 1)
    n1, n0 = np.maximum(n1, 1), np.maximum(n0, 1)
    S = P.sum(0); S1 = Y.T @ P
    m1 = S1 / n1[:, None]; m0 = (S[None, :] - S1) / n0[:, None]
    ss = (P * P).sum(0)[None, :] - n1[:, None] * m1 ** 2 - n0[:, None] * m0 ** 2
    d = n - 2
    s2 = np.maximum(ss, 0) / d
    s02, d0 = fit_f_dist(s2, d, P.mean(0) if trend else None)
    post = np.where(np.isfinite(d0)[:, None], (np.where(np.isfinite(d0), d0, 0)[:, None] * s02 + d * s2)
                    / (np.where(np.isfinite(d0), d0, 0)[:, None] + d), s02)
    diff = m1 - m0
    t = diff / np.sqrt(np.maximum(post, 1e-300) * (1 / n1 + 1 / n0)[:, None])
    # As limma: the prior cannot add more than the pooled residual df.
    df = np.minimum(d + d0, d * P.shape[1])
    p = 2 * t_dist.sf(np.abs(t), df[:, None])
    const = np.ptp(P, 0) == 0 # a constant marker: no test
    t[:, const] = 0.0; p[:, const] = np.nan
    t[bad] = np.nan; p[bad] = np.nan; diff[bad] = np.nan
    return {"t": t, "p": p, "difference": diff, "df": df, "d0": d0, "s02": s02}

def filter_by_expression(counts: np.ndarray, min_units: int, min_count: float = 10, min_total: float = 15) -> np.ndarray:
    """Return the markers to keep for count pseudobulks.

    Uses the count thresholds of edgeR's filterByExpr. A marker is kept
    when its counts per million are at least min_count / (the median
    library size in millions) in at least min_units units, and its total
    count over all units is at least min_total.

    The number of units is applied as given. edgeR lowers it for groups of
    more than 10 samples (to 10 + 0.7 * (n - 10)); this function does not,
    so with min_units set to the size of the smaller group it is stricter
    than filterByExpr above 10 units per group and equal to it otherwise.

    Args:
        counts: Counts of shape (n_units, n_markers).
        min_units: Number of units that must reach the cutoff.
        min_count: Count cutoff at the median library size.
        min_total: Minimum total count of a marker.

    Returns:
        Boolean mask of shape (n_markers,).
    """
    lib = np.maximum(counts.sum(1), 1)
    cpm = counts / lib[:, None] * 1e6
    cut = min_count / (np.median(lib) / 1e6)
    return ((cpm >= cut).sum(0) >= min_units) & (counts.sum(0) >= min_total)

def log_cpm(counts: np.ndarray) -> np.ndarray:
    """Return log2 counts per million with voom's offsets.

    The value is log2((count + 0.5) / (library + 1) * 1e6), where library
    is the total count of the unit. counts has shape (n_units, n_markers),
    and the result has the same shape.
    """
    lib = counts.sum(1, keepdims=True)
    return np.log2((counts + 0.5) / (lib + 1) * 1e6)

def omnibus_p(stat: np.ndarray) -> np.ndarray:
    """Rank each statistic against all finite entries, counting ties.

    Supply the observed statistic first, followed by permutation
    statistics. The first result is the add-one upper-tail p-value
    using valid draws. Later entries treat each permutation statistic
    as observed against the same reference set. Nonfinite entries
    receive NaN and are omitted from the denominator.
    """
    stat = np.asarray(stat, dtype=np.float64)
    s = np.sort(stat[np.isfinite(stat)])
    out = (len(s) - np.searchsorted(s, stat - 1e-12, side='left')) / max(len(s), 1)
    return np.where(np.isfinite(stat), out, np.nan)

def permanova_two_group(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return a two-group PERMANOVA pseudo-F per label assignment.

    Rows in X and Y must align by independent unit. X contains features,
    such as Hellinger-transformed compositions, and Y contains binary
    label columns. For more than two units, the Euclidean pseudo-F
    (Anderson 2001) is SS_between / (SS_within / (n_units - 2)).
    A label column with a missing class produces NaN.
    """
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]; n1 = Y.sum(0); n0 = n - n1
    S = X.sum(0); S1 = Y.T @ X
    m1 = S1 / n1[:, None]; m0 = (S[None, :] - S1) / n0[:, None]
    ssb = (n1 * n0 / n) * ((m1 - m0) ** 2).sum(1)
    sst = ((X - X.mean(0)) ** 2).sum()
    return ssb / np.maximum((sst - ssb) / (n - 2), 1e-300)

def benjamini_bogomolov(family_p: np.ndarray, within_q: List[np.ndarray], q: float = 0.05) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Adjust within-family q-values for the selection of families.

    Implements the hierarchical FDR procedure of Benjamini & Bogomolov
    (2014). A family is selected when the BH q-value of its family p is
    strictly below q. The family p must be a valid test of the family's
    global null, such as a permutation omnibus p. With R selected
    families out of M, the within-family q-values of each selected
    family are multiplied by M / R and capped at 1. Rejecting at an
    adjusted q-value of q is BH within the family at level q R / M.
    This controls the expected average FDR over the selected families.

    M is len(family_p). A family with a NaN p is never selected but
    still counts in M.

    Args:
        family_p: One p-value per family (length M).
        within_q: One array per family with the BH q-values of its
            hypotheses. The values must already be BH-adjusted within
            the family, for example with enrichment.bh.
        q: FDR level for selecting families.

    Returns:
        A boolean array of shape (M,) marking the selected families, and
        a list with one array of adjusted q-values per family. Families
        that are not selected have all-NaN arrays.
    """
    fq = bh(family_p)
    sel = fq < q
    M, R = len(family_p), int(sel.sum())
    out = [np.minimum(np.asarray(w, dtype=np.float64) * M / max(R, 1), 1.0) if s else np.full(len(w), np.nan) for s, w in zip(sel, within_q)]
    return sel, out

def gsea_permutation(scores: np.ndarray, member: np.ndarray) -> Dict[str, np.ndarray]:
    """Score fixed gene sets against marker rankings from label permutations.

    Args:
        scores: Array of shape (1 + n_permutations, n_genes). Row 0
            contains the observed ranking statistic. Later rows contain
            the same statistic recomputed under permuted labels.
        member: Boolean membership of shape (n_sets, n_genes), in the
            same gene order as scores.

    Returns:
        es, nes, p, and fdr arrays in set order. NES divides the
        observed score by the mean absolute null score of the same
        sign. The nominal p uses same-sign null draws and add-one
        counting. FDR pools the normalized null scores across sets
        within each sign. With no same-sign draws for a set, its
        nominal p is 1 and its NES and FDR are NaN.
    """
    # ES has shape (B, n_sets), with B = 1 + n_permutations.
    ES = np.stack([enrichment_scores(s, member) for s in np.asarray(scores, dtype=np.float64)])
    obs, null = ES[0], ES[1:]
    pos, neg = null >= 0, null < 0
    mpos = np.where(pos.any(0), np.where(pos, null, 0).sum(0) / np.maximum(pos.sum(0), 1), np.nan)
    mneg = np.where(neg.any(0), -np.where(neg, null, 0).sum(0) / np.maximum(neg.sum(0), 1), np.nan)
    scale = lambda E: np.where(E >= 0, E / mpos, E / mneg)
    nes, nnull = scale(obs), scale(null)
    same = np.where(obs[None, :] >= 0, pos, neg)
    hits = np.where(same, np.abs(null) >= np.abs(obs)[None, :] - 1e-12, False).sum(0)
    p = (1 + hits) / (1 + same.sum(0))
    fdr = np.full(len(obs), np.nan)
    for sign in (1, -1):
        o = nes * sign; nn = (nnull * sign)[(nnull * sign) >= 0]
        idx = np.flatnonzero((o >= 0) & np.isfinite(o))
        if not len(idx) or not len(nn): continue
        nn = np.sort(nn); oo = np.sort(o[idx])
        frac_null = (len(nn) - np.searchsorted(nn, o[idx], side='left')) / len(nn)
        frac_obs = (len(oo) - np.searchsorted(oo, o[idx], side='left')) / len(oo)
        f = np.minimum(frac_null / np.maximum(frac_obs, 1e-300), 1.0)
        order = np.argsort(-o[idx]) # monotone: q never larger for a larger NES
        f[order] = np.minimum.accumulate(f[order][::-1])[::-1]
        fdr[idx] = f
    return {"es": obs, "nes": nes, "p": p, "fdr": fdr}
