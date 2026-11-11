"""Patient-level tests shared by the niche (4_2, 4_3) analyses: moderated t statistics (limma's empirical Bayes,
vectorized over label permutations), a two-group PERMANOVA, the Benjamini-Bogomolov adjustment for hierarchical
(selected-family) testing and GSEA with a label-permutation null.

Every function takes the labels as a units x B matrix of 0 / 1 columns (column 0 the observed labels, the others
permutations; permutation_matrix), so a statistic and its permutation null come from one vectorized computation.

Moderated t (Smyth 2004, limma; Law et al. 2014 for limma-trend / logCPM): per marker the residual variance s^2 of a
two-group model (d = n - 2 degrees of freedom) is shrunk towards a prior s0^2 (d0 degrees of freedom) estimated from all
markers (fit_f_dist: the moments of log s^2), s~^2 = (d0 s0^2 + d s^2) / (d0 + d), and t = (mean_1 - mean_0) / (s~ *
sqrt(1/n1 + 1/n0)) on d0 + d degrees of freedom. With trend, the prior s0^2 follows the marker's mean value (a natural
spline in it, as limma-trend), as count data's variance falls with abundance. The markers borrow
strength from each other, which gives more power than per-marker rank tests at 20-30 patients per label (a
Mann-Whitney test of 10 vs 10 units cannot go below p ~ 1e-5, and its discreteness costs power at every n).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import digamma, polygamma
from scipy.stats import t as t_dist, norm

from .enrichment import bh, enrichment_scores

def permutation_matrix(y: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """units x (1 + n_perm) 0 / 1 matrix: column 0 the labels y, then n_perm permutations of them
    """
    y = np.asarray(y).astype(np.float64)
    return np.stack([y] + [y[rng.permutation(len(y))] for _ in range(n_perm)], 1)

def trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """y with trigamma(y) = x (Newton's method as limma's trigammaInverse)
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
    """Natural cubic spline basis with an intercept, len(x) x df: boundary knots at the range, df - 2 interior knots at
    quantiles (the span of R's splines::ns(x, df, intercept = TRUE); Hastie et al., Elements, eq. 5.4-5.5)
    """
    x = np.asarray(x, dtype=np.float64)
    knots = np.quantile(x, np.linspace(0, 1, df))
    K = len(knots)
    dk = lambda k: (np.maximum(x - knots[k], 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3) / max(knots[-1] - knots[k], 1e-12)
    return np.stack([np.ones_like(x), x] + [dk(k) - dk(K - 2) for k in range(K - 2)], 1)

def fit_f_dist(s2: np.ndarray, d: float, covariate: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The prior (s0^2, d0) of the residual variances s2 (B x G rows: one fit per row) on d degrees of freedom, by
    moments of log s^2 (limma's fitFDist); with a covariate (length G, e.g. the markers' mean value), log s0^2 is a
    natural spline in it (limma-trend: df 1-4 by the number of markers, as limma). Returns s0^2 (B x G) and d0 (B;
    inf when the variances vary no more than chance: no shrinkage beyond the common prior)
    """
    s2 = np.atleast_2d(np.asarray(s2, dtype=np.float64))
    B, G = s2.shape
    med = np.median(s2, 1, keepdims=True)
    floor = 1e-5 * np.where(med > 0, med, 1.0) # limma: zero variances offset, so log stays finite
    z = np.log(np.maximum(s2, floor))
    e = z - digamma(d / 2) + np.log(d / 2)
    if covariate is not None:
        a = np.asarray(covariate, dtype=np.float64)
        sdf = 1 + (G >= 3) + (G >= 6) + (G >= 30) # limma's splinedf
        sdf = min(sdf, len(np.unique(a)))
        X = natural_spline_basis(a, sdf) if sdf > 2 else np.vander(a, sdf, increasing=True)
        coef, *_ = np.linalg.lstsq(X, e.T, rcond=None)
        emean = (X @ coef).T
        k = X.shape[1]
    else:
        emean = np.repeat(e.mean(1, keepdims=True), G, 1); k = 1
    evar = ((e - emean) ** 2).sum(1) / max(G - k, 1) - polygamma(1, d / 2)
    d0 = np.full(B, np.inf)
    ok = evar > 0
    d0[ok] = 2 * trigamma_inverse(evar[ok])
    s02 = np.exp(emean) if covariate is not None else np.repeat(s2.mean(1, keepdims=True), G, 1) # limma, d0 inf
    fin = np.isfinite(d0)
    s02[fin] = np.exp(emean[fin] + digamma(d0[fin, None] / 2) - np.log(d0[fin, None] / 2))
    return s02, d0

def moderated_t(P: np.ndarray, Y: np.ndarray, trend: bool = False) -> Dict[str, np.ndarray]:
    """Moderated t of each marker (columns of P, units x G) for each label column of Y (units x B, 0 / 1; label 1 vs
    0). Returns "t", "p" (two-sided), "difference" (mean_1 - mean_0), B x G each; "df" (B: d0 + d), "d0", "s02" (B x G).
    A column without both labels (a permutation restricted to a subset of the units) gets NaN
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
    df = d + d0
    p = np.where(np.isfinite(df)[:, None], 2 * t_dist.sf(np.abs(t), np.where(np.isfinite(df), df, 1)[:, None]), 2 * norm.sf(np.abs(t)))
    const = np.ptp(P, 0) == 0 # a constant marker: no test
    t[:, const] = 0.0; p[:, const] = np.nan
    t[bad] = np.nan; p[bad] = np.nan; diff[bad] = np.nan
    return {"t": t, "p": p, "difference": diff, "df": df, "d0": d0, "s02": s02}

def filter_by_expression(counts: np.ndarray, min_units: int, min_count: float = 10, min_total: float = 15) -> np.ndarray:
    """Markers kept for count pseudobulks (edgeR's filterByExpr rule): counts per million above min_count / (the
    median library size in millions) in at least min_units units, and min_total counts in all. counts: units x G
    """
    lib = np.maximum(counts.sum(1), 1)
    cpm = counts / lib[:, None] * 1e6
    cut = min_count / (np.median(lib) / 1e6)
    return ((cpm >= cut).sum(0) >= min_units) & (counts.sum(0) >= min_total)

def log_cpm(counts: np.ndarray) -> np.ndarray:
    """log2 counts per million with voom's offsets, log2((count + 0.5) / (library + 1) * 1e6)
    """
    lib = counts.sum(1, keepdims=True)
    return np.log2((counts + 0.5) / (lib + 1) * 1e6)

def omnibus_p(stat: np.ndarray) -> np.ndarray:
    """Permutation p of each entry of stat (B: entry 0 observed, then permutations) against all B entries,
    #{c: stat_c >= stat_b} / B: entry 0 is the observed p, (1 + #{permutations >= observed}) / (1 + permutations);
    entry b the p of permutation b treated as if observed (permutations of permutations), for the false discoveries of
    a whole procedure under permuted labels without nested permutations. NaN entries (no test: e.g. a permutation
    without both labels among a group's units) are left out of the reference set and get NaN
    """
    stat = np.asarray(stat, dtype=np.float64)
    s = np.sort(stat[np.isfinite(stat)])
    out = (len(s) - np.searchsorted(s, stat - 1e-12, side='left')) / max(len(s), 1)
    return np.where(np.isfinite(stat), out, np.nan)

def permanova_two_group(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pseudo-F of a two-group PERMANOVA with euclidean distances (Anderson 2001) on the rows of X (units x features,
    e.g. Hellinger-transformed compositions) for each label column of Y: SS_between / (SS_within / (n - 2))
    """
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]; n1 = Y.sum(0); n0 = n - n1
    S = X.sum(0); S1 = Y.T @ X
    m1 = S1 / n1[:, None]; m0 = (S[None, :] - S1) / n0[:, None]
    ssb = (n1 * n0 / n) * ((m1 - m0) ** 2).sum(1)
    sst = ((X - X.mean(0)) ** 2).sum()
    return ssb / np.maximum((sst - ssb) / (n - 2), 1e-300)

def benjamini_bogomolov(family_p: np.ndarray, within_q: List[np.ndarray], q: float = 0.05) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Hierarchical FDR (Benjamini & Bogomolov 2014): families selected by BH at q on their family p (a valid test of
    the family's global null, e.g. a permutation omnibus); within each of the R selected families of M, the BH q-values
    scaled by M / R (rejected at q: BH at level q R / M). Controls the expected average FDR over the selected families.
    Returns (selected, per family the adjusted q, NaN for families not selected)
    """
    fq = bh(family_p)
    sel = fq < q
    M, R = len(family_p), int(sel.sum())
    out = [np.minimum(np.asarray(w, dtype=np.float64) * M / max(R, 1), 1.0) if s else np.full(len(w), np.nan) for s, w in zip(sel, within_q)]
    return sel, out

def gsea_permutation(scores: np.ndarray, member: np.ndarray) -> Dict[str, np.ndarray]:
    """GSEA with a label-permutation null (Subramanian et al. 2005): scores B x G (row 0: the observed ranking
    statistic, e.g. moderated t; rows 1..: the same statistic recomputed under permuted labels), member sets x G.
    Per set: ES, NES (ES over the mean |ES| of the permutations of its sign), the nominal p (the permutations of the
    same sign at least as extreme) and the FDR q of GSEA (the NES of every set and permutation pooled into one null,
    per sign; monotone). Genes keep their correlation in the null, unlike random gene sets
    """
    ES = np.stack([enrichment_scores(s, member) for s in np.asarray(scores, dtype=np.float64)]) # B x sets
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
