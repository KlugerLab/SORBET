"""Accumulate sufficient statistics for (sparse) CCA.

The L0-sparse CCA objective depends on the data only through the
covariance and cross-covariance matrices Cxx, Cyy and Cxy. These are
accumulated chunk by chunk (e.g. graph by graph), so the paired
(n x d1) and (n x d2) arrays never need to be materialized. Chunks are
combined with the pairwise update of Chan, Golub & LeVeque (1979),
which is numerically stable.

The notation (X, Y, d1, d2) is defined in SORBET.reasoning.cca_model.
"""
from typing import Optional, Tuple, List
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

@dataclass
class CCASufficientStatistics:
    """Centered sufficient statistics of (weighted) paired observations.

    Attributes:
        n: Total number (weight) of paired observations.
        mean_x: Mean of X, of length d1.
        mean_y: Mean of Y, of length d2.
        Mxx: Centered co-moment matrix of shape (d1, d1).
        Myy: Centered co-moment matrix of shape (d2, d2).
        Mxy: Centered co-moment matrix of shape (d1, d2), i.e.
            sum_i (x_i - mean_x)(y_i - mean_y)^T. Mxx and Myy are
            defined likewise.
    """
    n: float
    mean_x: np.ndarray
    mean_y: np.ndarray
    Mxx: np.ndarray
    Myy: np.ndarray
    Mxy: np.ndarray

    @classmethod
    def empty(cls, d1: int, d2: int) -> 'CCASufficientStatistics':
        """Return statistics over zero observations.

        This is the identity element of merge.

        Args:
            d1: Number of columns of X.
            d2: Number of columns of Y.
        """
        return cls(0.0, np.zeros(d1), np.zeros(d2), np.zeros((d1, d1)), np.zeros((d2, d2)), np.zeros((d1, d2)))

    @classmethod
    def from_pairs(cls, X: np.ndarray, Y: np.ndarray, M: sp.spmatrix) -> 'CCASufficientStatistics':
        """Compute statistics over all pairs (Y[i], X[j]) with M[i, j] != 0.

        The pairs are not expanded.

        Args:
            X: Array of shape (n_x, d1), e.g. the marker data of every
                cell of a graph.
            Y: Array of shape (n_y, d2), e.g. the representations of
                the graph's patches.
            M: Sparse pairing matrix of shape (n_y, n_x). Its entries
                are used as pair weights, e.g. 1 / number of draws.

        Returns:
            Statistics equal to those computed over the explicitly
            expanded paired dataset. A zero total weight gives empty
            statistics.
        """
        M = sp.csr_matrix(M, dtype=float)
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)

        wx = np.asarray(M.sum(axis=0)).ravel()
        wy = np.asarray(M.sum(axis=1)).ravel()
        n = wx.sum()
        if n == 0:
            return cls.empty(X.shape[1], Y.shape[1])

        mean_x, mean_y = (wx @ X) / n, (wy @ Y) / n
        Xc, Yc = X - mean_x, Y - mean_y

        Mxx = Xc.T @ (Xc * wx[:, np.newaxis])
        Myy = Yc.T @ (Yc * wy[:, np.newaxis])
        Mxy = Xc.T @ np.asarray(M.T @ Yc)

        return cls(n, mean_x, mean_y, Mxx, Myy, Mxy)

    @classmethod
    def from_arrays(cls, X: np.ndarray, Y: np.ndarray) -> 'CCASufficientStatistics':
        """Compute statistics over the rows of X and Y, paired by index.

        Args:
            X: Array of shape (n, d1).
            Y: Array of shape (n, d2).
        """
        return cls.from_pairs(X, Y, sp.identity(X.shape[0], format='csr'))

    def merge(self, other: 'CCASufficientStatistics') -> 'CCASufficientStatistics':
        """Return statistics over the union of two sets of observations.

        Args:
            other: Statistics computed over a set of observations
                disjoint from this one.
        """
        if other.n == 0: return self
        if self.n == 0: return other

        n = self.n + other.n
        dx, dy = other.mean_x - self.mean_x, other.mean_y - self.mean_y
        f = self.n * other.n / n

        return CCASufficientStatistics(
                n = n,
                mean_x = self.mean_x + dx * (other.n / n),
                mean_y = self.mean_y + dy * (other.n / n),
                Mxx = self.Mxx + other.Mxx + f * np.outer(dx, dx),
                Myy = self.Myy + other.Myy + f * np.outer(dy, dy),
                Mxy = self.Mxy + other.Mxy + f * np.outer(dx, dy)
            )

    __add__ = merge

    def select_x(self, idx) -> 'CCASufficientStatistics':
        """Restrict the statistics to a subset of the X columns.

        Args:
            idx: Indices or a boolean mask of the X columns to keep.

        Returns:
            The statistics of the same pairs with X restricted to those
            columns. They are exact: the sub-blocks of the moments.
        """
        idx = np.flatnonzero(idx) if np.asarray(idx).dtype == bool else np.asarray(idx, dtype=int)
        return CCASufficientStatistics(self.n, self.mean_x[idx], self.mean_y, self.Mxx[np.ix_(idx, idx)], self.Myy, self.Mxy[idx])

    def covariances(self, center: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Cxx, Cyy and Cxy, normalized by n - 1.

        The divisor is max(n - 1, 1).

        Args:
            center: If False, return the un-centered second moments
                with the same normalization.
        """
        Mxx, Myy, Mxy = self.Mxx, self.Myy, self.Mxy
        if not center:
            Mxx = Mxx + self.n * np.outer(self.mean_x, self.mean_x)
            Myy = Myy + self.n * np.outer(self.mean_y, self.mean_y)
            Mxy = Mxy + self.n * np.outer(self.mean_x, self.mean_y)

        denom = max(self.n - 1, 1)
        return Mxx / denom, Myy / denom, Mxy / denom

def merge_statistics(stats: List[CCASufficientStatistics]) -> CCASufficientStatistics:
    """Merge statistics over disjoint observations into one sample.

    Args:
        stats: Non-empty list of statistics over disjoint observations.

    Returns:
        Statistics over the union of all observations.
    """
    merged = stats[0]
    for si in stats[1:]:
        merged = merged.merge(si)
    return merged

def pool_within(stats: List[CCASufficientStatistics]) -> CCASufficientStatistics:
    """Pool statistics within groups.

    Each element is centered on its own means (e.g. one graph), and the
    pooled co-moments are their sums, without the between-group terms of
    merge. covariances() then gives the pooled within-group covariances,
    normalized by n - 1, not n - groups. Pooling is associative, so
    pooled statistics can be pooled again (e.g. folds of graphs).

    Args:
        stats: Non-empty list of statistics over disjoint groups of
            observations.

    Returns:
        The pooled statistics. mean_x and mean_y are the weighted means
        of the group means, which are unused when centering.
    """
    stats = [si for si in stats if si.n > 0] or stats[:1]
    n = sum(si.n for si in stats)
    w = [si.n / max(n, 1e-300) for si in stats]
    return CCASufficientStatistics(
            n = n,
            mean_x = sum(wi * si.mean_x for wi, si in zip(w, stats)),
            mean_y = sum(wi * si.mean_y for wi, si in zip(w, stats)),
            Mxx = sum(si.Mxx for si in stats),
            Myy = sum(si.Myy for si in stats),
            Mxy = sum(si.Mxy for si in stats)
        )

def combine_statistics(stats: List[CCASufficientStatistics], center: str = "graph") -> CCASufficientStatistics:
    """Combine per-group statistics within groups or as one sample.

    Args:
        stats: Non-empty list of statistics over disjoint groups.
        center: "graph" pools within groups (pool_within). "global"
            merges the groups as one sample (merge_statistics).

    Raises:
        ValueError: If center is neither "graph" nor "global".
    """
    if center == "graph": return pool_within(stats)
    if center == "global": return merge_statistics(stats)
    raise ValueError(f'center {center!r}: use graph or global')

def save_statistics(stats: List[CCASufficientStatistics], fpath: str, **metadata):
    """Save a list of statistics (e.g. one per fold) to a .npz file.

    Reload the file with load_statistics.

    Args:
        stats: List of statistics with equal dimensions.
        fpath: Output file path.
        **metadata: Additional arrays saved alongside, e.g. marker
            labels.
    """
    np.savez(fpath,
            n = np.array([si.n for si in stats]),
            mean_x = np.stack([si.mean_x for si in stats]),
            mean_y = np.stack([si.mean_y for si in stats]),
            Mxx = np.stack([si.Mxx for si in stats]),
            Myy = np.stack([si.Myy for si in stats]),
            Mxy = np.stack([si.Mxy for si in stats]),
            **metadata)

def load_statistics(fpath: str) -> Tuple[List[CCASufficientStatistics], dict]:
    """Load statistics saved with save_statistics.

    Args:
        fpath: Path of the .npz file.

    Returns:
        The list of saved statistics and a dictionary of the additional
        saved arrays.
    """
    npzf = np.load(fpath, allow_pickle=False)
    keys = ["n", "mean_x", "mean_y", "Mxx", "Myy", "Mxy"]
    stats = [CCASufficientStatistics(*(npzf[k][i] for k in keys)) for i in range(len(npzf["n"]))]
    metadata = {k: npzf[k] for k in npzf.files if k not in keys}
    return stats, metadata
