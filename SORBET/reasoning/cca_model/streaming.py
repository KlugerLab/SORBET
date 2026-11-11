"""Sparse CCA fit from streamed sufficient statistics rather than in-memory data.

The objective of _singlevector_cca.py is a ratio of quadratic forms of the canonical vectors, so
    corr(a, b) = a^T Cxy b / sqrt(a^T Cxx a * b^T Cyy b)
is evaluated exactly on the full dataset at O(d1^2 + d2^2) cost per step, independent of the number of (paired) observations.
Statistics are additive, so K-fold CV only requires one pass over the data to collect per-fold statistics.

Components: after each component (a, b; scaled to unit variance, correlation rho), the cross-covariance is deflated,
    Cxy <- Cxy - rho (Cxx a)(Cyy b)^T
(in whitened coordinates, the removal of the leading singular pair), so the next component targets the remaining
correlation; without sparsity, this reproduces the canonical pairs of standard CCA, whose variates are uncorrelated with
the earlier ones. A scale-free penalty on the correlation of the new variates with the earlier ones (|a^T Cxx a_c| /
sqrt(a^T Cxx a * a_c^T Cxx a_c), likewise for Y) keeps the sparse solutions close to that. The canonical vectors apply to
the original (un-deflated) data, so their sparsity is the sparsity of the loadings.

Gates (defaults differ from L0SparseCCA's): sigma 0.25, Adam lr 1e-3, gate means clamped at mu_max = 1 (a gate is fully
open at 1). With sigma 0.1 the penalty's gradient (the normal density at mu / sigma) vanishes once mu >> sigma, and
Adam's per-parameter normalization then lets weak features' small correlation gradients hold their gates open at any
lambda; larger steps close every gate. With these defaults the support shrinks gradually with lambdax (synthetic check:
40 correlated markers, 4 coupled; 40 -> 8 nonzero from lambdax 0 to 1e-2, keeping the 4, correlation 0.566 -> 0.551);
useful lambdax values are about 1e-4 to 3e-2 (the penalty is lambda per open gate against a correlation <= 1).

For documentation, we consider CCA between two datasets, X and Y, of shared first dimension, (n x d1) and (n x d2), respectively.
"""
from typing import Optional, Tuple, List, Dict, Callable
from itertools import product
from tqdm import tqdm as tqdm

import numpy as np
import torch

from ._singlevector_cca import SparseCCAComponentModel
from ._statistics import CCASufficientStatistics, merge_statistics, combine_statistics
from .model import L0SparseCCA

class CovarianceSparseCCAComponentModel(SparseCCAComponentModel):
    """Single component model evaluated on covariance matrices instead of data batches; the orthogonality penalty is on
    the correlation of the variates with those of earlier components (see the module docstring)
    """
    def __init__(self, lambdas, thetas, priors, sigma, Cxx: torch.Tensor, Cyy: torch.Tensor,
            previous: Optional[Tuple[np.ndarray, np.ndarray]] = None, device = None, dtype = None):
        """
        Args:
            lambdas, thetas, priors, sigma, device, dtype: see SparseCCAComponentModel
            Cxx, Cyy: the (d1 x d1), (d2 x d2) covariance matrices (on device)
            previous: the (c x d1), (c x d2) canonical vectors of earlier components, or None
        """
        super().__init__(lambdas, thetas, priors, sigma, canonical_vectors=None, device=device, dtype=dtype)
        self.previous = previous is not None and len(previous[0]) > 0
        if self.previous:
            A = torch.tensor(previous[0].T, device=device, dtype=dtype)
            B = torch.tensor(previous[1].T, device=device, dtype=dtype)
            self.CA, self.CB = Cxx @ A, Cyy @ B # d x c
            self.vA = torch.clamp((A * self.CA).sum(0), min=torch.finfo(dtype).tiny)
            self.vB = torch.clamp((B * self.CB).sum(0), min=torch.finfo(dtype).tiny)
        self.Cxx, self.Cyy = Cxx, Cyy

    def forward(self, Cxx: torch.Tensor, Cyy: torch.Tensor, Cxy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes a single training step for estimating canonical vectors

        Args:
            Cxx, Cyy, Cxy: (d1 x d1), (d2 x d2), (d1 x d2) (cross-)covariance matrices

        Returns:
            Three tensors encoding the correlation and (2) canonical vectors.
        """
        zx, zy = self.sample_bernoulli()

        ai = torch.squeeze(torch.multiply(zx, self.thetax))
        bi = torch.squeeze(torch.multiply(zy, self.thetay))

        cov = ai @ Cxy @ bi
        var = (ai @ Cxx @ ai) * (bi @ Cyy @ bi)
        corr = cov / torch.sqrt(torch.clamp(var, min=torch.finfo(var.dtype).tiny))

        return corr, ai, bi

    def get_loss_function(self, corr: torch.Tensor, ai: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        """-corr + the sparsity penalty + orth_lambda * the summed |correlation| of the variates with earlier ones
        """
        loss_fn = super().get_loss_function(corr, ai, bi)
        if self.previous:
            tiny = torch.finfo(ai.dtype).tiny
            va, vb = torch.clamp(ai @ self.Cxx @ ai, min=tiny), torch.clamp(bi @ self.Cyy @ bi, min=tiny)
            pen = torch.sum(torch.abs(ai @ self.CA) / torch.sqrt(va * self.vA)) + torch.sum(torch.abs(bi @ self.CB) / torch.sqrt(vb * self.vB))
            loss_fn = loss_fn + self.orth_lambda * pen
        return loss_fn

    def get_model_correlation(self, Cxx: torch.Tensor, Cyy: torch.Tensor, Cxy: torch.Tensor) -> float:
        corr, _, _ = self.forward(Cxx, Cyy, Cxy)
        return corr.item()

class StreamingL0SparseCCA(L0SparseCCA):
    """L0 sparse CCA fit from CCASufficientStatistics. Shares transform / plot_fit / save_cca_model with L0SparseCCA.

    Each "epoch" is steps_per_epoch full-data gradient steps (each with a fresh gate sample), so losses / correlations
    keep the (epochs x steps) layout expected by plot_fit and the tol check.
    """
    def __init__(self, *args, steps_per_epoch: int = 50, center: bool = True, ridge: float = 1e-6, mu_max: float = 1.0, **kwargs):
        """
        Args:
            args, kwargs: see L0SparseCCA (defaults here: sigma 0.25, learning_rate 1e-3; see the module docstring).
                batch_size is ignored.
            steps_per_epoch: number of gradient steps averaged in each reported epoch
            center: center data before computing covariances (proper CCA). False reproduces the un-centered
                correlation used by the original mini-batch implementation.
            ridge: relative ridge added to Cxx / Cyy when computing the CCA initialization
            mu_max: upper clamp of the gate means after each step (None: no clamp)
        """
        kwargs.setdefault("sigma", 0.25)
        kwargs.setdefault("learning_rate", 1e-3)
        super().__init__(*args, **kwargs)
        self.mu_max = mu_max
        self.steps_per_epoch = steps_per_epoch
        self.center = center
        self.ridge = ridge
        self.component_correlations = list() # per component, its correlation on the deflated training covariances

    def fit(self, X: np.ndarray, Y: np.ndarray):
        """Fits the model on in-memory data. Kept for API compatibility; see fit_statistics.

        Args:
            X: an (n x d1) dataset
            Y: an (n x d2) dataset
        """
        self.fit_statistics(CCASufficientStatistics.from_arrays(X, Y))

    def fit_statistics(self, stats: CCASufficientStatistics):
        """Fits up to C components (set at initialization), deflating the cross-covariance after each

        Args:
            stats: sufficient statistics of the (paired) training data
        """
        Cxx, Cyy, Cxy = stats.covariances(center=self.center)
        to_torch = lambda A: torch.tensor(A, dtype=torch.float64, device=self.dev)
        Cxx_t, Cyy_t = to_torch(Cxx), to_torch(Cyy)

        for Ci in range(min(self.C, Cxx.shape[0], Cyy.shape[0])):
            init = self._cca_initialization(Cxx, Cyy, Cxy)
            thetas = [init[0][:, 0], init[1][:, 0]]
            priors = self.priors_in if self.priors_in else self._estimate_priors(Cxy)
            model, losses, corrs = self._fit_canonical_vector_cov((Cxx_t, Cyy_t, to_torch(Cxy)), thetas, priors)

            last_corr = np.mean(corrs[-1])
            last_loss = np.mean(losses[-1])
            if np.isnan(last_loss) and self.C == 1:
                raise ValueError("Invalid hyperparameter resulting in null values")
            elif np.isnan(last_loss) or self.correlation_threshold > last_corr:
                break

            ai, bi = model.get_canonical_weight_vectors()
            va, vb = float(ai @ Cxx @ ai), float(bi @ Cyy @ bi)
            if va <= 0 or vb <= 0: # every gate closed: nothing left to fit
                break
            self._update_canonical_vector(ai, bi, Ci)
            self.losses[Ci] = losses
            self.correlations[Ci] = corrs

            # deflation (unit-variance variates): Cxy <- Cxy - rho (Cxx a)(Cyy b)^T
            a, b = ai / np.sqrt(va), bi / np.sqrt(vb)
            rho = float(a @ Cxy @ b)
            self.component_correlations.append(rho)
            Cxy = Cxy - rho * np.outer(Cxx @ a, Cyy @ b)

    def _fit_canonical_vector_cov(self, covs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            thetas: Tuple[np.ndarray, np.ndarray], priors: Tuple[np.ndarray, np.ndarray]
            ) -> Tuple[CovarianceSparseCCAComponentModel, List[List[float]], List[List[float]]]:
        """Covariance-based analogue of L0SparseCCA._fit_canonical_vector.

        Args:
            covs: Cxx, Cyy, Cxy (deflated) on the training device
            thetas: initial canonical vectors
            priors: Priors on the canonical vectors

        Returns:
            The single component model, and per-epoch lists of loss and correlation values.
        """
        model = CovarianceSparseCCAComponentModel(self.lambdas, thetas, priors, self.sigma, covs[0], covs[1],
                previous=self.canonical_weight_vectors, device=self.dev, dtype=torch.float64)
        model.to(self.dev)

        optimizer = self.optimizer_class(model.parameters(), lr=self.LR)

        Cindex = (self.canonical_weight_vectors[0].shape[0] if self.canonical_weight_vectors else 0) + 1

        losses, corrs = list(), list()
        last_loss = np.inf
        for i in tqdm(range(self.maxiters), desc=f'Fitting C{Cindex}', disable=(not self.display)):
            _losses, _corrs = list(), list()

            for _ in range(self.steps_per_epoch):
                corr, ai, bi = model(*covs)
                loss_fn = model.get_loss_function(corr, ai, bi)

                loss_fn.backward()
                optimizer.step()
                optimizer.zero_grad()
                if self.mu_max is not None:
                    with torch.no_grad():
                        model.mux.clamp_(max=self.mu_max); model.muy.clamp_(max=self.mu_max)

                _losses.append(loss_fn.item())
                _corrs.append(corr.item())

            losses.append(_losses)
            corrs.append(_corrs)

            curr_loss = np.mean(losses[-1])
            if abs((last_loss -  curr_loss) / curr_loss) <= self.tol:
                break
            if np.isnan(curr_loss):
                break
            last_loss = curr_loss

        return model, losses, corrs

    def _cca_initialization(self, Cxx: np.ndarray, Cyy: np.ndarray, Cxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Standard (ridge-regularized) CCA directions computed from covariances. Replaces sklearn's CCA.fit(X, Y).

        Returns:
            (d1 x k) and (d2 x k) canonical directions, k = min(d1, d2), ordered by canonical correlation.
        """
        def _chol(C):
            reg = self.ridge * max(np.trace(C) / C.shape[0], np.finfo(float).eps)
            return np.linalg.cholesky(C + reg * np.eye(C.shape[0]))

        Lx, Ly = _chol(Cxx), _chol(Cyy)
        K = np.linalg.solve(Ly, np.linalg.solve(Lx, Cxy).T).T  # Lx^{-1} Cxy Ly^{-T}
        U, _, Vh = np.linalg.svd(K, full_matrices=False)

        A = np.linalg.solve(Lx.T, U)
        B = np.linalg.solve(Ly.T, Vh.T)
        return A / np.linalg.norm(A, axis=0), B / np.linalg.norm(B, axis=0)

    def _estimate_priors(self, Cxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Gate priors from the leading singular vectors of the thresholded cross-covariance (as in L0SparseCCA.fit).

        Returns:
            Length d1 and d2 priors over the gate means.
        """
        priors_cov = np.copy(Cxy)
        thr = np.percentile(priors_cov, self.r)
        priors_cov[priors_cov < thr] = 0

        if min(priors_cov.shape) > 2: # the leading singular pair only (scipy svds; = the full SVD's first pair, ~40x faster)
            from scipy.sparse.linalg import svds
            U, _, Vh = svds(priors_cov, k=1, random_state=0)
        else:
            U, _, Vh = np.linalg.svd(priors_cov, full_matrices=False)
        u, v = U[:,0], Vh[0]
        if u.sum() < 0:
            u, v = -u, -v

        u[u < np.percentile(u, self.r)] = 0
        v[v < np.percentile(v, self.r)] = 0
        return u + 0.5, v + 0.5

    def correlation(self, stats: CCASufficientStatistics) -> np.ndarray:
        """Correlation of each fitted canonical pair on the data summarized by stats (e.g., a held-out fold).

        Args:
            stats: sufficient statistics of evaluation data

        Returns:
            A length C' array of correlations, C' the number of fitted components.
        """
        if self.canonical_weight_vectors is None:
            raise ValueError("Attempting to evaluate correlations prior to fitting model.")

        Cxx, Cyy, Cxy = stats.covariances(center=self.center)
        a, b = self.canonical_weight_vectors

        cov = np.einsum('ci,ij,cj->c', a, Cxy, b)
        var = np.einsum('ci,ij,cj->c', a, Cxx, a) * np.einsum('ci,ij,cj->c', b, Cyy, b)
        return cov / np.sqrt(np.maximum(var, np.finfo(float).tiny))

def kfold_cv_from_statistics(fold_stats: List[CCASufficientStatistics], lambdaxs: List[float], lambdays: List[float] = (0.0,),
        center: str = "graph", C: int = 1, display: bool = False,
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), **model_kwargs) -> Dict[Tuple[float, float], Dict[str, np.ndarray]]:
    """K-fold CV over a grid of sparsity parameters from per-fold statistics (folds defined upstream, e.g. by graph)

    Args:
        fold_stats: K statistics, one per (disjoint) fold
        lambdaxs, lambdays: sparsity parameters on X and Y
        center: how folds are combined into training statistics (combine_statistics: "graph" or "global")
        C: components fitted per fold
        model_kwargs: passed to StreamingL0SparseCCA

    Returns:
        (lambdax, lambday) -> {"corr": K x C held-out correlations (NaN where a component was not fitted), "nnz": K
        nonzero loadings (both sides, first component), "a" / "b": K x C x d1 / d2 canonical vectors of the fold fits
        (NaN where not fitted)}; parameter pairs that fail on any fold are left out
    """
    K = len(fold_stats)
    if K < 2:
        raise ValueError("K-fold CV requires at least two folds.")
    ds = [fold_stats[0].mean_x.shape[0], fold_stats[0].mean_y.shape[0]]
    train_stats = [combine_statistics([fold_stats[jj] for jj in range(K) if jj != ii], center) for ii in range(K)]

    results = dict()
    for lambdax, lambday in tqdm(list(product(lambdaxs, lambdays)), disable=not display):
        corr, nnz = np.full((K, C), np.nan), np.zeros(K)
        A, B = np.full((K, C, ds[0]), np.nan), np.full((K, C, ds[1]), np.nan)
        valid = True
        for k, (train, test) in enumerate(zip(train_stats, fold_stats)):
            model = StreamingL0SparseCCA(C=C, lambdas=[lambdax, lambday], ds=ds, display=False, dev=dev, **model_kwargs)
            try:
                model.fit_statistics(train)
            except ValueError:
                valid = False
                break
            if model.canonical_weight_vectors is None:
                valid = False
                break
            r = model.correlation(test)
            corr[k, :len(r)] = r
            a, b = model.canonical_weight_vectors
            nnz[k] = np.count_nonzero(a[0]) + np.count_nonzero(b[0])
            A[k, :len(a)], B[k, :len(b)] = a, b
        if not valid:
            print(f'sparsity ({lambdax:g}, {lambday:g}): invalid on a fold (NaN or no component); excluded')
            continue
        results[(lambdax, lambday)] = {"corr": corr, "nnz": nnz, "a": A, "b": B}
    return results

def structure_correlations(vectors: Tuple[np.ndarray, np.ndarray], stats: CCASufficientStatistics, center: bool = True
        ) -> Tuple[np.ndarray, np.ndarray]:
    """Structure coefficients: the correlation of each variable with its side's canonical variate, (C x d1) for X and
    (C x d2) for Y, from the statistics (for within-graph pooled statistics: the within-graph correlations). Dense and
    stable where the canonical weights are sparse or split among correlated variables

    Args:
        vectors: the (C x d1), (C x d2) canonical vectors
        stats: the statistics the correlations are computed on
    """
    Cxx, Cyy, _ = stats.covariances(center=center)
    out = list()
    for V, Cm in zip(vectors, (Cxx, Cyy)):
        CV = V @ Cm # C x d: cov(variable, variate)
        var_u = np.einsum('cd,cd->c', CV, V)
        out.append(CV / np.sqrt(np.maximum(np.outer(var_u, np.diag(Cm)), np.finfo(float).tiny)))
    return out[0], out[1]

def select_regularization(results: Dict[Tuple[float, float], Dict[str, np.ndarray]], rule: str = "1se") -> Tuple[float, float]:
    """The chosen parameters from kfold_cv_from_statistics (first component): "max", the highest mean held-out
    correlation; "1se", the sparsest (largest lambdax, then lambday) within one standard error of that maximum
    """
    mean = {k: np.nanmean(v["corr"][:, 0]) for k, v in results.items()}
    best = max(mean, key=mean.get)
    if rule == "max":
        return best
    c = results[best]["corr"][:, 0]
    se = np.nanstd(c, ddof=1) / np.sqrt(np.sum(~np.isnan(c)))
    return max((k for k in mean if mean[k] >= mean[best] - se), key=lambda k: (k[0], k[1]))
