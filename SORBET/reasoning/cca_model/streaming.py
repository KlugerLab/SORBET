"""Fit sparse CCA from sufficient statistics instead of in-memory data.

The objective of _singlevector_cca is a ratio of quadratic forms of the
canonical weight vectors, so
    corr(a, b) = a^T Cxy b / sqrt(a^T Cxx a * b^T Cyy b)
is evaluated exactly on the full dataset at O(d1^2 + d2^2) cost per
step, independent of the number of paired observations. Statistics are
additive, so K-fold cross-validation needs only one pass over the data
to collect per-fold statistics. The notation (X, Y, d1, d2) is defined
in SORBET.reasoning.cca_model.

Components. After each component (a and b scaled to unit variance,
correlation rho), the cross-covariance is deflated,
    Cxy <- Cxy - rho (Cxx a)(Cyy b)^T,
which in whitened coordinates removes the leading singular pair, so
the next component targets the remaining correlation. Without
sparsity, this reproduces the canonical pairs of standard CCA, whose
canonical variates are uncorrelated with the earlier ones. A
scale-free penalty on the correlation of the new variates with the
earlier ones, |a^T Cxx a_c| / sqrt(a^T Cxx a * a_c^T Cxx a_c) and
likewise for Y, keeps the sparse solutions close to that. The
canonical weight vectors apply to the original (un-deflated) data, so
a zero weight means that the original variable is not used.

Gates. StreamingL0SparseCCA defaults to sigma = 0.25 (L0SparseCCA
defaults to 0.1), Adam with learning rate 1e-3, and gate means clamped
at mu_max = 1, where a gate is fully open. With sigma = 0.1, the
gradient of the penalty (the normal density at mu / sigma) vanishes
once mu >> sigma. Adam's per-parameter normalization then lets the
small correlation gradients of weak features hold their gates open at
any lambda, and larger steps close every gate. With the defaults, the
support shrinks gradually as lambdax grows. Useful values of lambdax
are about 1e-4 to 3e-2: the penalty is lambda per open gate, against a
correlation of at most 1.
"""
from typing import Optional, Tuple, List, Dict
from itertools import product
from tqdm import tqdm as tqdm

import numpy as np
import torch

from ._singlevector_cca import SparseCCAComponentModel
from ._statistics import CCASufficientStatistics, merge_statistics, combine_statistics
from .model import L0SparseCCA

class CovarianceSparseCCAComponentModel(SparseCCAComponentModel):
    """Single-component model evaluated on covariance matrices.

    The correlation is computed from Cxx, Cyy and Cxy instead of data
    batches. The loss adds a penalty on the correlation of the canonical
    variates with those of earlier components (see the module docstring).

    Args:
        lambdas: See SparseCCAComponentModel.
        thetas: See SparseCCAComponentModel.
        priors: See SparseCCAComponentModel.
        sigma: See SparseCCAComponentModel.
        Cxx: Covariance matrix of X, of shape (d1, d1), on device.
        Cyy: Covariance matrix of Y, of shape (d2, d2), on device.
        previous: Canonical weight vectors of the earlier components, of
            shapes (c, d1) and (c, d2), or None.
        device: See SparseCCAComponentModel.
        dtype: See SparseCCAComponentModel.
    """
    def __init__(self, lambdas, thetas, priors, sigma, Cxx: torch.Tensor, Cyy: torch.Tensor,
            previous: Optional[Tuple[np.ndarray, np.ndarray]] = None, device = None, dtype = None):
        super().__init__(lambdas, thetas, priors, sigma, device=device, dtype=dtype)
        self.previous = previous is not None and len(previous[0]) > 0
        if self.previous:
            A = torch.tensor(previous[0].T, device=device, dtype=dtype)
            B = torch.tensor(previous[1].T, device=device, dtype=dtype)
            self.CA, self.CB = Cxx @ A, Cyy @ B # d x c
            self.vA = torch.clamp((A * self.CA).sum(0), min=torch.finfo(dtype).tiny)
            self.vB = torch.clamp((B * self.CB).sum(0), min=torch.finfo(dtype).tiny)
        self.Cxx, self.Cyy = Cxx, Cyy

    def forward(self, Cxx: torch.Tensor, Cyy: torch.Tensor, Cxy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample the gates and return the correlation from covariances.

        Args:
            Cxx: Covariance matrix of X, of shape (d1, d1).
            Cyy: Covariance matrix of Y, of shape (d2, d2).
            Cxy: Cross-covariance matrix of shape (d1, d2).

        Returns:
            The correlation a^T Cxy b / sqrt(a^T Cxx a * b^T Cyy b) and
            the gated weight vectors a (length d1) and b (length d2).
        """
        zx, zy = self.sample_bernoulli()

        ai = (zx * self.thetax).reshape(-1)
        bi = (zy * self.thetay).reshape(-1)

        cov = ai @ Cxy @ bi
        var = (ai @ Cxx @ ai) * (bi @ Cyy @ bi)
        corr = cov / torch.sqrt(torch.clamp(var, min=torch.finfo(var.dtype).tiny))

        return corr, ai, bi

    def get_loss_function(self, corr: torch.Tensor, ai: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        """Return the loss with the penalty against earlier components.

        The loss is -corr plus the sparsity penalty plus orth_lambda times
        the summed absolute correlations of the new canonical variates
        with those of the earlier components, on both sides. orth_lambda
        is max(lambdax, lambday, 1).
        """
        loss_fn = super().get_loss_function(corr, ai, bi)
        if self.previous:
            tiny = torch.finfo(ai.dtype).tiny
            va, vb = torch.clamp(ai @ self.Cxx @ ai, min=tiny), torch.clamp(bi @ self.Cyy @ bi, min=tiny)
            pen = torch.sum(torch.abs(ai @ self.CA) / torch.sqrt(va * self.vA)) + torch.sum(torch.abs(bi @ self.CB) / torch.sqrt(vb * self.vB))
            loss_fn = loss_fn + self.orth_lambda * pen
        return loss_fn

class StreamingL0SparseCCA(L0SparseCCA):
    """L0-sparse CCA fit from CCASufficientStatistics.

    Shares transform, plot_fit and save_cca_model with L0SparseCCA. Each
    epoch is steps_per_epoch full-data gradient steps, each with a fresh
    gate sample, so losses and correlations keep the (epochs x steps)
    layout expected by plot_fit and by the tolerance check.
    component_correlations holds, per fitted component, its correlation
    on the deflated training covariances.

    Args:
        *args: See L0SparseCCA.
        steps_per_epoch: Number of gradient steps averaged in each
            reported epoch.
        center: Center the data before computing covariances (proper
            CCA). False uses the un-centered second moments.
        ridge: Relative ridge added to Cxx and Cyy when computing the
            CCA initialization.
        mu_max: Upper clamp of the gate means after each step. None
            applies no clamp.
        **kwargs: See L0SparseCCA. sigma defaults to 0.25 here (see the
            module docstring).
    """
    def __init__(self, *args, steps_per_epoch: int = 50, center: bool = True, ridge: float = 1e-6, mu_max: float = 1.0, **kwargs):
        kwargs.setdefault("sigma", 0.25)
        kwargs.setdefault("learning_rate", 1e-3)
        super().__init__(*args, **kwargs)
        self.mu_max = mu_max
        self.steps_per_epoch = steps_per_epoch
        self.center = center
        self.ridge = ridge
        # Per component, its correlation on the deflated training covariances.
        self.component_correlations = list()

    def fit_statistics(self, stats: CCASufficientStatistics):
        """Fit up to C components, deflating the cross-covariance after each.

        At most min(C, d1, d2) components are fit. The fit stops early
        when the final loss of a component is NaN, when its final
        correlation is below correlation_threshold, or when every gate has
        closed. Final values are means over the steps of the last epoch.

        Args:
            stats: Sufficient statistics of the paired training data. For
                in-memory X and Y, use
                CCASufficientStatistics.from_arrays(X, Y).

        Raises:
            ValueError: If C == 1 and the final loss is NaN.
        """
        # A second fit on the same object starts from scratch.
        self.canonical_weight_vectors = None
        self.losses, self.correlations = dict(), dict()
        self.component_correlations = list()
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

            # Deflation with unit-variance variates:
            # Cxy <- Cxy - rho (Cxx a)(Cyy b)^T
            a, b = ai / np.sqrt(va), bi / np.sqrt(vb)
            rho = float(a @ Cxy @ b)
            self.component_correlations.append(rho)
            Cxy = Cxy - rho * np.outer(Cxx @ a, Cyy @ b)

    def _fit_canonical_vector_cov(self, covs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            thetas: Tuple[np.ndarray, np.ndarray], priors: Tuple[np.ndarray, np.ndarray]
            ) -> Tuple[CovarianceSparseCCAComponentModel, List[List[float]], List[List[float]]]:
        """Fit one component (weight vectors and gates) from covariances.

        Args:
            covs: Cxx, Cyy and the deflated Cxy on the training device.
            thetas: Initial weight vectors.
            priors: Initial gate means.

        Returns:
            The single-component model, and per-epoch lists of the loss
            and correlation values of each step.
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
            if abs(last_loss - curr_loss) <= self.tol * abs(curr_loss):
                break
            if np.isnan(curr_loss):
                break
            last_loss = curr_loss

        return model, losses, corrs

    def _cca_initialization(self, Cxx: np.ndarray, Cyy: np.ndarray, Cxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute standard (ridge-regularized) CCA directions.

        Returns:
            Canonical directions of shapes (d1, k) and (d2, k), with
            k = min(d1, d2), ordered by canonical correlation.
        """
        def _chol(C):
            reg = self.ridge * max(np.trace(C) / C.shape[0], np.finfo(float).eps)
            return np.linalg.cholesky(C + reg * np.eye(C.shape[0]))

        Lx, Ly = _chol(Cxx), _chol(Cyy)
        # K = Lx^{-1} Cxy Ly^{-T}
        K = np.linalg.solve(Ly, np.linalg.solve(Lx, Cxy).T).T
        U, _, Vh = np.linalg.svd(K, full_matrices=False)

        A = np.linalg.solve(Lx.T, U)
        B = np.linalg.solve(Ly.T, Vh.T)
        return A / np.linalg.norm(A, axis=0), B / np.linalg.norm(B, axis=0)

    def _estimate_priors(self, Cxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate initial gate means from the cross-covariance.

        Entries of Cxy below its percentile r * 100 are set to 0, and the
        leading singular vectors of the result are taken. Entries of each
        vector below the same percentile of that vector are set to 0, and
        0.5 is added.

        Returns:
            Initial gate means of length d1 and d2.
        """
        priors_cov = np.copy(Cxy)
        thr = np.percentile(priors_cov, self.r)
        priors_cov[priors_cov < thr] = 0

        # Only the leading singular pair is needed. svds returns the first
        # pair of the full SVD and is faster.
        if min(priors_cov.shape) > 2:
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
        """Return the correlation of each fitted component on stats.

        Args:
            stats: Sufficient statistics of the evaluation data, e.g. a
                held-out fold.

        Returns:
            Array of length C', the number of fitted components. A
            component whose variate has zero variance on stats on either
            side (for example, every selected marker constant in the
            held-out fold) gives 0, not nan.

        Raises:
            ValueError: If no component has been fitted.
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
    """Cross-validate a grid of sparsity parameters from per-fold statistics.

    The folds are defined by the caller, e.g. by graph. For each fold, a
    model is fit on the combined statistics of the other folds and
    evaluated on the held-out fold.

    Args:
        fold_stats: K statistics, one per disjoint fold.
        lambdaxs: Sparsity parameters on X.
        lambdays: Sparsity parameters on Y. Every pair (lambdax,
            lambday) is evaluated.
        center: How folds are combined into training statistics, "graph"
            or "global" (see combine_statistics).
        C: Number of components fitted per fold.
        display: Show a progress bar over the parameter pairs.
        dev: Device on which the models are trained.
        **model_kwargs: Passed to StreamingL0SparseCCA.

    Returns:
        A dictionary from (lambdax, lambday) to a dictionary with "corr"
        (held-out correlations of shape (K, C), NaN where a component
        was not fitted), "nnz" (shape (K,), the number of nonzero
        weights on both sides of the first component), and "a" and "b"
        (canonical weight vectors of the fold fits, of shapes (K, C, d1)
        and (K, C, d2), NaN where not fitted). A parameter pair that
        fails on any fold, with a NaN loss or no fitted component, is
        reported and left out.

    Raises:
        ValueError: If there are fewer than two folds.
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
    """Return the structure correlations of each component.

    A structure correlation is the correlation of a variable with the
    canonical variate of its side. Structure correlations are dense and
    stable where the canonical weight vectors are sparse or split among
    correlated variables. For within-graph pooled statistics, they are
    within-graph correlations.

    Args:
        vectors: Canonical weight vectors of shapes (C, d1) and (C, d2).
        stats: Statistics on which the correlations are computed.
        center: If False, use the un-centered second moments (see
            CCASufficientStatistics.covariances).

    Returns:
        Arrays of shape (C, d1) for X and (C, d2) for Y.
    """
    Cxx, Cyy, _ = stats.covariances(center=center)
    out = list()
    for V, Cm in zip(vectors, (Cxx, Cyy)):
        CV = V @ Cm # C x d: cov(variable, variate)
        var_u = np.einsum('cd,cd->c', CV, V)
        out.append(CV / np.sqrt(np.maximum(np.outer(var_u, np.diag(Cm)), np.finfo(float).tiny)))
    return out[0], out[1]

def select_regularization(results: Dict[Tuple[float, float], Dict[str, np.ndarray]], rule: str = "1se") -> Tuple[float, float]:
    """Choose sparsity parameters from cross-validation results.

    The choice uses the held-out correlations of the first component,
    ignoring NaN folds.

    Args:
        results: Output of kfold_cv_from_statistics.
        rule: "max" returns the pair with the highest mean held-out
            correlation. "1se" returns the sparsest pair (largest
            lambdax, then largest lambday) whose mean is within one
            standard error of that maximum. The standard error is that
            of the best pair over its folds. Any value other than "max"
            is treated as "1se".

    Returns:
        The chosen (lambdax, lambday).
    """
    mean = {k: np.nanmean(v["corr"][:, 0]) for k, v in results.items()}
    best = max(mean, key=mean.get)
    if rule == "max":
        return best
    c = results[best]["corr"][:, 0]
    se = np.nanstd(c, ddof=1) / np.sqrt(np.sum(~np.isnan(c)))
    return max((k for k in mean if mean[k] >= mean[best] - se), key=lambda k: (k[0], k[1]))
