"""Define the L0-sparse CCA model class and its saving and loading.

L0SparseCCA holds the parameters, the fitted components, the transform
and the fit plots. The fit is in streaming.StreamingL0SparseCCA, which
works from sufficient statistics, and the single-component model is in
_singlevector_cca. The notation (X, Y, d1, d2) is defined in
SORBET.reasoning.cca_model.

Reimplements, with changes for multiple components:
    Lindenbaum, Salhov, Averbuch, Kluger. "L0-Sparse Canonical
    Correlation Analysis" ICLR (2022).
"""
import pickle
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch


class L0SparseCCA:
    """Parameters, components, transform and fit plots of L0-sparse CCA.

    The model is fitted by its subclass,
    streaming.StreamingL0SparseCCA.fit_statistics. After fitting,
    canonical_weight_vectors is a tuple (a, b) of arrays with shapes
    (n_components, d1) and (n_components, d2). It is None before.

    Args:
        C: Number of components to fit.
        lambdas: Sparsity penalties (lambdax, lambday) for X and Y.
        ds: Dimensions (d1, d2) of X and Y.
        priors: Initial gate means. None estimates them from the
            thresholded cross-covariance
            (StreamingL0SparseCCA._estimate_priors).
        sigma: SD of the Gaussian noise added to the gate means in the
            reparameterization trick.
        r: Sparsity fraction of the estimated priors. Entries of the
            cross-covariance and of its leading singular vectors below
            the percentile r * 100 are set to 0.
        optimizer: Optimizer class used for training.
        display: Show a progress bar during training.
        correlation_threshold: No further component is added once the
            final correlation of a component is below this value. None
            or 0 sets no threshold.
        learning_rate: Step size of the optimizer.
        max_iters: Maximum number of training epochs per component.
        tol: Relative tolerance. A fit stops when the loss changes by at
            most tol * |loss| between epochs.
        dev: Device on which the model is trained.
    """
    def __init__(self, C: Optional[int], lambdas: Tuple[float, float], ds: Tuple[int, int], 
            priors: Optional[Tuple[np.ndarray, np.ndarray]] = None, sigma: Optional[float] = 1e-1, r: Optional[float] = 0.25,
            optimizer: Optional[torch.optim.Optimizer] = torch.optim.Adam, display: Optional[bool] = True, correlation_threshold: Optional[int] = None, 
            learning_rate: Optional[float] = 1e-3, max_iters: Optional[int] = 250, tol: Optional[float] = 1e-10,
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ):
        # Canonical Vectors Initialization:
        self.C = C
        self.canonical_weight_vectors = None
        
        # Model Prior Initialization:
        self.d1, self.d2 = ds
        self.priors_in = priors
        self.r = r * 100

        self.lambdas = lambdas
        self.sigma = sigma

        # Model Learning / Fitting Parameters:
        self.optimizer_class = optimizer
        self.LR = learning_rate
        self.maxiters = max_iters
        self.tol = tol
        self.dev = dev
        self.display = display
        
        # Model Fitting Checks:
        self.losses = dict() 
        self.correlations = dict() 
        self.correlation_threshold = correlation_threshold if correlation_threshold else -1

    def _update_canonical_vector(self, ai: np.ndarray, bi: np.ndarray, Ci: int):
        """Append the canonical weight vectors of one component.

        Args:
            ai: Weight vector of X, of length d1.
            bi: Weight vector of Y, of length d2.
            Ci: Zero-based index of the component. It must equal the
                number of components already stored.
        """
        if self.canonical_weight_vectors is None:
            self.canonical_weight_vectors = (ai[np.newaxis,:], bi[np.newaxis,:])
        else:
            a, b = self.canonical_weight_vectors
            a, b = np.vstack([a, ai]), np.vstack([b, bi])

            assert a.shape[0] == (Ci + 1)
            assert b.shape[0] == (Ci + 1)
            
            self.canonical_weight_vectors = (a, b)
    
    def transform(self, X, Y) -> Tuple[np.ndarray, np.ndarray]:
        """Project paired observations onto the fitted canonical components.

        Args:
            X: First input matrix with shape (n_observations, d1).
            Y: Second input matrix with shape (n_observations, d2).

        Returns:
            The canonical variates of X and Y, each with shape
            (n_observations, n_fitted_components).

        Raises:
            ValueError: If no canonical components have been fitted.
        """
        if self.canonical_weight_vectors is None:
            raise ValueError("Attempting to transform inputs prior to fitting model. Default canonical weight vectors are not assumed.")
        
        a,b = self.canonical_weight_vectors
        Xt = X @ a.T
        Yt = Y @ b.T

        return Xt, Yt
       
    def plot_fit(self, figsize: Optional[Tuple[int,int]] = (9, 3.4), fpath: Optional[str] = None, axes: Optional[plt.axis] = None) -> Optional[plt.figure]:
        """Plot the loss and in-sample correlation of each fitted component.

        For each component, the line is the mean over the steps of each
        epoch and the band is +- 1 SD over those steps.

        Args:
            figsize: Size of the created figure. Ignored if axes is
                passed.
            fpath: Optional path to save the figure to.
            axes: Two axes, for the loss and for the correlation.

        Returns:
            The created figure if axes is not passed, otherwise None.
        """
        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
            return_fig = True
        else:
            fig, return_fig = axes[0].figure, False

        colors = _FIT_COLORS
        for ax, curves in ((axes[0], self.losses), (axes[1], self.correlations)):
            for k, (ci, li) in enumerate(sorted(curves.items(), key=lambda t: t[0])):
                v = np.array(li, dtype=float).reshape(len(li), -1)
                m, sd, xs = v.mean(1), v.std(1), np.arange(1, len(v) + 1)
                col = colors[k % len(colors)]
                ax.plot(xs, m, color=col, lw=1.2, label=f'C{ci + 1}')
                ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.2, lw=0)
            ax.grid(True, color='0.88', lw=0.6); ax.set_axisbelow(True)
            for sp in ax.spines.values(): sp.set_visible(True); sp.set_color('0.3'); sp.set_linewidth(0.8)
            ax.set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[1].set_ylabel("Correlation (in sample)")
        axes[1].set_ylim(-0.025, 1.025)
        axes[1].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1.0))

        if fpath is not None:
            fig.savefig(fpath, bbox_inches='tight', dpi=300)

        if return_fig:
            return fig

# Colors of the components in plot_fit, based on GeoDataViz. Red / blue
# (labels) and purple / green (signs) are left out.
_FIT_COLORS = ['#26323A', '#F28522', '#FFC61E', '#A6761D', '#8C9BA5', '#B38600', '#F8C08F', '#5C4A1E']

def save_cca_model(model: L0SparseCCA, fpath: str):
    """Save a fitted CCA model (its class name and attributes) with pickle.

    Reload the file with load_cca_model.

    Args:
        model: Sparse CCA model to save.
        fpath: Output file path.
    """
    init_dict = {'C': model.C, 'lambdas': model.lambdas, 'ds': [model.d1, model.d2], 'class': type(model).__name__}
    with open(fpath, 'wb+') as ofile:
        pickle.dump([init_dict, model.__dict__], ofile)

def load_cca_model(fpath: str) -> L0SparseCCA:
    """Load a CCA model saved with save_cca_model.

    The model is restored as its saved class. That is
    StreamingL0SparseCCA, or L0SparseCCA for a file that does not record
    the class.

    Args:
        fpath: Path of the saved model.
    """
    with open(fpath, 'rb') as ifile:
        init_args, state_dict = pickle.load(ifile)
    cls = L0SparseCCA
    if init_args.get('class') == 'StreamingL0SparseCCA':
        from .streaming import StreamingL0SparseCCA as cls
    model = cls.__new__(cls)
    model.__dict__ = state_dict
    return model
