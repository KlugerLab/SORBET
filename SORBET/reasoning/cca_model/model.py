"""The L0 sparse CCA model class (parameters, components, transform, fit plots) and its saving / loading; the fit is in
streaming.py (StreamingL0SparseCCA, from sufficient statistics) and the single-component model in _singlevector_cca.py.

For documentation, we consider CCA between two datasets, X and Y, of shared first dimension, (n x d1) and (n x d2), respectively.

Reimplements (and modifies for multiple components):
    Lindenbaum, Salhov, Averbauch, Kluger. "L0-Sparse Canonical Correlation Analysis" ICLR (2023).
"""
import pickle
from typing import Optional, Tuple, List, Dict
from collections import defaultdict
from itertools import product, chain
from tqdm import tqdm as tqdm

import numpy as np
import matplotlib.pyplot as plt

import torch


class L0SparseCCA:
    """The L0 sparse CCA model's parameters, components, transform and fit plots; fitted by its streaming subclass
    (streaming.StreamingL0SparseCCA.fit_statistics). The original mini-batch fit (sklearn CCA initialization, data
    loaders) is in archive/sorbet_legacy/reasoning_2026-11-05/cca_model_legacy/
    """
    def __init__(self, C: Optional[int], lambdas: Tuple[float, float], ds: Tuple[int, int], 
            priors: Optional[Tuple[np.ndarray, np.ndarray]] = None, sigma: Optional[float] = 1e-1, r: Optional[float] = 0.25,
            optimizer: Optional[torch.optim.Optimizer] = torch.optim.Adam, display: Optional[bool] = True, correlation_threshold: Optional[int] = None, 
            learning_rate: Optional[float] = 1e-3, max_iters: Optional[int] = 250, tol: Optional[float] = 1e-10, batch_size: Optional[int] = 4096,
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ):
        """
        Args:
            C: number of canonical vectors to compute for each value
            lambdas: tuple of regularizaton parameters for the input and output values, respectively 
            ds: tuple of dimensions of the input data
            priors: priors over the computed canonical vectors. Estimated using CCA or PCA (see the fit function) 
            sigma: width of probability model used in reparametrization trick  
            r: sparsity fraction parameter applied to priors  
            optimizer: choice of optimizer used to train models
            display: display training progressbar 
            correlation_threshold: minimum threshold for correlation to reach
            learning_rate: step size for each training step
            max_iters: maximum number of training iterations
            tol: tolerance for training loss changes
            batch_size: batch size used in training model 
            dev: device on which the CCA model is trained
        """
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
        self.batch_size = batch_size
        self.dev = dev
        self.display = display
        
        # Model Fitting Checks:
        self.losses = dict() 
        self.correlations = dict() 
        self.correlation_threshold = correlation_threshold if correlation_threshold else -1

    def _update_canonical_vector(self, ai: np.ndarray, bi: np.ndarray, Ci: int):
        """
        A setter method for updating the saved canonical vectors

        Args:
            ai: a length d1 array representing the new canonical vectors associated to the X1 data
            bi: a length d2 array representing the new canonical vectors associated to the X2 data
            Ci: the index of the saved canonical vectors (zero-indexed) 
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
        """A transform method similar to sklearn's transform methods.
        Transforms the inputs (X and Y) into the shared C-dimensional space.

        NOTE: Requires a previous call to a fit method to have a trained model.

        Args:
            X: an (d1 x n) dataset
            Y: an (d2 x n) dataset

        Returns:
            Two (C x n) matrices transformed into the shared, canonical space. Associated with X and Y, respectively.
        """
        if self.canonical_weight_vectors is None:
            raise ValueError("Attempting to transform inputs prior to fitting model. Default canonical weight vectors are not assumed.")
        
        a,b = self.canonical_weight_vectors
        Xt = X @ a.T
        Yt = Y @ b.T

        return Xt, Yt
       
    def plot_fit(self, figsize: Optional[Tuple[int,int]] = (9, 3.4), fpath: Optional[str] = None, axes: Optional[plt.axis] = None) -> Optional[plt.figure]:
        """Plots the fit of the CCA model: per component (C1, C2, ...), the mean loss and in-sample correlation of each
        epoch with a +- sd band over the epoch's steps (boxed axes, grey grid, legend right of the axes).

        Args:
            figsize: An optional argument defining the size of a figure. Ignored if axes is passed.
            fpath: An optional argument defining a location to save figures to.
            axes: List of two axes to plot the loss and correlation functions, respectively.

        Returns:
            Returns the created figure if axes is not passed. Otherwise, no returned value.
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

_FIT_COLORS = ['#26323A', '#F28522', '#FFC61E', '#A6761D', '#8C9BA5', '#B38600', '#F8C08F', '#5C4A1E'] # GeoDataViz-based; red / blue (labels) and purple / green (signs) left out

def save_cca_model(model: L0SparseCCA, fpath: str):
    """Saves a fit CCA model (its class and attributes). Reload using load_cca_model.

    Args:
        model: Sparse CCA model to save.
        fpath: filepath where CCA model is to be saved
    """
    init_dict = {'C': model.C, 'lambdas': model.lambdas, 'ds': [model.d1, model.d2], 'class': type(model).__name__}
    with open(fpath, 'wb+') as ofile:
        pickle.dump([init_dict, model.__dict__], ofile)

def load_cca_model(fpath: str) -> L0SparseCCA:
    """Returns a previously fit CCA model (save_cca_model), as its saved class (StreamingL0SparseCCA, or L0SparseCCA
    for files written before the class was saved)

    Args:
        fpath: file where CCA model was previously saved.
    """
    with open(fpath, 'rb') as ifile:
        init_args, state_dict = pickle.load(ifile)
    cls = L0SparseCCA
    if init_args.get('class') == 'StreamingL0SparseCCA':
        from .streaming import StreamingL0SparseCCA as cls
    model = cls.__new__(cls)
    model.__dict__ = state_dict
    return model
