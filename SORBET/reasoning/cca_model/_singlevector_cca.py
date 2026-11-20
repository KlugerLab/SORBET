"""Define the model of a single component of L0-sparse CCA.

Components are fit one after another by streaming.StreamingL0SparseCCA,
which uses the subclass streaming.CovarianceSparseCCAComponentModel.
The notation (X, Y, d1, d2) is defined in SORBET.reasoning.cca_model.

Reimplements, with changes for multiple components:
    Lindenbaum, Salhov, Averbuch, Kluger. "L0-Sparse Canonical
    Correlation Analysis" ICLR (2022).
"""

from typing import Tuple

import numpy as np
import torch
from torch.nn.parameter import Parameter

class SparseCCAComponentModel(torch.nn.Module):
    """Weight vectors and stochastic gates of one sparse CCA component.

    The canonical weight vectors are a = z_x * theta_x and
    b = z_y * theta_y. The gates z are the gate means mu plus Gaussian
    noise of SD sigma, clipped to [0, 1] (the reparameterization trick).
    theta and mu are trained.

    Args:
        lambdas: Sparsity penalties (lambdax, lambday) on the gates of X
            and Y.
        thetas: Initial weight vectors, of length d1 and d2.
        priors: Initial gate means, of length d1 and d2.
        sigma: SD of the Gaussian noise added to the gate means.
        device: Device of the parameters.
        dtype: Data type of the parameters.
    """
    def __init__(self, lambdas: Tuple[float, float], thetas: Tuple[np.ndarray, np.ndarray], 
            priors: Tuple[np.ndarray, np.ndarray], sigma: float, device = None, dtype = None):
        super().__init__()
        
        factory_kwargs = {'device': device, 'dtype': dtype}

        self.lambdax, self.lambday = lambdas
        self.orth_lambda = max(max(lambdas), 1)

        self.mux = Parameter(torch.tensor(priors[0], **factory_kwargs), requires_grad=True) 
        self.muy = Parameter(torch.tensor(priors[1], **factory_kwargs), requires_grad=True)

        self.sigmax = torch.tensor(sigma * np.ones_like(priors[0]), requires_grad=False, **factory_kwargs)
        self.sigmay = torch.tensor(sigma * np.ones_like(priors[1]), requires_grad=False, **factory_kwargs)
        self.sigma = sigma
        
        self.thetax = Parameter(torch.tensor(thetas[0], **factory_kwargs), requires_grad=True)
        self.thetay = Parameter(torch.tensor(thetas[1], **factory_kwargs), requires_grad=True)
        
        # Constant tensors used to clip the gates to [0, 1].
        self.onesx = torch.tensor(np.ones_like(priors[0]), requires_grad=False, **factory_kwargs)
        self.zerosx = torch.tensor(np.zeros_like(priors[0]), requires_grad=False, **factory_kwargs)
        self.onesy = torch.tensor(np.ones_like(priors[1]), requires_grad=False, **factory_kwargs)
        self.zerosy = torch.tensor(np.zeros_like(priors[1]), requires_grad=False, **factory_kwargs)
    
    def sample_bernoulli(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample the relaxed gates.

        Each gate is its mean plus Gaussian noise of SD sigma, clipped to
        [0, 1].

        Returns:
            The gates of X and of Y, of length d1 and d2.
        """
        zx = torch.add(self.mux, torch.normal(self.zerosx, self.sigmax))
        zy = torch.add(self.muy, torch.normal(self.zerosy, self.sigmay))
        
        zx_thr = torch.max(self.zerosx, torch.min(zx, self.onesx))
        zy_thr = torch.max(self.zerosy, torch.min(zy, self.onesy))

        return zx_thr, zy_thr

    def forward(self, X: torch.tensor, Y: torch.tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample the gates and return the correlation on raw data.

        The correlation is sum(Xa * Yb) / (|Xa| |Yb|), without centering.
        It is the Pearson correlation of the canonical variates only if
        the columns of X and Y are already centered. This method is
        overridden by streaming.CovarianceSparseCCAComponentModel, the
        only subclass in use, which evaluates the correlation from
        covariance matrices instead.

        Args:
            X: Tensor of shape (n, d1).
            Y: Tensor of shape (n, d2).

        Returns:
            The correlation and the gated weight vectors a (length d1)
            and b (length d2).
        """
        zx, zy = self.sample_bernoulli()

        ai = (zx * self.thetax).reshape(-1)
        Xi = X @ ai
        Xi_norm = torch.linalg.vector_norm(Xi) 

        bi = (zy * self.thetay).reshape(-1)
        Yi = Y @ bi
        Yi_norm = torch.linalg.vector_norm(Yi) 

        corr = torch.divide(torch.sum(torch.multiply(Xi, Yi)), torch.multiply(Xi_norm, Yi_norm))

        return corr, ai, bi
    
    def get_loss_function(self, corr: torch.tensor, ai: torch.tensor, bi: torch.tensor) -> torch.Tensor:
        """Return the loss of one component: -corr plus the sparsity penalty.

        The penalty is lambdax * sum_j Phi(mux_j / sigma) plus the same
        term for Y, where Phi is the standard normal distribution
        function. Phi(mu / sigma) is the probability that a gate is open.
        The penalty against earlier components is added by
        streaming.CovarianceSparseCCAComponentModel.

        Args:
            corr: Current correlation estimate.
            ai: Weight vector of X, of length d1. Not used here.
            bi: Weight vector of Y, of length d2. Not used here.

        Returns:
            The loss as a scalar tensor.
        """
        # Sparsity penalty:
        sparse_pen = torch.multiply(torch.sum(0.5 - torch.multiply(torch.special.erf(-1 * torch.divide(self.mux, (np.sqrt(2) * self.sigma))), 0.5)), self.lambdax)
        sparse_pen += torch.multiply(torch.sum(0.5 - torch.multiply(torch.special.erf(-1 * torch.divide(self.muy, (np.sqrt(2) * self.sigma))), 0.5)), self.lambday) 

        loss_fn = torch.multiply(-1, corr) + sparse_pen
        return loss_fn

    def get_canonical_weight_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the current canonical weight vectors without gate noise.

        The gates are set to their means, clipped to [0, 1].

        Returns:
            Two arrays, a of length d1 and b of length d2.
        """
        mux = self.mux.detach().cpu().numpy()
        muy = self.muy.detach().cpu().numpy()

        mux_thr = np.maximum(np.zeros_like(mux), np.minimum(np.ones_like(mux), mux))
        muy_thr = np.maximum(np.zeros_like(muy), np.minimum(np.ones_like(muy), muy))

        ai = np.multiply(mux_thr, self.thetax.detach().cpu().numpy())
        bi = np.multiply(muy_thr, self.thetay.detach().cpu().numpy())

        return ai, bi
