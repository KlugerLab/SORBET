"""Define the distance-kernel patch model.

KernelSorbet is SGCSorbet (sorbet_sgc.py) with the neighbor propagation
replaced by Gaussian distance-kernel means of the cells at fixed
bandwidths.

Cell embedding:
    The embedding is [x | K_1 x | ... | K_k x] of the standardized cells.
    K_b holds the row-normalized weights exp(-d^2 / (2 b^2)) over the other
    cells of the same graph within radius micrometers (default: twice the
    largest bandwidth). A cell without such cells keeps its value. The
    neighbors come from the coordinates, not from the cell graph, so the
    HierarchicalGraphs dataset must carry them (with_positions = True,
    hierarchy["pos"]).

    Everything after the cell embedding is that of the shared PatchSorbet
    (sorbet_sgc.py). The kernel columns are the graph-derived ones, ablated
    by forward_full(..., ablate=True).

The neighbor search runs on the CPU (scipy) for every batch. KernelSorbet
is the reference and inference model. KernelSorbetFast
(sorbet_kernel_fast.py) computes the statistics of each graph once.
"""
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from .sorbet_sgc import PatchSorbet

def kernel_columns(z: Tensor, pos: Tensor, batch: Optional[Tensor], bandwidths: List[float], radius: float) -> Tensor:
    """Return [z | K_1 z | ... | K_k z] (see the module docstring).

    Args:
        z: Standardized cell features, shape (n_cells, n_features).
        pos: Cell coordinates in micrometers, shape (n_cells, 2).
        batch: Graph index of each cell, shape (n_cells,). None treats all
            cells as one graph.
        bandwidths: Gaussian bandwidths in micrometers.
        radius: Neighbor radius in micrometers.

    Returns:
        Tensor of shape (n_cells, n_features * (1 + len(bandwidths))) on
        the device of z. A cell whose kernel weights sum to 0 keeps its
        value in that block.
    """
    from scipy.spatial import cKDTree
    P = pos.detach().cpu().double().numpy()
    g = np.zeros(len(P), dtype=np.int64) if batch is None else batch.detach().cpu().numpy()
    ii, jj = list(), list()
    for k in np.unique(g):
        idx = np.where(g == k)[0]
        pairs = cKDTree(P[idx]).query_pairs(radius, output_type='ndarray')
        ii.append(idx[np.concatenate([pairs[:, 0], pairs[:, 1]])]); jj.append(idx[np.concatenate([pairs[:, 1], pairs[:, 0]])])
    i, j = np.concatenate(ii), np.concatenate(jj)
    d2 = ((P[i] - P[j]) ** 2).sum(1)
    n, hs = len(P), [z]
    for b in bandwidths:
        w = np.exp(-d2 / (2 * b * b))
        tot = np.bincount(i, weights=w, minlength=n)
        keep = w > 0
        A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([i[keep], j[keep]])), torch.from_numpy(w[keep] / tot[i[keep]]).to(z.dtype),
                (n, n)).coalesce().to(z.device)
        iso = torch.from_numpy(tot <= 0).to(z.device)
        hs.append(torch.where(iso[:, None], z, torch.sparse.mm(A, z)))
    return torch.cat(hs, 1)

class KernelSorbet(PatchSorbet):
    """Score tissue patches with Gaussian distance-kernel means of the cells.

    The module docstring describes the model.

    Args:
        in_channel: Number of input features per cell.
        bandwidths: Gaussian bandwidths in micrometers. Each gives one
            block of kernel means.
        radius: Neighbor radius in micrometers. None uses twice the largest
            bandwidth.
        stats, learn_mixture, pool_stats, readout, instance_weight,
            head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
            random_seed, reweight, reweight_hidden: As SGCSorbet.

    Raises:
        AssertionError: If bandwidths is empty or has a value <= 0, or an
            argument shared with SGCSorbet is invalid.
    """
    # SGCStatisticsCache keeps the cell embedding per graph, so the neighbor
    # search runs once per graph.
    cache_cells = True

    def __init__(self,
            in_channel: int,
            bandwidths: List[float] = [10.0, 25.0, 60.0],
            radius: Optional[float] = None,
            stats: List[str] = ["max", "mean", "q90", "q75"],
            learn_mixture: bool = True,
            pool_stats: List[str] = ["mean"],
            readout: str = "marker",
            instance_weight: str = "marker",
            head_clip: float = 5.0,
            bn_momentum: float = 0.1,
            l2_penalty: float = 0.0,
            input_mean: Optional[Sequence[float]] = None,
            input_sd: Optional[Sequence[float]] = None,
            random_seed: Optional[int] = None,
            reweight: str = "none",
            reweight_hidden: int = 8
            ):
        super().__init__()
        if random_seed is not None: torch.manual_seed(random_seed)
        assert len(bandwidths) > 0 and min(bandwidths) > 0, 'bandwidths: at least one, positive'
        self.bandwidths = [float(b) for b in bandwidths]
        self.radius = float(radius) if radius is not None else 2 * max(self.bandwidths)
        self.hops, self.propagation = 0, "kernel"
        self._setup(in_channel, len(self.bandwidths), stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                learn_mixture=learn_mixture, pool_stats=pool_stats, reweight=reweight, reweight_hidden=reweight_hidden)

    def config(self) -> tuple:
        """Return the kernel family, input width, bandwidths and radius."""
        return ("kernel", self.in_channel, tuple(self.bandwidths), self.radius)

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """Return [x | K_1 x | ... | K_k x] of the standardized cells.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Unused.
            batch: Optional graph index of each cell, shape (n_cells,).
            pos: Cell coordinates in micrometers, shape (n_cells, 2).

        Returns:
            Tensor of shape (n_cells, self.F).

        Raises:
            AssertionError: If pos is None.
        """
        assert pos is not None, 'KernelSorbet: needs the cell coordinates (HierarchicalGraphs.with_positions = True)'
        return kernel_columns((x - self.input_mean) / self.input_sd, pos, batch, self.bandwidths, self.radius)
