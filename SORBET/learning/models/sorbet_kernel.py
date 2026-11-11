"""Distance-kernel patch model (KernelSorbet): SGCSorbet (sorbet_sgc.py) with the neighbour propagation replaced by
Gaussian distance-kernel means of the cells at fixed bandwidths. The screens' kern model (bandwidths 10 /
25 / 60 um).

Cell embedding: [x | K_1 x | ... | K_k x] of the standardized cells, K_b the row-normalized weights exp(-d^2 / 2 b^2)
over the other cells within `radius` um (default 2 x the largest bandwidth) of the same graph; a cell without any keeps
its value. The neighbours come from the coordinates, not the cell graph: the HierarchicalGraphs dataset must carry them
(graphs.with_positions = True; hierarchy["pos"]). Everything after the cell embedding is the shared PatchSorbet's (sorbet_sgc.py; the kernel
columns are the graph-derived, ablated ones).

The neighbour search runs on the CPU (scipy) for every batch; KernelSorbet is the reference (and inference) model, and
KernelSorbetFast (sorbet_kernel_fast.py) computes each graph's statistics once.
"""
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from .sorbet_sgc import PatchSorbet

def kernel_columns(z: Tensor, pos: Tensor, batch: Optional[Tensor], bandwidths: List[float], radius: float) -> Tensor:
    """[z | K_1 z | ... | K_k z] (see module docstring); pos: cells x 2 (um); batch: cell -> graph (None: one graph)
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
    """See module docstring
    """
    cache_cells = True # SGCStatisticsCache keeps the cell embedding per graph (the neighbour search once per graph)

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
            random_seed: Optional[int] = None
            ):
        """
        Args:
            in_channel: number of input features per cell
            bandwidths: Gaussian bandwidths (um), one block of kernel means each
            radius: neighbour radius (um; None: 2 x the largest bandwidth)
            others: as SGCSorbet
        """
        super().__init__()
        if random_seed is not None: torch.manual_seed(random_seed)
        assert len(bandwidths) > 0 and min(bandwidths) > 0, 'bandwidths: at least one, positive'
        self.bandwidths = [float(b) for b in bandwidths]
        self.radius = float(radius) if radius is not None else 2 * max(self.bandwidths)
        self.hops, self.propagation = 0, "kernel"
        self._setup(in_channel, len(self.bandwidths), stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                learn_mixture=learn_mixture, pool_stats=pool_stats)

    def config(self) -> tuple:
        return ("kernel", self.in_channel, tuple(self.bandwidths), self.radius)

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """[x | K_1 x | ... | K_k x] of the standardized cells (edge_index unused)
        """
        assert pos is not None, 'KernelSorbet: needs the cell coordinates (HierarchicalGraphs.with_positions = True)'
        return kernel_columns((x - self.input_mean) / self.input_sd, pos, batch, self.bandwidths, self.radius)

    def get_cell_embedding(self, x, edge_index, batch, pos=None):
        """See base.py for specification; needs pos (cells x 2, um)
        """
        return self.cell_columns(x, edge_index, batch, pos)
