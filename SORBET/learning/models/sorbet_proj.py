"""Learned-projection patch model (SGCProjSorbet): SGCSorbet (sorbet_sgc.py) with a learned projection per hop.

Cell embedding: [X | S X T_1 | ... | S^K X T_K] of the standardized cells, S the SGC propagation (`propagation`:
mean over a cell's neighbours, a cell without neighbours keeping its value; or sgconv), K = `hops`, each T_k a learned
in_channel x `hidden` matrix (no bias, no nonlinearity; SGConv, Wu et al. 2019, with one projection per hop, as SIGN,
Frasca et al. 2020). The cell's own markers pass through unprojected, as the input columns of ConvSorbet
([x | h_1 | ... | h_L]); project_input: X T_0 in their place ([X T_0 | S X T_1 | ... | S^K X T_K]).
Everything after it is the shared PatchSorbet's (per-patch statistics mixture, standardization, linear head, readout,
calibration). The S^k X T_k columns, k >= 1, are the graph-derived ones (ablated by forward_full(..., ablate=True)). L2:
l2_penalty on the head's own columns (X or X T_0), conv_l2 (default l2_penalty) on every trained T_k and the head's
graph-derived columns.

The projections are learned, so the model is a ConvSorbet (fit as the learned convolutions: no cached version, epochs
chosen out-of-fold, bn_momentum 1). Diagnostics: proj_init "identity" (T_k = I, hidden = in_channel: the SGCSorbet
columns at the start; created after the head without drawing from torch's generator, so the head's initialization
matches SGCSorbet's), freeze_proj (T_k not trained; with identity, SGCSorbet itself).
"""
from typing import List, Optional, Sequence

import torch
from torch import Tensor
from torch.nn import Linear, Module, ModuleList, Parameter

from .sorbet_sgc import PatchSorbet, operator
from .sorbet_conv import ConvSorbet

class _Identity(Module):
    """A projection initialized to the identity (no draws from torch's generator)
    """
    def __init__(self, n: int):
        super().__init__()
        self.weight = Parameter(torch.eye(n))

    def forward(self, h: Tensor) -> Tensor:
        return h @ self.weight.T

class SGCProjSorbet(ConvSorbet):
    """See module docstring
    """

    def __init__(self,
            in_channel: int,
            hops: int = 2,
            hidden: int = 32,
            propagation: str = "mean",
            proj_init: str = "random",
            freeze_proj: bool = False,
            project_input: bool = False,
            conv_l2: Optional[float] = None,
            stats: List[str] = ["max", "mean", "q90", "q75"],
            learn_mixture: bool = True,
            pool_stats: List[str] = ["mean"],
            readout: str = "marker",
            instance_weight: str = "marker",
            head_clip: float = 5.0,
            bn_momentum: float = 1.0,
            l2_penalty: float = 0.0,
            input_mean: Optional[Sequence[float]] = None,
            input_sd: Optional[Sequence[float]] = None,
            random_seed: Optional[int] = None
            ):
        """
        Args:
            in_channel: number of input features per cell
            hops: K, the propagation steps (K projections; K + 1 with project_input)
            hidden: columns per hop (identity: in_channel)
            propagation: S (mean or sgconv; sorbet_sgc.operator)
            proj_init: random (torch.nn.Linear's) or identity (hidden is then in_channel, whatever is passed);
                freeze_proj: projections not trained (and not penalized)
            project_input: X T_0 in place of X (the own markers projected too)
            conv_l2: L2 of the projections and the graph-derived head columns (None: l2_penalty)
            others: as SGCSorbet
        """
        assert proj_init in ("random", "identity"), f'proj_init: random or identity, not {proj_init}'
        PatchSorbet.__init__(self)
        if random_seed is not None: torch.manual_seed(random_seed)
        identity = proj_init == "identity"
        if identity: hidden = in_channel
        self.conv, self.layers, self.hidden, self.aggr, self.heads = "sgcproj", hops, hidden, "mean", 1
        self.hops, self.propagation, self.proj_init, self.freeze_proj = hops, propagation, proj_init, freeze_proj
        self.project_input = project_input
        n_proj, own = hops + int(project_input), hidden if project_input else in_channel # projections; own columns
        if not identity: self.proj = ModuleList(Linear(in_channel, hidden, bias=False) for _ in range(n_proj))
        self.convs = ModuleList() # ConvSorbet's layers: none
        self.edge_dropout, self.conv_l2 = 0.0, conv_l2
        self._setup(in_channel, 0, stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                n_columns=own + hops * hidden, learn_mixture=learn_mixture, pool_stats=pool_stats)
        if identity: self.proj = ModuleList(_Identity(in_channel) for _ in range(n_proj)) # after the head (SGCSorbet's draws)
        if freeze_proj:
            for p in self.proj.parameters(): p.requires_grad_(False)
        self.graph_mask.zero_(); self.graph_mask[own:] = True # S^k X T_k, k >= 1

    def config(self) -> tuple:
        return ("sgcproj", self.in_channel, self.hops, self.hidden, self.propagation, self.project_input)

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """[X | S X T_1 | ... | S^K X T_K] of the standardized cells (project_input: X T_0 first)
        """
        h = (x - self.input_mean) / self.input_sd
        S = operator(h, edge_index, self.propagation)
        o = int(self.project_input) # index of T_1 in self.proj
        hs = [self.proj[0](h) if o else h]
        for k in range(1, self.hops + 1):
            h = S(h); hs.append(self.proj[k - 1 + o](h))
        return torch.cat(hs, 1)

    def penalty(self) -> Tensor:
        """l2_penalty on the head's own columns, conv_l2 on the trained projections and the head's graph-derived columns
        """
        cl2 = self.l2_penalty if self.conv_l2 is None else self.conv_l2
        w2 = self.head.weight[0] ** 2
        gm = self.graph_mask.to(w2.dtype)
        return self.l2_penalty * ((1 - gm) * w2).sum() + cl2 * (gm * w2).sum() + cl2 * sum((p.weight ** 2).sum() for p in self.proj if p.weight.requires_grad)
