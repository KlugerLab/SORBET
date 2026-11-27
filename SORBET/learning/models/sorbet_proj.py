"""Define the learned-projection patch model.

SGCProjSorbet is SGCSorbet (sorbet_sgc.py) with a learned projection per
hop.

Cell embedding:
    The embedding is [X | S X T_1 | ... | S^K X T_K] of the standardized
    cells. S is the SGC propagation (propagation "mean", the mean over a
    cell's neighbors where a cell without neighbors keeps its value, or
    "sgconv") and K = hops. Each T_k is a learned in_channel x hidden
    matrix without bias or nonlinearity. This is SGConv (Wu et al. 2019)
    with one projection per hop, as in SIGN (Frasca et al. 2020).

    The cell's own markers pass through unprojected, like the input columns
    of ConvSorbet ([x | h_1 | ... | h_L]). With project_input, X T_0 takes
    their place: [X T_0 | S X T_1 | ... | S^K X T_K].

    Everything after the embedding is that of the shared PatchSorbet
    (per-patch statistics mixture, standardization, linear head, readout,
    calibration). The S^k X T_k columns, k >= 1, are the graph-derived
    ones, ablated by forward_full(..., ablate=True).

Regularization:
    l2_penalty acts on the head's own columns (X or X T_0). conv_l2
    (default l2_penalty) acts on every trained T_k and on the head's
    graph-derived columns.

Training:
    The projections are learned, so the model is a ConvSorbet and is fitted
    like the learned convolutions: no cached version, epochs chosen
    out-of-fold, and bn_momentum 1 by default.

Diagnostics:
    proj_init "identity" sets T_k = I and hidden = in_channel, which gives
    the columns of SGCSorbet at the start. The identity projections are
    created after the head and without drawing from torch's generator, so
    the initialization of the head matches that of SGCSorbet.

    freeze_proj leaves the T_k untrained. With identity projections and
    conv_l2 None, the frozen model has the columns, head and penalty of
    SGCSorbet with the same hops and propagation. It is SGCSorbet itself
    only when bn_momentum is also set to 0.1, the default of SGCSorbet (the
    default here is 1.0).
"""
from typing import List, Optional, Sequence

import torch
from torch import Tensor
from torch.nn import Linear, Module, ModuleList, Parameter

from .sorbet_sgc import PatchSorbet, operator
from .sorbet_conv import ConvSorbet

class _Identity(Module):
    """Projection initialized to the identity.

    It makes no draws from torch's generator.
    """
    def __init__(self, n: int):
        super().__init__()
        self.weight = Parameter(torch.eye(n))

    def forward(self, h: Tensor) -> Tensor:
        """Return h multiplied by the transposed weight."""
        return h @ self.weight.T

class SGCProjSorbet(ConvSorbet):
    """Score tissue patches with a learned projection of each graph hop.

    The module docstring describes the model.

    Args:
        in_channel: Number of input features per cell.
        hops: Number of propagation steps K. There are K projections, or
            K + 1 with project_input.
        hidden: Number of columns per hop. With identity projections it is
            in_channel, whatever is passed.
        propagation: Propagation S, "mean" or "sgconv" (see
            sorbet_sgc.operator).
        proj_init: "random" (the initialization of torch.nn.Linear) or
            "identity".
        freeze_proj: Do not train the projections. Frozen projections are
            not penalized.
        project_input: Use X T_0 in place of X, so the own markers are
            projected too.
        conv_l2: L2 penalty of the projections and of the head's
            graph-derived columns. None uses l2_penalty.
        stats, learn_mixture, pool_stats, readout, instance_weight,
            head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
            random_seed, reweight, reweight_hidden: As SGCSorbet.
            bn_momentum defaults to 1.0 here.

    Raises:
        AssertionError: If proj_init is unknown, or an argument shared
            with SGCSorbet is invalid.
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
            random_seed: Optional[int] = None,
            reweight: str = "none",
            reweight_hidden: int = 8
            ):
        assert proj_init in ("random", "identity"), f'proj_init: random or identity, not {proj_init}'
        PatchSorbet.__init__(self)
        if random_seed is not None: torch.manual_seed(random_seed)
        identity = proj_init == "identity"
        if identity: hidden = in_channel
        self.conv, self.layers, self.hidden, self.aggr, self.heads = "sgcproj", hops, hidden, "mean", 1
        self.hops, self.propagation, self.proj_init, self.freeze_proj = hops, propagation, proj_init, freeze_proj
        self.project_input = project_input
        # Number of projections and number of own columns.
        n_proj, own = hops + int(project_input), hidden if project_input else in_channel
        if not identity: self.proj = ModuleList(Linear(in_channel, hidden, bias=False) for _ in range(n_proj))
        self.convs = ModuleList() # ConvSorbet's layers: none
        self.edge_dropout, self.conv_l2 = 0.0, conv_l2
        self._setup(in_channel, 0, stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                n_columns=own + hops * hidden, learn_mixture=learn_mixture, pool_stats=pool_stats, reweight=reweight, reweight_hidden=reweight_hidden)
        # Created after the head, so the head's draws match SGCSorbet's.
        if identity: self.proj = ModuleList(_Identity(in_channel) for _ in range(n_proj))
        if freeze_proj:
            for p in self.proj.parameters(): p.requires_grad_(False)
        # The graph-derived columns are S^k X T_k, k >= 1.
        self.graph_mask.zero_(); self.graph_mask[own:] = True

    def config(self) -> tuple:
        """Return the projection family and the embedding settings.

        The tuple holds the family, input width, hop count, per-hop width,
        propagation and input projection flag.
        """
        return ("sgcproj", self.in_channel, self.hops, self.hidden, self.propagation, self.project_input)

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """Return own-cell features followed by one projected block per hop.

        The first block is the standardized input X (in_channel columns),
        or X T_0 (hidden columns) with project_input. Each subsequent block
        is S^k X T_k and has hidden columns.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Unused.
            pos: Unused.

        Returns:
            Tensor of shape (n_cells, self.F).

        Raises:
            ValueError: If the propagation is unknown.
        """
        h = (x - self.input_mean) / self.input_sd
        S = operator(h, edge_index, self.propagation)
        o = int(self.project_input) # index of T_1 in self.proj
        hs = [self.proj[0](h) if o else h]
        for k in range(1, self.hops + 1):
            h = S(h); hs.append(self.proj[k - 1 + o](h))
        return torch.cat(hs, 1)

    def penalty(self) -> Tensor:
        """Return the L2 penalty of the head and the trained projections.

        l2_penalty acts on the head's own columns. conv_l2 acts on the
        trained projections and on the head's graph-derived columns.
        """
        cl2 = self.l2_penalty if self.conv_l2 is None else self.conv_l2
        w2 = self.head.weight[0] ** 2
        gm = self.graph_mask.to(w2.dtype)
        return self.l2_penalty * ((1 - gm) * w2).sum() + cl2 * (gm * w2).sum() + cl2 * sum((p.weight ** 2).sum() for p in self.proj if p.weight.requires_grad)
