"""Define the learned-convolution patch models.

ConvSorbet is SGCSorbet (sorbet_sgc.py) with the parameter-free propagation
replaced by learned message-passing layers on the cell graph. Everything
after the cell embedding (per-patch statistics mixture, standardization,
linear head, readout, calibration) is that of the shared PatchSorbet
(sorbet_sgc.py).

Cell embedding:
    The embedding is [x | h_1 | ... | h_L] of the standardized cells
    (jumping connections), where h_l = GELU(conv_l(dropout(h_{l-1}))) has
    hidden channels. conv is one of:

        sage   SAGEConv (Hamilton et al. 2017), with the neighbor
               aggregation aggr (mean, max or meanmax).
        gcn    GCNConv (Kipf & Welling 2017), symmetric normalization with
               self-loops.
        gin    GINConv (Xu et al. 2019), with the MLP Linear-GELU-Linear
               and a learned epsilon.
        gat    GATConv (Velickovic et al. 2018), with heads heads of
               hidden / heads channels, concatenated.
        gatv2  GATv2Conv (Brody et al. 2022), as gat.

    Edge dropout (edge_dropout) is applied per training step to undirected
    edges. The conv columns are the graph-derived ones, ablated by
    forward_full(..., ablate=True).

Regularization:
    l2_penalty acts on the head's input columns. conv_l2 (default
    l2_penalty) acts on the conv weights (all parameters with >= 2
    dimensions) and on the head's conv columns.

Training:
    The embedding has learned weights, so there is no cached version. Train
    with SORBET.learning.train_hierarchical.train_hierarchical_model or
    SORBET.learning.train_sgc.fit_sgc_crossfit. Use select_epochs with the
    latter, because learned layers overfit small cohorts within few epochs.
    bn_momentum defaults to 1. The running statistics of the
    standardization are then those of the last training step, which is
    unbiased at early checkpoints.

SAGEPatchSorbet, GCNPatchSorbet, GINPatchSorbet, GATPatchSorbet and
GATv2PatchSorbet are explicit subclasses with conv fixed.
"""
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Dropout, Linear, ModuleList, Sequential, GELU
from torch_geometric.nn import SAGEConv, GCNConv, GINConv, GATConv, GATv2Conv
from torch_geometric.utils import dropout_edge

from .sorbet_sgc import PatchSorbet

_AGGR = {"mean": "mean", "max": "max", "meanmax": ["mean", "max"]}

def conv_layer(conv: str, i: int, o: int, aggr: str = "mean", heads: int = 4):
    """Return one message-passing layer.

    Args:
        conv: Layer type, "sage", "gcn", "gin", "gat" or "gatv2" (see the
            module docstring).
        i: Number of input channels.
        o: Number of output channels.
        aggr: Neighbor aggregation of sage, "mean", "max" or "meanmax".
        heads: Attention heads of gat and gatv2.

    Raises:
        AssertionError: If o is not a multiple of heads for gat or gatv2.
        KeyError: If aggr is unknown for sage.
        ValueError: If conv is unknown.
    """
    if conv == "sage": return SAGEConv(i, o, aggr=_AGGR[aggr])
    if conv == "gcn": return GCNConv(i, o)
    if conv == "gin": return GINConv(Sequential(Linear(i, o), GELU(), Linear(o, o)), train_eps=True)
    if conv in ("gat", "gatv2"):
        assert o % heads == 0, f'{conv}: hidden ({o}) must be a multiple of heads ({heads})'
        return (GATConv if conv == "gat" else GATv2Conv)(i, o // heads, heads=heads)
    raise ValueError(f'Unknown conv {conv}; use sage, gcn, gin, gat or gatv2')

class ConvSorbet(PatchSorbet):
    """Score tissue patches with learned graph convolutions of the cells.

    The module docstring describes the model.

    Args:
        in_channel: Number of input features per cell.
        conv: Layer type, "sage", "gcn", "gin", "gat" or "gatv2".
        layers: Number of message-passing layers.
        hidden: Width of each message-passing layer.
        aggr: Neighbor aggregation of sage, "mean", "max" or "meanmax".
        heads: Attention heads of gat and gatv2. hidden must be a multiple
            of heads.
        dropout: Dropout probability on the input of each layer.
        edge_dropout: Probability of dropping an undirected edge in a
            training step.
        conv_l2: L2 penalty of the conv weights and of the head's conv
            columns. None uses l2_penalty.
        stats, learn_mixture, pool_stats, readout, instance_weight,
            head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
            random_seed, reweight, reweight_hidden: As SGCSorbet.
            bn_momentum defaults to 1.0 here.

    Raises:
        AssertionError: If hidden is not a multiple of heads for gat or
            gatv2, or an argument shared with SGCSorbet is invalid.
        ValueError: If conv is unknown.
    """

    def __init__(self,
            in_channel: int,
            conv: str = "sage",
            layers: int = 2,
            hidden: int = 32,
            aggr: str = "mean",
            heads: int = 4,
            dropout: float = 0.0,
            edge_dropout: float = 0.0,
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
        super().__init__()
        if random_seed is not None: torch.manual_seed(random_seed)
        self.conv, self.layers, self.hidden, self.aggr, self.heads = conv, layers, hidden, aggr, heads
        self.hops, self.propagation = 0, conv
        self.convs = ModuleList(conv_layer(conv, in_channel if l == 0 else hidden, hidden, aggr, heads) for l in range(layers))
        self.drop, self.edge_dropout = Dropout(dropout), edge_dropout
        self.conv_l2 = conv_l2
        self._setup(in_channel, 0, stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                n_columns=in_channel + layers * hidden, learn_mixture=learn_mixture, pool_stats=pool_stats, reweight=reweight, reweight_hidden=reweight_hidden)

    def config(self) -> tuple:
        """Return the convolution family, input width and layer settings."""
        return ("conv", self.in_channel, self.conv, self.layers, self.hidden, self.aggr, self.heads)

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """Return [x | h_1 | ... | h_L] of the standardized cells.

        In training mode with edge_dropout > 0, edges are dropped first.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Unused.
            pos: Unused.

        Returns:
            Tensor of shape (n_cells, self.F).
        """
        if self.training and self.edge_dropout > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.edge_dropout, force_undirected=True)
        h = (x - self.input_mean) / self.input_sd
        hs = [h]
        for c in self.convs:
            h = F.gelu(c(self.drop(h), edge_index)); hs.append(h)
        return torch.cat(hs, 1)

    def penalty(self) -> torch.Tensor:
        """Return the L2 penalty of the head and the conv weights.

        l2_penalty acts on the head's input columns. conv_l2 acts on the
        conv weights and on the head's conv columns.
        """
        cl2 = self.l2_penalty if self.conv_l2 is None else self.conv_l2
        w2 = self.head.weight[0] ** 2
        gm = self.graph_mask.to(w2.dtype)
        out = self.l2_penalty * ((1 - gm) * w2).sum() + cl2 * (gm * w2).sum()
        for c in self.convs:
            out = out + cl2 * sum((p ** 2).sum() for p in c.parameters() if p.dim() >= 2)
        return out

class _FixedConv(ConvSorbet):
    """ConvSorbet with its layer type fixed by the class attribute CONV.

    The other arguments are those of ConvSorbet.

    Raises:
        AssertionError: If conv is passed with another value than CONV.
    """
    CONV = None

    def __init__(self, in_channel: int, **kwargs):
        assert kwargs.pop("conv", self.CONV) == self.CONV, f'{type(self).__name__}: conv = {self.CONV}'
        super().__init__(in_channel, conv=self.CONV, **kwargs)

class SAGEPatchSorbet(_FixedConv):
    """ConvSorbet with SAGEConv layers (conv = sage)."""
    CONV = "sage"

class GCNPatchSorbet(_FixedConv):
    """ConvSorbet with GCNConv layers (conv = gcn)."""
    CONV = "gcn"

class GINPatchSorbet(_FixedConv):
    """ConvSorbet with GINConv layers (conv = gin)."""
    CONV = "gin"

class GATPatchSorbet(_FixedConv):
    """ConvSorbet with GATConv layers (conv = gat)."""
    CONV = "gat"

class GATv2PatchSorbet(_FixedConv):
    """ConvSorbet with GATv2Conv layers (conv = gatv2)."""
    CONV = "gatv2"
