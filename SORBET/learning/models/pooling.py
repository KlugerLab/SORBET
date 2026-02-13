"""Learnable / attention pooling for subgraph (node) embeddings.

Options:
- attention_simple: one linear layer from hidden to scalar score; softmax over nodes per subgraph; weighted sum.
- attention_mlp: two-layer MLP for scores (more capacity).
- set2set: PyG Set2Set (LSTM-based iterative attention), then project 2*dim -> dim to match downstream.
"""
import torch
from torch import Tensor
from torch.nn import Linear, ReLU, Module

try:
    from torch_geometric.nn.aggr import Set2Set as PyGSet2Set
    _HAS_SET2SET = True
except Exception:
    _HAS_SET2SET = False


def _scatter_softmax_weighted_sum(x: Tensor, scores: Tensor, batch: Tensor, dim_size: int) -> Tensor:
    """Per-graph softmax over scores then weighted sum of x. No torch_scatter dependency."""
    # scores: [N, 1], x: [N, C], batch: [N]
    device = x.device
    out_list = []
    for b in range(dim_size):
        mask = batch == b
        if mask.sum() == 0:
            continue
        x_b = x[mask]  # [n_b, C]
        s_b = scores[mask].squeeze(-1)  # [n_b]
        alpha = torch.softmax(s_b, dim=0)
        out_list.append((alpha.unsqueeze(1) * x_b).sum(0))
    return torch.stack(out_list, dim=0)


class AttentionPoolSimple(Module):
    """Single linear layer: score = W @ x; softmax per graph; weighted sum of x."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.score = Linear(in_channels, 1)

    def forward(self, x: Tensor, batch: Tensor) -> Tensor:
        # x: [N, C], batch: [N]
        scores = self.score(x)  # [N, 1]
        dim_size = int(batch.max().item()) + 1
        return _scatter_softmax_weighted_sum(x, scores, batch, dim_size)


class AttentionPoolMLP(Module):
    """Two-layer MLP for attention scores (hidden 32), then softmax and weighted sum."""

    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.mlp = torch.nn.Sequential(
            Linear(in_channels, hidden),
            ReLU(),
            Linear(hidden, 1),
        )

    def forward(self, x: Tensor, batch: Tensor) -> Tensor:
        scores = self.mlp(x)
        dim_size = int(batch.max().item()) + 1
        return _scatter_softmax_weighted_sum(x, scores, batch, dim_size)


class Set2SetPool(Module):
    """Set2Set aggregation then project 2*in_ch -> in_ch so downstream layers match."""

    def __init__(self, in_channels: int, processing_steps: int = 3):
        super().__init__()
        if not _HAS_SET2SET:
            raise ImportError("Set2Set requires torch_geometric.nn.aggr.Set2Set")
        self.set2set = PyGSet2Set(in_channels, processing_steps=processing_steps)
        self.proj = Linear(2 * in_channels, in_channels)

    def forward(self, x: Tensor, batch: Tensor) -> Tensor:
        # Set2Set expects (x, index, dim_size=None)
        out = self.set2set(x, batch, dim_size=int(batch.max().item()) + 1)
        return self.proj(out)


def create_attention_pooler(pooling_fn: str, in_channels: int):
    """Create an nn.Module for learnable pooling. Used by GCNSorbetBase when pooling_fn is attention_* or set2set."""
    if pooling_fn == "attention_simple":
        return AttentionPoolSimple(in_channels)
    if pooling_fn == "attention_mlp":
        return AttentionPoolMLP(in_channels)
    if pooling_fn == "set2set":
        return Set2SetPool(in_channels)
    raise ValueError(f"Unknown learnable pooling: {pooling_fn}")
