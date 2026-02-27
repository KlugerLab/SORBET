"""Learnable / attention pooling for subgraph (node) embeddings.

Options:
- attention_simple: one linear layer from hidden to scalar score; softmax over nodes per subgraph; weighted sum.
- attention_mlp: two-layer MLP for scores (more capacity).
- set2set: PyG Set2Set (LSTM-based iterative attention), then project 2*dim -> dim to match downstream.
- subgraph_gnn / subgraph_gnn_mean / subgraph_gnn_max / subgraph_gnn_add: GNN over meta-graph of subgraphs (edges = overlap), then global mean/max/add over meta-nodes per graph.
- multi_head_attention: multi-head attention over subgraphs (query = mean subgraph emb, key/value = subgraphs).
"""
import torch
from torch import Tensor
from torch.nn import Linear, ReLU, Module

try:
    from torch_geometric.nn.aggr import Set2Set as PyGSet2Set
    from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool, global_add_pool
    _HAS_SET2SET = True
    _HAS_PYG = True
except Exception:
    _HAS_SET2SET = False
    _HAS_PYG = False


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


def _meta_pool_fn(pool: str):
    """Return PyG global pool function for meta-graph readout: mean, max, or add."""
    if pool == "mean":
        return global_mean_pool
    if pool == "max":
        return global_max_pool
    if pool == "add":
        return global_add_pool
    raise ValueError(f"meta_pool must be 'mean', 'max', or 'add'; got {pool!r}")


class SubgraphGNNPooler(Module):
    """GNN over meta-graph of subgraphs (nodes = subgraph embeddings, edges = overlap). Returns one vector per graph.
    meta_pool: 'mean' | 'max' | 'add' — how to aggregate meta-nodes (subgraphs) per graph after the GNN."""

    def __init__(self, in_channels: int, num_layers: int = 1, hidden: int = None, meta_pool: str = "mean"):
        super().__init__()
        if not _HAS_PYG:
            raise ImportError("SubgraphGNNPooler requires torch_geometric (GCNConv, global_*_pool)")
        self.meta_pool_fn = _meta_pool_fn(meta_pool)
        hidden = hidden or in_channels
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden, hidden))
        self.num_layers = num_layers
        self.out_proj = Linear(hidden, in_channels) if hidden != in_channels else torch.nn.Identity()

    def forward(self, x: Tensor, graph_index: Tensor, meta_edge_index: Tensor) -> Tensor:
        # x: (num_subgraphs, C), graph_index: (num_subgraphs,) 0..num_graphs-1, meta_edge_index: (2, E)
        for conv in self.convs:
            x = conv(x, meta_edge_index).relu()
        x = self.out_proj(x)
        return self.meta_pool_fn(x, graph_index)


class MultiHeadAttentionPool(Module):
    """Multi-head attention: query = mean subgraph embedding per graph, key/value = subgraph embeddings. One vector per graph."""

    def __init__(self, in_channels: int, num_heads: int = 4, head_dim: int = None):
        super().__init__()
        head_dim = head_dim or max(1, in_channels // num_heads)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = Linear(in_channels, num_heads * head_dim)
        self.k_proj = Linear(in_channels, num_heads * head_dim)
        self.v_proj = Linear(in_channels, num_heads * head_dim)
        self.out_proj = Linear(num_heads * head_dim, in_channels)

    def forward(self, x: Tensor, batch: Tensor) -> Tensor:
        # x: (num_subgraphs, C), batch: (num_subgraphs,) subgraph -> graph index
        dim_size = int(batch.max().item()) + 1
        device = x.device
        out_list = []
        for b in range(dim_size):
            mask = batch == b
            if mask.sum() == 0:
                continue
            x_b = x[mask]  # (n_sg, C)
            q = self.q_proj(x_b.mean(0, keepdim=True))  # (1, H*d)
            k = self.k_proj(x_b)  # (n_sg, H*d)
            v = self.v_proj(x_b)
            q = q.view(1, self.num_heads, self.head_dim)
            k = k.view(-1, self.num_heads, self.head_dim)
            v = v.view(-1, self.num_heads, self.head_dim)
            # q (1, H, d), k (n_sg, H, d) -> (q*k).sum(-1) (n_sg, H) -> (1, H, n_sg)
            scores = (q * k).sum(dim=-1).T.unsqueeze(0) * self.scale  # (1, H, n_sg)
            alpha = torch.softmax(scores, dim=-1)  # (1, H, n_sg)
            # v (n_sg, H, d) -> (1, H, n_sg, d) to align with alpha (1, H, n_sg, 1)
            v_b = v.permute(1, 0, 2).unsqueeze(0)  # (1, H, n_sg, d)
            out = (alpha.unsqueeze(-1) * v_b).sum(2)  # (1, H, d)
            out = out.squeeze(0).reshape(-1)
            out_list.append(self.out_proj(out.unsqueeze(0)))
        return torch.cat(out_list, dim=0)


def create_attention_pooler(pooling_fn: str, in_channels: int):
    """Create an nn.Module for learnable pooling. Used by GCNSorbetBase when pooling_fn is attention_* or set2set or subgraph_gnn* or multi_head_attention."""
    if pooling_fn == "attention_simple":
        return AttentionPoolSimple(in_channels)
    if pooling_fn == "attention_mlp":
        return AttentionPoolMLP(in_channels)
    if pooling_fn == "set2set":
        return Set2SetPool(in_channels)
    if pooling_fn == "subgraph_gnn" or pooling_fn == "subgraph_gnn_mean":
        return SubgraphGNNPooler(in_channels, meta_pool="mean")
    if pooling_fn == "subgraph_gnn_max":
        return SubgraphGNNPooler(in_channels, meta_pool="max")
    if pooling_fn == "subgraph_gnn_add":
        return SubgraphGNNPooler(in_channels, meta_pool="add")
    if pooling_fn == "multi_head_attention":
        return MultiHeadAttentionPool(in_channels)
    raise ValueError(f"Unknown learnable pooling: {pooling_fn}")
