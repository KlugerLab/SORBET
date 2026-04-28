"""Implementation of the GCN structure detailed in the SORBET paper. 

Note: Please cross reference base.py for full documentation. 
"""
from typing import List, Dict, Union, Optional
from enum import Enum
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import Linear, Sigmoid, ReLU, ModuleList, Dropout, BatchNorm1d, BCEWithLogitsLoss, LayerNorm 
from torch_geometric.nn import GCNConv, GATConv, MeanAggregation, pool, norm, DeepGCNLayer, global_mean_pool

from .model_specification import StructureSpecification 
from .base import BaseGraphModel 
from ._utils import parse_pooling_function
from .pooling import create_attention_pooler 

# NOTE: Please see model spec for a description of how these arguments correspond to model inputs.
_VanillaSORBETSpecification = StructureSpecification(
        model_serializable_parameters = ["in_linear_channels", "conv_channels", "embedding_linear_channels", "out_linear_channels"],
        model_non_serializable_parameters = [("dropout", float, False), ("pooling_fn", "choice", False), ("block", "choice", False),
            ("l1_penalty", float, True), ("topk_pooling", int, False), ("label_smoothing", float, True), ("conv_type", "choice", False),
            ("graph_loss_weight", float, True), ("uncertainty_weighting", "choice", False), ("multi_scale", bool, False),
            ("aggregation_mode", "choice", False), ("dispersion_scale", float, True), ("subgraph_attention", bool, False), ("uncertainty_head", bool, False)],
        model_input_specifier = "in_channel",
        random_seed_specifier = "random_seed"
        )


class SubgraphAttentionAggregator(torch.nn.Module):
    """Learnable attention over subgraphs per graph: key from (embedding, logit), query = mean embedding per graph, value = logit."""

    def __init__(self, embed_dim: int, key_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.key_proj = Linear(embed_dim + 1, key_dim)
        self.query_proj = Linear(embed_dim, key_dim)

    def forward(self, embedding: Tensor, logits: Tensor, graph_index: Tensor) -> Tensor:
        # embedding: (N, C), logits: (N, 1), graph_index: (N,) -> (G, 1)
        N = embedding.size(0)
        G = int(graph_index.max().item()) + 1
        key = self.key_proj(torch.cat([embedding, logits], dim=1))  # (N, key_dim)
        query_graph = torch.zeros(G, self.embed_dim, device=embedding.device, dtype=embedding.dtype)
        query_graph.scatter_add_(0, graph_index.unsqueeze(1).expand(-1, self.embed_dim), embedding)
        count = torch.zeros(G, 1, device=embedding.device, dtype=embedding.dtype)
        count.scatter_add_(0, graph_index.unsqueeze(1), torch.ones_like(graph_index, dtype=embedding.dtype).unsqueeze(1))
        count = count.clamp(min=1)
        query_graph = query_graph / count
        query = self.query_proj(query_graph)  # (G, key_dim)
        scores = (key * query[graph_index]).sum(dim=1)  # (N,)
        # Per-graph softmax then weighted sum of logits
        logits_flat = logits.squeeze(1)
        out_list = []
        for g in range(G):
            mask = graph_index == g
            if mask.sum() == 0:
                out_list.append(torch.zeros(1, device=embedding.device, dtype=embedding.dtype))
                continue
            s_g = scores[mask]
            alpha = torch.softmax(s_g, dim=0)
            out_list.append((alpha * logits_flat[mask]).sum().unsqueeze(0))
        return torch.stack(out_list, dim=0).unsqueeze(1)


class LabelSmoothingBCEWithLogitsLoss(torch.nn.Module):
    """BCE with logits with label smoothing. Smooths targets: 0 -> smoothing/2, 1 -> 1 - smoothing/2."""
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = min(1.0, max(0.0, float(smoothing)))

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if self.smoothing <= 0:
            return torch.nn.functional.binary_cross_entropy_with_logits(input, target.float(), reduction="mean")
        # target in {0, 1} -> smooth: 0 -> smoothing/2, 1 -> 1 - smoothing/2
        smooth = target.float() * (1 - self.smoothing) + (self.smoothing / 2)
        return torch.nn.functional.binary_cross_entropy_with_logits(input, smooth, reduction="mean")

class GCNSorbetBase(BaseGraphModel):
    """GCN model with the following structure:
        - Linear Layers (`in_linear_channels`)
        - GCN Conv Layers (`conv_channels`)
        - Linear Layers (`embedding_linear_channels`)
        - Pooling Layer (default: global_mean)
        - Linear Layers (`out_linear_channels`)
    """
    
    def __init__(self,
            in_channel: int,
            in_linear_channels: List[int],
            conv_channels: List[int],
            embedding_linear_channels: List[int],
            out_linear_channels: List[int],
            block: str = 'dense', dropout: float = 0.3, batch_norm_args: dict = {'eps': 1e-5, 'momentum': 0.1},
            pooling_fn: pool = "global_mean", topk_pooling: int = None,
            loss_fn: torch.nn = BCEWithLogitsLoss, l1_penalty: Union[float, None] = None,
            label_smoothing: float = 0.0, conv_type: str = "gcn",
            graph_loss_weight: float = 0.0,
            uncertainty_weighting: str = "none",
            multi_scale: bool = False,
            aggregation_mode: str = "heuristic",
            dispersion_scale: float = 1.0,
            subgraph_attention: bool = False,
            uncertainty_head: bool = False,
            random_seed: Optional[int] = None,
            ):
        """
        Args:
            in_channel: size of input data (features)
            in_linear_channels: list of linear layer widths (`Input Layers`)
            conv_channels: list of conv layer widths (`Conv Layers`)
                block: block type, associated with the CGNConv layer in torch_geomtric.nn
            embedding_linear_channels: list of linear layer widths (`Embedding Layers`)
            out_linear_channels: list of linear layer widths (`Output Layers`)
            pooling_fn: the chosen pooling function. Applied between embedding_linear_channels and out_linear_channels.
                topk_pooling: boolean defining if the pooling function uses top-k pooling
            # Hyperparameters:
                dropout: dropout (applied to all layers)
                batch_norm_args: dictionary passed to batch normalization layer
            # Loss function choice: 
                loss_fn: a chosen loss function (def: torch.nn.BCEWithLogitsLoss)
                l1_penalty: define if an L1 penalty should be applied. Ignored if None or 0.
            random_seed: integer setting a random seed.
        """

        super().__init__()
        if random_seed is not None:
            torch.manual_seed(random_seed)

        self.in_linear_layers = ModuleList()
        for i_channel, o_channel in zip([in_channel, *in_linear_channels], in_linear_channels):
            self.in_linear_layers.extend([
                Dropout(p = dropout), 
                Linear(i_channel, o_channel),
                LayerNorm(o_channel),
                ReLU()
                ])
        
        _conv_layer = (lambda i, o: GATConv(i, o, heads=1, concat=True)) if (str(conv_type).lower() == "gat") else (lambda i, o: GCNConv(i, o))
        self.conv_layers = ModuleList()
        if block == 'dense':
            skip_size = 0
            for i_channel, o_channel, _ in zip([in_linear_channels[-1], *conv_channels], conv_channels, [0, *conv_channels]):
                conv_layer = _conv_layer(i_channel + skip_size, o_channel)
                norm_layer = LayerNorm(o_channel)
                act_fn = ReLU()
                layer = DeepGCNLayer(conv_layer, norm_layer, act_fn, block, dropout)
                self.conv_layers.append(layer)
                skip_size += i_channel

            last_layer = skip_size + conv_channels[-1]
        elif block in {'res', 'res+', 'plain'}:
            for i_channel, o_channel, _ in zip([in_linear_channels[-1], *conv_channels], conv_channels, [0, *conv_channels]):
                conv_layer = _conv_layer(i_channel, o_channel)
                norm_layer = LayerNorm(o_channel)
                act_fn = ReLU()
                layer = DeepGCNLayer(conv_layer, norm_layer, act_fn, block, dropout)
                self.conv_layers.append(layer)

            last_layer = conv_channels[-1]
        else:
            raise ValueError("Block description not handled")

        self.embed_linear_layers = ModuleList()
        for i_channel, o_channel in zip([last_layer, *embedding_linear_channels], embedding_linear_channels):
            lin_layer = Linear(i_channel, o_channel)
            self.embed_linear_layers.extend([
                Dropout(p = dropout),
                Linear(i_channel, o_channel),
                LayerNorm(o_channel),
                ReLU()
                ])
        
        if topk_pooling is not None and topk_pooling > 0:
            self.use_topk_pooling = True
            self.topk_pooler = pool.TopKPooling(in_channels=embedding_linear_channels[-1], ratio=topk_pooling)
        else:
            self.use_topk_pooling = False

        _embed_dim = embedding_linear_channels[-1]
        self.pooling_fn_name = pooling_fn
        if pooling_fn in ("attention_simple", "attention_mlp", "set2set", "subgraph_gnn", "subgraph_gnn_mean", "subgraph_gnn_max", "subgraph_gnn_add", "multi_head_attention"):
            self.pooler = create_attention_pooler(pooling_fn, _embed_dim)
        else:
            self.pooler = parse_pooling_function(pooling_fn)
        self.returns_graph_level = pooling_fn in ("subgraph_gnn", "subgraph_gnn_mean", "subgraph_gnn_max", "subgraph_gnn_add", "multi_head_attention")

        self.graph_head = Linear(_embed_dim, 1)

        self.out_linear_layers = ModuleList()
        last_layer = _embed_dim
        for i_channel, o_channel in zip([last_layer, *out_linear_channels], [*out_linear_channels, 1]):
            lin_layer = Linear(i_channel, o_channel)
            self.out_linear_layers.append(lin_layer)
        
        self.output_nonlin = Sigmoid()
 
        # Initialize loss function (label smoothing overrides loss_fn when > 0)
        if label_smoothing > 0:
            self.loss_function = LabelSmoothingBCEWithLogitsLoss(label_smoothing)
        else:
            self.loss_function = loss_fn()
        self.l1_penalty = l1_penalty if l1_penalty is not None else 0
        self.graph_loss_weight = float(graph_loss_weight) if graph_loss_weight is not None else 0.0
        self.uncertainty_weighting = str(uncertainty_weighting) if uncertainty_weighting is not None else "none"
        self.multi_scale = bool(multi_scale) if multi_scale is not None else False
        self.aggregation_mode = str(aggregation_mode) if aggregation_mode is not None else "heuristic"
        self.dispersion_scale = float(dispersion_scale) if dispersion_scale is not None else 1.0
        self.subgraph_attention = bool(subgraph_attention) if subgraph_attention is not None else False
        self.uncertainty_head = bool(uncertainty_head) if uncertainty_head is not None else False
        if self.multi_scale:
            self.multi_scale_linear = Linear(2 * _embed_dim, 1)
        else:
            self.multi_scale_linear = None
        if self.subgraph_attention:
            self.subgraph_attention_module = SubgraphAttentionAggregator(_embed_dim)
        else:
            self.subgraph_attention_module = None
        if self.uncertainty_head:
            self.uncertainty_head_layer = Linear(_embed_dim, 1)
        else:
            self.uncertainty_head_layer = None

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor, data=None) -> Tensor:
        """See base.py for specification. When pooling is subgraph_gnn or multi_head_attention, pass data (Batch) for data.graph_index and optionally data.meta_edge_index."""
        x = self.get_cell_embedding(x, edge_index, batch)
        scale_index = getattr(data, "scale_index", None) if data is not None else None
        if self.multi_scale and scale_index is not None and self.multi_scale_linear is not None:
            x = self.get_subgraph_embedding(x, edge_index, batch)
            graph_index = data.graph_index
            graph_scale_index = graph_index * 2 + scale_index
            x = global_mean_pool(x, graph_scale_index)
            n_graphs = int(graph_index.max().item()) + 1
            x = x.view(n_graphs, -1)
            x = self.multi_scale_linear(x)
            x = x[graph_index]
            return x
        if self.returns_graph_level and data is not None and getattr(data, "graph_index", None) is not None:
            # Two-stage: node -> subgraph (mean), then subgraph -> graph (learned pooler)
            x = global_mean_pool(x, batch)
            graph_index = data.graph_index
            if self.pooling_fn_name.startswith("subgraph_gnn"):
                meta_edge_index = getattr(data, "meta_edge_index", None)
                if meta_edge_index is not None:
                    x = self.pooler(x, graph_index, meta_edge_index)
                else:
                    x = global_mean_pool(x, graph_index)
            else:
                x = self.pooler(x, graph_index)
        else:
            x = self.get_subgraph_embedding(x, edge_index, batch)

        x_embed = x
        for ll in self.out_linear_layers:
            x = ll(x)
        logits = x

        aux = None
        if self.uncertainty_head and self.uncertainty_head_layer is not None:
            log_var = self.uncertainty_head_layer(x_embed)
            aux = {"log_var": log_var}
        if self.subgraph_attention and self.subgraph_attention_module is not None and data is not None and getattr(data, "graph_index", None) is not None:
            graph_logits = self.subgraph_attention_module(x_embed, logits, data.graph_index)
            aux = aux or {}
            aux["graph_logits"] = graph_logits

        if aux is not None:
            return (logits, aux)
        return logits
    
    def predict(self, x: Tensor, edge_index: Tensor, batch: Tensor, data=None) -> Tensor:
        """See base.py for specification. Pass data when using subgraph_gnn or multi_head_attention."""
        out = self.forward(x, edge_index, batch, data=data)
        logits = out[0] if isinstance(out, tuple) else out
        return self.output_nonlin(logits)

    def get_loss_function(self, predictions: Tensor, labels: Tensor) -> Tensor:
        """See base.py for specification
        """
        predictions = predictions.squeeze()
        labels = labels.squeeze().to(predictions.dtype)
        loss = self.loss_function(predictions, labels)

        if self.l1_penalty > 0: 
            for p in self.parameters():
                loss += self.l1_penalty * torch.linalg.norm(torch.flatten(p), 1)
        
        return loss
    
    def get_cell_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        """See base.py for specification
        """
        for ll in self.in_linear_layers:
            x = ll(x)

        for conv in self.conv_layers:
            x = conv(x, edge_index = edge_index)

        for ll in self.embed_linear_layers:
            x = ll(x)
        
        return x
    
    def get_subgraph_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        """See base.py for specification. SubgraphGNN/MultiHead poolers require graph_index and are used only in the graph-level forward branch."""
        if self.use_topk_pooling:
            x, edge_index, _, batch, _, _ = self.topk_pooler(x, edge_index, batch=batch)
        # When pooler is SubgraphGNN or MultiHead we only use it in the graph-level branch (with graph_index).
        # If we're here, return node-level pooled to subgraph-level (global mean) so output is (num_subgraphs, C).
        if self.returns_graph_level:
            return global_mean_pool(x, batch)
        return self.pooler(x, batch)

    def get_subgraph_embeddings(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        """Subgraph embeddings (before output layer). Same path as forward up to and including pooling.
        Returns tensor of shape (num_subgraphs_in_batch, embedding_dim).
        """
        x = self.get_cell_embedding(x, edge_index, batch)
        return self.get_subgraph_embedding(x, edge_index, batch)

    @staticmethod
    def get_model_specification() -> StructureSpecification:
        """See base.py for specification
        """
        return _VanillaSORBETSpecification
