"""Multiple-instance baselines on cells, without the graph: each graph is a bag of cells labeled with the graph label.
    CellMIL: L2 logistic regression on cells, each labeled with its graph's label (graph-balanced weights; up to
        max_cells_per_graph training cells per graph); graph prediction = the mean probability over all its cells.
    AttentionMIL: gated-attention MIL (Ilse, Tomczak, Welling, ICML 2018) over cells; graph prediction = the sigmoid of
        the classifier on the attention-weighted cell embedding.
"""
from typing import Callable, List, Union

import numpy as np

from ._base import GraphBaseline, GraphSample, graph_rng, graph_balanced_weights, standardized_logistic, fit_pipeline

class CellMIL(GraphBaseline):
    """
    Args:
        normalization_key: node data key of the OmicsGraphs (see Pseudobulk)
        max_cells_per_graph: training cells subsampled per graph (None: all)
        C: inverse L2 penalty of the logistic regression
        random_state: seed of the cell subsampling
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, max_cells_per_graph: int = 2000, C: float = 0.1,
            random_state: int = 0):
        self.normalization_key = normalization_key
        self.max_cells_per_graph = max_cells_per_graph
        self.C = C
        self.random_state = random_state

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        X, Y, groups = list(), list(), list()
        for gi, (s, yi) in enumerate(zip(samples, y)):
            x = s.x
            if self.max_cells_per_graph is not None and s.n_cells > self.max_cells_per_graph:
                x = x[graph_rng(self.random_state, s).choice(s.n_cells, size=self.max_cells_per_graph, replace=False)]
            X.append(x); Y.append(np.full(len(x), yi)); groups.append(np.full(len(x), gi))
        self.model_ = fit_pipeline(standardized_logistic(self.C), np.vstack(X), np.concatenate(Y), graph_balanced_weights(np.concatenate(groups)))

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return np.array([self.model_.predict_proba(s.x)[:, 1].mean() for s in samples])

class AttentionMIL(GraphBaseline):
    """Cells -> MLP embedding -> gated attention pooling -> linear classifier, trained one graph (bag) at a time with
    binary cross-entropy. Markers are standardized with the training cells. Each epoch visits every training graph once;
    graphs with more than max_cells cells are subsampled at random each time (augmentation, bounded cost); predictions
    use all cells.

    Args:
        normalization_key: node data key of the OmicsGraphs (see Pseudobulk)
        hidden, attention_dim: embedding and attention widths
        dropout: dropout of the embedding
        n_epochs, lr, weight_decay: Adam optimization (weight_decay: L2 penalty)
        max_cells: cells per bag in training (None: all)
        device: torch device
        random_state: seed of initialization, bag order and subsampling
    """
    def __init__(self, normalization_key: Union[str, Callable, None] = None, hidden: int = 64, attention_dim: int = 32,
            dropout: float = 0.25, n_epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-4, max_cells: int = 2048,
            device: str = "cpu", random_state: int = 0):
        self.normalization_key = normalization_key
        self.hidden, self.attention_dim, self.dropout = hidden, attention_dim, dropout
        self.n_epochs, self.lr, self.weight_decay = n_epochs, lr, weight_decay
        self.max_cells = max_cells
        self.device = device
        self.random_state = random_state

    def _network(self, in_channels: int):
        import torch.nn as nn

        class GatedAttentionMIL(nn.Module):
            def __init__(self, d: int, h: int, a: int, dropout: float):
                super().__init__()
                self.embed = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout))
                self.V = nn.Sequential(nn.Linear(h, a), nn.Tanh())
                self.U = nn.Sequential(nn.Linear(h, a), nn.Sigmoid())
                self.w = nn.Linear(a, 1)
                self.classifier = nn.Linear(h, 1)

            def forward(self, x):
                h = self.embed(x)
                attention = (self.w(self.V(h) * self.U(h))).squeeze(-1).softmax(dim=0)
                return self.classifier(attention @ h).squeeze(-1), attention

        return GatedAttentionMIL(in_channels, self.hidden, self.attention_dim, self.dropout)

    def _fit(self, samples: List[GraphSample], y: np.ndarray):
        import torch
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X = np.vstack([s.x for s in samples])
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        bags = [torch.tensor((s.x - self.mean_) / self.scale_, dtype=torch.float, device=self.device) for s in samples]
        targets = torch.tensor(y, dtype=torch.float, device=self.device)

        self.network_ = self._network(X.shape[1]).to(self.device)
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        self.network_.train()
        for _ in range(self.n_epochs):
            for i in rng.permutation(len(bags)):
                bag = bags[i]
                if self.max_cells is not None and len(bag) > self.max_cells:
                    bag = bag[torch.from_numpy(rng.choice(len(bag), size=self.max_cells, replace=False)).to(self.device)]
                optimizer.zero_grad()
                logit, _ = self.network_(bag)
                loss_fn(logit, targets[i]).backward()
                optimizer.step()
        self.network_.eval()

    def attention(self, graphs) -> list:
        """Attention weights over the cells of each graph
        """
        return [a for _, a in self._forward(self._samples(graphs))]

    def _forward(self, samples: List[GraphSample]) -> list:
        import torch
        out = list()
        with torch.no_grad():
            for s in samples:
                logit, attention = self.network_(torch.tensor((s.x - self.mean_) / self.scale_, dtype=torch.float, device=self.device))
                out.append((float(torch.sigmoid(logit)), attention.cpu().numpy()))
        return out

    def _predict(self, samples: List[GraphSample]) -> np.ndarray:
        return np.array([p for p, _ in self._forward(samples)])
