"""SGCSorbetFast: SGCSorbet (sorbet_sgc.py) trained from cached per-patch statistics (CachedStatistics, which
KernelSorbetFast, sorbet_kernel_fast.py, shares).

Nothing before the per-patch statistics has learned weights (standardization by fixed statistics, parameter-free
propagation), so the statistics of each (graph, partition draw) are computed once and kept (SGCStatisticsCache); only
the mixture, standardization and head are trained (../train_sgc.py train_sgc_fast). Same parameters as SGCSorbet (state
dicts are interchangeable) and the same results up to floating point: a model trained here predicts new data with
SGCSorbet.forward_full.

A cache belongs to one HierarchicalGraphs dataset and one model configuration (standardization, hops, propagation,
stats); it checks the configuration of every model that uses it, and its keys include the dataset's seed (the partition
banks). One cache serves all fits on the dataset (e.g., the inner folds and the refit of ../train_sgc.py
fit_sgc_crossfit).
"""
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .sorbet_sgc import SGCSorbet

class CachedStatistics:
    """Mixin for the patch models (SGCSorbet, KernelSorbet) whose cell columns have no learned weights: forward from an
    SGCStatisticsCache
    """

    def cache_signature(self) -> Tuple:
        """What the cached statistics depend on
        """
        return (self.config(), tuple(self.stats), tuple(self.input_mean.cpu().tolist()), tuple(self.input_sd.cpu().tolist()))

    def forward_cached(self, cache: "SGCStatisticsCache", graph_fnames: List[str], indices: List[int], ablate: bool = False) -> Dict[str, Tensor]:
        """As forward_full on graphs.batch(graph_fnames, indices), from the cache
        """
        st, pg, mass, _ = cache.batch(self, graph_fnames, indices)
        return self.forward_stats(st, pg, len(graph_fnames), mass, ablate)

class SGCSorbetFast(CachedStatistics, SGCSorbet):
    """See module docstring
    """

class SGCStatisticsCache:
    """Per (graph, seed, draw): the per-patch statistics (patches x stats x F), patch masses and the graph's label
    """
    def __init__(self, graphs, device: torch.device, store: Optional[torch.device] = None):
        """
        Args:
            graphs: the HierarchicalGraphs dataset
            device: where the statistics are computed (and batches returned)
            store: where they are kept (default: device; e.g. cpu for large datasets)
        """
        self.graphs, self.device = graphs, device
        self.store = device if store is None else store
        self.signature = None
        self._entries = dict()
        self._cells = dict() # graph -> cell embedding, for models with cache_cells (the same in every draw)

    def __len__(self):
        return len(self._entries)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for e in [*self._entries.values(), self._cells.values()] for t in e)

    def check(self, model: CachedStatistics):
        """Asserts the model matches the cached statistics (the first model used sets the signature)
        """
        sig = model.cache_signature()
        if self.signature is None: self.signature = sig
        assert sig == self.signature, 'SGCStatisticsCache: a model of another configuration (standardization, hops, propagation, stats)'

    @torch.no_grad()
    def entry(self, model: CachedStatistics, graph_fname: str, index: int, check: bool = True) -> Tuple[Tensor, Tensor, Tensor]:
        """The statistics of bank entry `index` of a graph (computed on first use); check: the model's signature
        (batch checks once per batch)
        """
        if check: self.check(model)
        key = (graph_fname, self.graphs.seed, index)
        if key not in self._entries:
            data = self.graphs.batch([graph_fname], [index], self.device)
            hk = data.hierarchy_kwargs()
            a1 = hk['assign_1']
            if getattr(model, 'cache_cells', False):
                if graph_fname not in self._cells:
                    self._cells[graph_fname] = model.cell_columns(data.x, data.edge_index, data.batch, hk.get('pos')).to(self.store)
                st = model.pool_statistics(self._cells[graph_fname].to(self.device), a1, int(a1.max()) + 1)
            else:
                st = model.patch_statistics(data.x, data.edge_index, a1, int(a1.max()) + 1, data.batch, hk.get('pos'))
            self._entries[key] = (st.to(self.store), hk['patch_mass'].to(self.store), data.y.reshape(-1)[:1].to(self.store))
        return self._entries[key]

    def set_labels(self, labels: dict):
        """Replaces the labels kept with the cached statistics (graph -> label; with HierarchicalGraphs.set_labels)
        """
        for key, (st, mass, y) in self._entries.items():
            if key[0] in labels: self._entries[key] = (st, mass, torch.tensor([int(labels[key[0]])], dtype=y.dtype, device=y.device))

    def batch(self, model: CachedStatistics, graph_fnames: List[str], indices: List[int]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Statistics, patch -> graph, patch masses and graph labels of a batch, on the device
        """
        self.check(model)
        es = [self.entry(model, gf, i, check=False) for gf, i in zip(graph_fnames, indices)]
        st = torch.cat([e[0] for e in es]).to(self.device)
        pg = torch.cat([torch.full((e[0].size(0),), k, dtype=torch.long) for k, e in enumerate(es)]).to(self.device)
        mass = torch.cat([e[1] for e in es]).to(self.device)
        y = torch.cat([e[2] for e in es]).to(self.device)
        return st, pg, mass, y
