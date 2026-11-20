"""Define the cached SGC patch model and the statistics cache.

SGCSorbetFast is SGCSorbet (sorbet_sgc.py) trained from cached per-patch
statistics. The CachedStatistics mixin provides this and is shared with
KernelSorbetFast (sorbet_kernel_fast.py).

Nothing before the per-patch statistics has learned weights
(standardization by fixed statistics, parameter-free propagation). The
statistics of each (graph, draw) are therefore computed once and kept in an
SGCStatisticsCache. Only the mixture, the standardization and the head are
trained (SORBET.learning.train_sgc.train_sgc_fast). SGCSorbetFast has the
same parameters as SGCSorbet, so state dicts are interchangeable, and it
gives the same results up to floating point. A model trained here predicts
new data with SGCSorbet.forward_full.

A cache belongs to one HierarchicalGraphs dataset and one model
configuration (standardization, hops, propagation, stats). It checks the
configuration of every model that uses it. Its keys include the seed of the
dataset, which selects the partition banks. One cache serves all fits on
the dataset, for example the inner folds and the refit of
SORBET.learning.train_sgc.fit_sgc_crossfit.

A graph key is the string that identifies a graph in
HierarchicalGraphs.graphs.
"""
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .sorbet_sgc import SGCSorbet

class CachedStatistics:
    """Mixin that runs a patch model from an SGCStatisticsCache.

    It serves the patch models whose cell columns have no learned weights
    (SGCSorbet, KernelSorbet).
    """

    def cache_signature(self) -> Tuple:
        """Return what the cached statistics depend on.

        Returns:
            A tuple of config(), the per-patch statistics (stats) and the
            input standardization (input_mean, input_sd).
        """
        return (self.config(), tuple(self.stats), tuple(self.input_mean.cpu().tolist()), tuple(self.input_sd.cpu().tolist()))

    def forward_cached(self, cache: "SGCStatisticsCache", graph_fnames: List[str], indices: List[int], ablate: bool = False) -> Dict[str, Tensor]:
        """Run the model on draws from the cache.

        The output is that of forward_full on
        graphs.batch(graph_fnames, indices), up to floating point.

        Args:
            cache: Statistics cache of the dataset.
            graph_fnames: Graph keys in batch order.
            indices: One zero-based draw index per graph, in the same order.
            ablate: Set the graph-derived columns to their training mean.

        Returns:
            The output dictionary of PatchSorbet.forward_stats.

        Raises:
            AssertionError: If the cache holds statistics of another model
                configuration.
        """
        st, pg, mass, _ = cache.batch(self, graph_fnames, indices)
        return self.forward_stats(st, pg, len(graph_fnames), mass, ablate)

class SGCSorbetFast(CachedStatistics, SGCSorbet):
    """Run the SGC patch model from cached per-patch statistics.

    The arguments are those of SGCSorbet.
    """

class SGCStatisticsCache:
    """Cache the per-patch statistics of the draws of a dataset.

    For each (graph key, seed, draw index) the cache holds the per-patch
    statistics, shape (n_patches, n_stats, F), the patch masses and the
    label of the graph.

    Args:
        graphs: HierarchicalGraphs dataset.
        device: Device on which the statistics are computed and the
            batches are returned.
        store: Device on which the statistics are kept. Defaults to device.
            The CPU suits large datasets.
    """
    def __init__(self, graphs, device: torch.device, store: Optional[torch.device] = None):
        self.graphs, self.device = graphs, device
        self.store = device if store is None else store
        self.signature = None
        self._entries = dict()
        # graph key -> cell embedding, for models with cache_cells (the
        # embedding is the same in every draw)
        self._cells = dict()

    def __len__(self):
        """Return the number of cached draws."""
        return len(self._entries)

    def nbytes(self) -> int:
        """Return the bytes of the cached draw tensors and cell embeddings."""
        return sum(t.numel() * t.element_size() for e in [*self._entries.values(), self._cells.values()] for t in e)

    def check(self, model: CachedStatistics):
        """Assert that a model matches the cached statistics.

        The first model that uses the cache sets its signature.

        Raises:
            AssertionError: If the model has another cache signature.
        """
        sig = model.cache_signature()
        if self.signature is None: self.signature = sig
        assert sig == self.signature, 'SGCStatisticsCache: a model of another configuration (standardization, hops, propagation, stats)'

    @torch.no_grad()
    def entry(self, model: CachedStatistics, graph_fname: str, index: int, check: bool = True) -> Tuple[Tensor, Tensor, Tensor]:
        """Return the cached statistics of one draw of a graph.

        The statistics are computed on first use.

        Args:
            model: Cached patch model.
            graph_fname: Graph key.
            index: Zero-based index of the draw in the bank.
            check: Check the signature of the model first. batch passes
                False because it checks once per batch.

        Returns:
            A tuple of the statistics, shape (n_patches, n_stats, F), the
            patch masses, shape (n_patches,), and the label, shape (1,), on
            the store device.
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
        """Replace the labels kept with the cached statistics.

        Call it together with HierarchicalGraphs.set_labels.

        Args:
            labels: Mapping from graph key to the new label. Graphs outside
                the mapping keep their label.
        """
        for key, (st, mass, y) in self._entries.items():
            if key[0] in labels: self._entries[key] = (st, mass, torch.tensor([int(labels[key[0]])], dtype=y.dtype, device=y.device))

    def batch(self, model: CachedStatistics, graph_fnames: List[str], indices: List[int]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the cached statistics of a batch of draws on the device.

        Args:
            model: Cached patch model.
            graph_fnames: Graph keys in batch order.
            indices: One zero-based draw index per graph, in the same order.

        Returns:
            A tuple of the statistics, shape (n_patches, n_stats, F), the
            graph index of each patch, shape (n_patches,), the patch masses,
            shape (n_patches,), and the graph labels, shape (n_graphs,).

        Raises:
            AssertionError: If the model has another cache signature.
        """
        self.check(model)
        es = [self.entry(model, gf, i, check=False) for gf, i in zip(graph_fnames, indices)]
        st = torch.cat([e[0] for e in es]).to(self.device)
        pg = torch.cat([torch.full((e[0].size(0),), k, dtype=torch.long) for k, e in enumerate(es)]).to(self.device)
        mass = torch.cat([e[1] for e in es]).to(self.device)
        y = torch.cat([e[2] for e in es]).to(self.device)
        return st, pg, mass, y
