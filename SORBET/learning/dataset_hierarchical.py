"""Whole-graph datasets with a random hierarchical partition per draw (cells -> patches -> regions -> ...), for the
patch models (models/sorbet_sgc.py, sorbet_kernel.py, sorbet_conv.py).

Each graph has a bank of partitions (hierarchy.build_hierarchy), drawn once per seed and cached on disk (a directory per
settings, bank_tag; one .npz per graph and seed). A cached bank's
file name also carries a fingerprint of the graph's own inputs (its cells, edges in order, coordinates and anchor
weights): the directory tag (bank_tag) is built from paths and settings, so without it a directory whose graphs were
replaced (e.g. regenerated with other edges) would silently reuse partitions of the old graphs.

partition_edges (optional; graph file name -> edge_index): the edges the partitions are built from, when the model's cell
graph (graphs[...].edge_index, used by the batches) differs, e.g. a rewired null graph whose patches stay spatial. A training
epoch draws a random bank entry per graph (dynamic partitions); the test uses the first `test_draws` entries.

A draw is a HierarchyData: the cell graph (x, edge_index, y) plus, for each level l = 1..L,
    assign_l:      level-(l - 1) node -> level-l node (level 0 = cells)
    edge_index_l:  the level-l graph (both directions; nodes adjacent when any of their children are)
    num_nodes_l:   number of level-l nodes
    patch_mass:    per level-1 patch, its share of the graph's anchor (marker) weight, mixed with its share of the cells
                   as (1 - anchor_floor) * marker + anchor_floor * cells (the cell share without a marker)
Batching offsets assign_l and edge_index_l by num_nodes_l, so batches of draws are disjoint unions as usual.

With with_positions set, batches also carry the cells' coordinates (um, float64) as hierarchy["pos"] (e.g. for distance kernels,
models/sorbet_kernel.py); off by default.

Precomputed per-patch features (patch_features: (graph file name, seed, bank entry) -> patches x k tensor, e.g. the
encoder's patch expectations) are added to batches as hierarchy["patch_features"] when set.

HierarchicalGraphs.batch() builds the same batches directly on the device from cached tensors (the cell graphs once per
graph, the partition tensors once per bank entry), which avoids rebuilding, collating and copying every epoch.
"""
import os, zlib
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
from torch_geometric.data import Data

from .hierarchy import build_hierarchy, undirected_edges

class HierarchyData(Data):
    """torch_geometric Data with hierarchy levels (see module docstring)
    """
    def __inc__(self, key, value, *args, **kwargs):
        if key.startswith('assign_') or key.startswith('edge_index_'):
            return getattr(self, f'num_nodes_{key.rsplit("_", 1)[-1]}')
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key.startswith('edge_index_'): return -1
        if key.startswith('assign_'): return 0
        return super().__cat_dim__(key, value, *args, **kwargs)

    @property
    def n_levels(self) -> int:
        l = 0
        while hasattr(self, f'assign_{l + 1}'): l += 1
        return l

    def hierarchy_kwargs(self) -> dict:
        """Hierarchy tensors as keyword arguments of the hierarchical models' forward()
        """
        kwargs = {k: getattr(self, k) for l in range(1, self.n_levels + 1) for k in (f'assign_{l}', f'edge_index_{l}')}
        if hasattr(self, 'patch_mass'): kwargs['patch_mass'] = self.patch_mass
        return kwargs

def bank_tag(edge_source: str, levels: List[float], anchor_floor: float, min_fragment: float, min_region_cells: float,
        px_size: float, locations_fpath: str, anchor_weights: Optional[Dict[str, np.ndarray]] = None) -> str:
    """Cache tag (directory name) of the partition banks of a set of settings: the edge source, levels, anchoring and
    the locations file (the graphs' own inputs are in each bank's file name: HierarchicalGraphs.fingerprint)
    """
    tag = zlib.crc32(repr((edge_source, list(levels), anchor_floor, min_fragment, min_region_cells, px_size, os.path.abspath(locations_fpath),
            [(k, zlib.crc32(np.ascontiguousarray(v).tobytes())) for k, v in sorted((anchor_weights or dict()).items())])).encode())
    return f'{tag:08x}'

def _level_edges(lower_edges: np.ndarray, assign: np.ndarray) -> np.ndarray:
    """(2 x E) edges of the coarsened graph, both directions, from (E x 2) lower-level edges
    """
    e = undirected_edges(assign[lower_edges]) if len(lower_edges) else np.zeros((0, 2), dtype=int)
    return np.hstack([e.T, e.T[::-1]])

class HierarchyBatch:
    """A batch built by HierarchicalGraphs.batch (the fields used by the hierarchical models)
    """
    def __init__(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, y: torch.Tensor, hierarchy: dict):
        self.x, self.edge_index, self.batch, self.y, self._hierarchy = x, edge_index, batch, y, hierarchy

    def hierarchy_kwargs(self) -> dict:
        return self._hierarchy

class HierarchicalGraphs:
    """Torch graphs with a bank of hierarchical partitions per graph (see module docstring)

    Settable attributes (the rest is set at construction or internal):
        seed: the partition seed (bank entries of seed s, draw i; the fits set it per seed)
        partition_edges: graph file name -> edge_index the partitions are built on (None: the graphs' own; the
            rewire null keeps the partitions of the original edges); setting it invalidates the cached banks
        with_positions: batches carry hierarchy["pos"] (the cells' coordinates; KernelSorbet)
        patch_features: (graph file name, seed, bank entry) -> patches x k extra patch features, or None

    Methods: batch (a torch batch of bank entries, with the hierarchy keyword arguments), label, fingerprint,
    clear_device_cache.
    """
    def __init__(self, graphs: Dict[str, Data], coords: Dict[str, np.ndarray], spacings: List[float],
            anchor_weights: Optional[Dict[str, np.ndarray]] = None, anchor_floor: float = 0.0, min_fragment: float = 5,
            min_region_cells: float = 20, bank_size: int = 20, cache_dirpath: Optional[str] = None):
        """
        Args:
            graphs: graph file name (<id>.pt) -> torch graph (x, edge_index, y)
            coords: graph file name -> cells x 2 coordinates (um), in the order of the graph's nodes
            spacings: partition spacing per level (um, increasing); the number of levels
            anchor_weights: graph file name -> per-cell anchor weights (e.g., a tumor marker); None: uniform anchors
            anchor_floor, min_fragment, min_region_cells: see hierarchy.build_hierarchy
            bank_size: partitions per graph and seed
            cache_dirpath: directory of the cached banks (already including the bank_tag); None: not cached
        """
        for gf, g in graphs.items():
            assert len(coords[gf]) == g.x.shape[0], f'{gf}: {len(coords[gf])} coordinates for {g.x.shape[0]} nodes'
        self.graphs, self.coords, self.spacings = graphs, coords, list(spacings)
        self.anchor_weights, self.anchor_floor = anchor_weights, anchor_floor
        self.min_fragment, self.min_region_cells = min_fragment, min_region_cells
        self.bank_size, self.cache_dirpath = bank_size, cache_dirpath
        self._seed = 0
        self._bank, self._cell_edges = dict(), dict()
        self._dev_graph, self._dev_draw = dict(), dict()
        self._cache_device = None # the device of the _dev_* caches
        self.patch_features = None # (graph file name, seed, bank entry) -> patches x k (see module docstring)
        self.with_positions = False # batches carry hierarchy["pos"] (see module docstring)
        self._dev_pos = dict()
        self._fingerprint = dict() # graph file name -> crc32 of its partition inputs (see module docstring)
        self._partition_edges_map = None # graph file name -> edge_index of the partitions (default: the graphs' own)

    @property
    def seed(self) -> int:
        """The seed of the partition banks; changing it frees the device copies of the previous seed's draws
        """
        return self._seed

    @seed.setter
    def seed(self, value: int):
        if value != self._seed: self._dev_draw = dict()
        self._seed = value

    @property
    def partition_edges(self) -> Optional[Dict[str, torch.Tensor]]:
        """graph file name -> the edges the partitions are built from (None: the graphs' own; see module docstring);
        setting it drops everything derived from the previous edges (fingerprints, banks, level edges, device draws)
        """
        return self._partition_edges_map

    @partition_edges.setter
    def partition_edges(self, value: Optional[Dict[str, torch.Tensor]]):
        self._partition_edges_map = value
        self._fingerprint, self._cell_edges, self._bank, self._dev_draw = dict(), dict(), dict(), dict()

    def fingerprint(self, graph_fname: str) -> int:
        """crc32 of the inputs of the graph's partitions: cell count, edges (in order), coordinates, anchor weights
        """
        if graph_fname not in self._fingerprint:
            g = self.graphs[graph_fname]
            crc = zlib.crc32(np.int64(g.x.shape[0]).tobytes())
            crc = zlib.crc32(np.ascontiguousarray(self._partition_edges(graph_fname).numpy().astype(np.int64)).tobytes(), crc)
            crc = zlib.crc32(np.ascontiguousarray(np.asarray(self.coords[graph_fname], dtype=np.float64)).tobytes(), crc)
            if self.anchor_weights is not None:
                crc = zlib.crc32(np.ascontiguousarray(np.asarray(self.anchor_weights[graph_fname], dtype=np.float64)).tobytes(), crc)
            self._fingerprint[graph_fname] = crc
        return self._fingerprint[graph_fname]

    def label(self, graph_fname: str) -> int:
        """The graph's label (as an int, whatever shape it is stored in)
        """
        return int(self.graphs[graph_fname].y.reshape(-1)[0])

    def _partition_edges(self, graph_fname: str) -> torch.Tensor:
        return self.graphs[graph_fname].edge_index if self.partition_edges is None else self.partition_edges[graph_fname]

    def _cache_fpath(self, graph_fname: str) -> Optional[str]:
        if self.cache_dirpath is None: return None
        return os.path.join(self.cache_dirpath, f'{os.path.splitext(graph_fname)[0]}_s{self.seed}_n{self.bank_size}_{self.fingerprint(graph_fname):08x}.npz')

    def bank(self, graph_fname: str) -> List[List[np.ndarray]]:
        """The bank of a graph for the current seed: per entry, the parent arrays of levels 1..L
        """
        key = (graph_fname, self.seed)
        if key in self._bank: return self._bank[key]
        L = len(self.spacings)
        fpath = self._cache_fpath(graph_fname)
        names = lambda i: ['p%d' % i, 'r%d' % i] + [f'a{l}_{i}' for l in range(3, L + 1)]
        if fpath is not None and os.path.exists(fpath):
            d = np.load(fpath)
            self._bank[key] = [[d[n] for n in names(i)[:L]] for i in range(self.bank_size)]
            return self._bank[key]
        g = self.graphs[graph_fname]
        rng = np.random.default_rng([self.seed, zlib.crc32(graph_fname.encode())]) # as in the proxy (shared cache)
        bank = list()
        for _ in range(self.bank_size):
            h = build_hierarchy(self.coords[graph_fname], self._partition_edges(graph_fname).numpy(), self.spacings, rng,
                    None if self.anchor_weights is None else self.anchor_weights[graph_fname], self.anchor_floor,
                    self.min_fragment, self.min_region_cells)
            bank.append([h.cell_groups(1), *h.parent[1:]])
        if fpath is not None:
            os.makedirs(self.cache_dirpath, exist_ok=True)
            tmp = f'{fpath[:-4]}.{os.getpid()}.tmp.npz' # atomic: parallel runs never read a half-written bank
            np.savez_compressed(tmp, **{n: a for i, entry in enumerate(bank) for n, a in zip(names(i), entry)})
            os.replace(tmp, fpath)
        self._bank[key] = bank
        return bank

    def get(self, graph_fname: str, index: int) -> HierarchyData:
        """Bank entry `index` of a graph as a HierarchyData
        """
        g = self.graphs[graph_fname]
        if graph_fname not in self._cell_edges:
            self._cell_edges[graph_fname] = undirected_edges(self._partition_edges(graph_fname).numpy())
        data = HierarchyData(x=g.x, edge_index=g.edge_index, y=g.y.reshape(-1)[:1]) # one label per graph
        edges = self._cell_edges[graph_fname]
        for l, assign in enumerate(self.bank(graph_fname)[index], start=1):
            assign = np.asarray(assign, dtype=np.int64)
            n = int(assign.max()) + 1
            ei = _level_edges(edges, assign)
            setattr(data, f'assign_{l}', torch.from_numpy(assign))
            setattr(data, f'edge_index_{l}', torch.from_numpy(np.ascontiguousarray(ei)).long())
            setattr(data, f'num_nodes_{l}', n)
            edges = ei[:, :ei.shape[1] // 2].T
            if l == 1: data.patch_mass = torch.from_numpy(self._patch_mass(graph_fname, assign, n)).float()
        if self.with_positions: data.pos = torch.as_tensor(self.coords[graph_fname], dtype=torch.double)
        return data

    def _patch_mass(self, graph_fname: str, patch: np.ndarray, n_patches: int) -> np.ndarray:
        """Marker mass per patch (see module docstring)
        """
        mass = np.bincount(patch, minlength=n_patches) / len(patch)
        if self.anchor_weights is not None:
            w = self.anchor_weights[graph_fname]
            if w.sum() > 0:
                mass = (1 - self.anchor_floor) * np.bincount(patch, weights=w / w.sum(), minlength=n_patches) + self.anchor_floor * mass
        return mass

    def batch(self, graph_fnames: List[str], indices: List[int], device: torch.device) -> "HierarchyBatch":
        """Bank entries indices[i] of graph_fnames[i] as one batch on the device (the disjoint union, as HierarchyData
        batches)
        """
        if self._cache_device != str(torch.device(device)): # the device caches hold one device's tensors
            self.clear_device_cache(); self._cache_device = str(torch.device(device))
        xs, eis, ys, bs = list(), list(), list(), list()
        levels = defaultdict(lambda: ([], [])) # l -> (assigns, edge indices)
        masses, offsets, extras, poss = list(), defaultdict(int), list(), list() # offsets: l -> nodes so far (l = 0: cells)
        for k, (gf, index) in enumerate(zip(graph_fnames, indices)):
            if gf not in self._dev_graph:
                g = self.graphs[gf]
                self._dev_graph[gf] = (g.x.to(device), g.edge_index.to(device), g.y.reshape(-1)[:1].to(device))
            key = (gf, self.seed, index)
            if key not in self._dev_draw:
                d = self.get(gf, index)
                self._dev_draw[key] = ([(getattr(d, f'assign_{l}').to(device), getattr(d, f'edge_index_{l}').to(device),
                        getattr(d, f'num_nodes_{l}')) for l in range(1, d.n_levels + 1)], d.patch_mass.to(device))
            x, ei, y = self._dev_graph[gf]
            draw, mass = self._dev_draw[key]
            xs.append(x); eis.append(ei + offsets[0]); ys.append(y)
            bs.append(torch.full((x.size(0),), k, dtype=torch.long, device=device))
            for l, (a, lei, n) in enumerate(draw, start=1):
                levels[l][0].append(a + offsets[l]); levels[l][1].append(lei + offsets[l])
                offsets[l] += n
            offsets[0] += x.size(0)
            masses.append(mass)
            if self.patch_features is not None: extras.append(self.patch_features[key].to(device))
            if self.with_positions:
                if gf not in self._dev_pos: self._dev_pos[gf] = torch.as_tensor(self.coords[gf], dtype=torch.double).to(device)
                poss.append(self._dev_pos[gf])
        hierarchy = {'patch_mass': torch.cat(masses)}
        if self.with_positions: hierarchy['pos'] = torch.cat(poss)
        if self.patch_features is not None: hierarchy['patch_features'] = torch.cat(extras)
        for l, (a, lei) in levels.items():
            hierarchy[f'assign_{l}'], hierarchy[f'edge_index_{l}'] = torch.cat(a), torch.cat(lei, dim=1)
        return HierarchyBatch(torch.cat(xs), torch.cat(eis, dim=1), torch.cat(bs), torch.cat(ys), hierarchy)

    def set_labels(self, labels: dict):
        """Replaces the graphs' labels (graph -> label; e.g. a label-permutation null) and drops their device copies
        """
        for gf, y in labels.items():
            self.graphs[gf].y = torch.tensor([int(y)])
            self._dev_graph.pop(gf, None)

    def clear_device_cache(self):
        """Frees the device copies of the graphs, draws and positions (rebuilt on the next batch)
        """
        self._dev_graph, self._dev_draw, self._dev_pos = dict(), dict(), dict()
