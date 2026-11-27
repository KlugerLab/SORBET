"""Serve whole graphs with random hierarchical partitions to the patch models.

HierarchicalGraphs holds whole tissue graphs. Each graph has a bank of
draws. A draw is one random hierarchical partition of the graph (cells ->
patches -> regions -> ..., see SORBET.learning.hierarchy.build_hierarchy).
The patch models (SORBET.learning.models) are trained and scored on batches
of draws.

A graph key is the string that identifies a graph. It is the key of the
graph in HierarchicalGraphs.graphs and has the form "<name>.pt" (see
SORBET.learning.data_loading).

Banks:
    A bank is drawn once per graph and seed and cached on disk, with one
    directory per settings (bank_tag) and one .npz file per graph and seed.
    The file name also carries a fingerprint of the graph's own inputs (its
    cells, edges in order, coordinates and anchor weights). The directory
    tag is built from paths and settings, so without the fingerprint a
    directory whose graphs were replaced (for example regenerated with
    other edges) would silently reuse the partitions of the old graphs.

    A training epoch uses a random draw of each graph (dynamic partitions).
    Prediction uses the first test_draws draws of each bank.

Partition edges:
    partition_edges (optional, graph key -> edge_index) holds the edges the
    partitions are built from when they differ from the model's cell graph
    (graphs[key].edge_index, used by the batches). An example is a rewired
    null graph whose patches stay spatial.

Draws:
    A draw is returned as a HierarchyData. It has the cell graph
    (x, edge_index, y) and, for each level l = 1..L:

        assign_l      Level-(l - 1) node -> level-l node (level 0 is the
                      cells).
        edge_index_l  The level-l graph, both directions. Nodes are
                      adjacent when any of their children are.
        num_nodes_l   Number of level-l nodes.

    It also has patch_mass, the patch mass of each level-1 patch. The patch
    mass is the patch's share of the graph's anchor weight mixed with its
    share of the cells:

        (1 - anchor_floor) * anchor share + anchor_floor * cell share

    It is the cell share alone without anchor weights, or when the anchor
    weights of the graph sum to 0.

    Batching offsets assign_l and edge_index_l by num_nodes_l, so batches
    of draws are disjoint unions as usual. The models and SORBET.reasoning
    read level 1 only (assign_1, patch_mass). Higher levels are still
    built. They consume the random stream of the bank, so dropping them
    would change every draw after the first (and the cached banks).

Optional batch fields:
    With with_positions set, batches also carry the cell coordinates
    (micrometers, float64) as hierarchy["pos"], for example for the
    distance kernels of KernelSorbet. This is off by default.

    With patch_features set, batches also carry precomputed per-patch
    features as hierarchy["patch_features"]. The attribute maps
    (graph key, seed, draw index) to a tensor of shape (n_patches, k). The
    models in SORBET.learning.models do not read this field.

Device cache:
    HierarchicalGraphs.batch builds its batches directly on the device from
    cached tensors, the cell graphs once per graph and the partition
    tensors once per draw. Later batches reuse these tensors instead of
    copying them from the host again.
"""
import os, zlib
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
from torch_geometric.data import Data

from .hierarchy import build_hierarchy, undirected_edges

class HierarchyData(Data):
    """Hold one draw as a torch_geometric Data object with hierarchy levels.

    The fields are listed in the module docstring. __inc__ and __cat_dim__
    make torch_geometric batching offset and concatenate assign_l and
    edge_index_l by level.
    """
    def __inc__(self, key, value, *args, **kwargs):
        """Return the batching offset of a field (num_nodes_l for level l)."""
        if key.startswith('assign_') or key.startswith('edge_index_'):
            return getattr(self, f'num_nodes_{key.rsplit("_", 1)[-1]}')
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        """Return the dimension along which a field is concatenated."""
        if key.startswith('edge_index_'): return -1
        if key.startswith('assign_'): return 0
        return super().__cat_dim__(key, value, *args, **kwargs)

    @property
    def n_levels(self) -> int:
        """Return the number of consecutive assignment levels starting at 1."""
        l = 0
        while hasattr(self, f'assign_{l + 1}'): l += 1
        return l

    def hierarchy_kwargs(self) -> dict:
        """Return level assignments, level edges, and patch mass if present.

        For a draw returned by HierarchicalGraphs.get, positions are
        available separately as pos when enabled. Use
        HierarchicalGraphs.batch to include optional positions and
        precomputed patch features in the model keyword arguments.
        """
        kwargs = {k: getattr(self, k) for l in range(1, self.n_levels + 1) for k in (f'assign_{l}', f'edge_index_{l}')}
        if hasattr(self, 'patch_mass'): kwargs['patch_mass'] = self.patch_mass
        return kwargs

# Bump when build_hierarchy or the draw sequence changes. Version 1 is the
# original on-disk layout, so existing banks stay usable with this algorithm.
PARTITION_ALGORITHM_VERSION = 1


def bank_tag(edge_source: str, levels: List[float], anchor_floor: float, min_fragment: float, min_region_cells: float,
        px_size: float, locations_fpath: str, anchor_weights: Optional[Dict[str, np.ndarray]] = None) -> str:
    """Return the cache tag of the partition banks of one set of settings.

    The tag names the cache directory. It is a crc32 of the arguments. The
    graphs' own inputs are not part of it. They are in the file name of each
    bank (see HierarchicalGraphs.fingerprint).

    Args:
        edge_source: String that identifies the source of the partition
            edges.
        levels: Partition spacing per level in micrometers.
        anchor_floor: Uniform share of the anchor probabilities.
        min_fragment: Fragment threshold of level 1 in cells.
        min_region_cells: Fragment threshold of the higher levels in cells.
        px_size: Micrometers per location coordinate unit.
        locations_fpath: Path of the locations file. Its absolute path is
            hashed, not its content.
        anchor_weights: Optional mapping from graph key to the anchor weight
            per cell.

    Returns:
        The tag as eight hexadecimal digits.
    """
    tag = zlib.crc32(repr((edge_source, list(levels), anchor_floor, min_fragment, min_region_cells, px_size, os.path.abspath(locations_fpath),
            [(k, zlib.crc32(np.ascontiguousarray(v).tobytes())) for k, v in sorted((anchor_weights or dict()).items())])).encode())
    return f'{tag:08x}'

def _level_edges(lower_edges: np.ndarray, assign: np.ndarray) -> np.ndarray:
    """Return the edges of the coarsened graph, in both directions.

    Args:
        lower_edges: Undirected lower-level edges, shape (E, 2).
        assign: Coarse node of each lower-level node.

    Returns:
        Integer array of shape (2, 2 * n_edges). The second half reverses
        the first.
    """
    e = undirected_edges(assign[lower_edges]) if len(lower_edges) else np.zeros((0, 2), dtype=int)
    return np.hstack([e.T, e.T[::-1]])

class HierarchyBatch:
    """Hold a batch of draws built by HierarchicalGraphs.batch.

    Args:
        x: Cell features, shape (n_cells, n_features).
        edge_index: Cell edges of the disjoint union, shape (2, E).
        batch: Index of each cell's graph in the batch, shape (n_cells,).
        y: Graph labels, shape (n_graphs,).
        hierarchy: Model keyword arguments of the hierarchy (see
            hierarchy_kwargs).
    """
    def __init__(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, y: torch.Tensor, hierarchy: dict):
        self.x, self.edge_index, self.batch, self.y, self._hierarchy = x, edge_index, batch, y, hierarchy

    def hierarchy_kwargs(self) -> dict:
        """Return the stored model inputs for the hierarchy.

        Includes level assignments, level edges, and patch_mass. May
        also include pos and patch_features as configured on the dataset.
        """
        return self._hierarchy

class HierarchicalGraphs:
    """Hold torch graphs with a bank of hierarchical partitions per graph.

    The module docstring describes the banks, the draws and the batch
    fields. The public methods are get (one draw), bank (the stored
    partitions of a graph), batch (a batch of draws on a device), label,
    set_labels, fingerprint and clear_device_cache.

    Args:
        graphs: Mapping from graph key to torch graph (x, edge_index, y).
        coords: Mapping from graph key to the cell coordinates in
            micrometers, shape (n_cells, 2), in the order of the rows of x.
        spacings: Partition spacing per level in micrometers, increasing.
            Its length is the number of levels.
        anchor_weights: Optional mapping from graph key to the anchor
            weight per cell, for example a tumor marker. None gives uniform
            anchors.
        anchor_floor: Uniform share of the anchor probabilities and cell
            share of the patch mass (see hierarchy.build_hierarchy).
        min_fragment: Fragment threshold of level 1 in cells (see
            hierarchy.build_hierarchy).
        min_region_cells: Fragment threshold of the higher levels in cells
            (see hierarchy.build_hierarchy).
        bank_size: Number of draws per graph and seed.
        cache_dirpath: Directory of the cached banks, which already
            includes the bank_tag. None disables the disk cache.

    Attributes:
        seed: Partition seed. It selects the bank of each graph, so draw i
            means draw i of the bank of the current seed.
        partition_edges: Mapping from graph key to the edge_index the
            partitions are built on. None uses the graphs' own edges.
            Setting it invalidates the banks held in memory.
        with_positions: When True, batches carry hierarchy["pos"], the
            cell coordinates. KernelSorbet needs them. Defaults to False.
        device_cache: When True (the default), batch keeps device copies of
            the graphs, draws and positions after their first use. When
            False they are moved to the device for each batch and not kept,
            for datasets whose graphs do not fit on the device together.
            With an SGCStatisticsCache every draw is computed once, so the
            extra transfers are few.
        patch_features: Optional mapping from (graph key, seed, draw index)
            to a tensor of shape (n_patches, k) of extra patch features.
            Defaults to None.
        markers: Names of the feature columns. Attached by
            SORBET.learning.data_loading.load_dataset, not by the
            constructor.
        vertex_ids: Mapping from graph key to the cell IDs in row order.
            Attached by load_dataset, not by the constructor.

    The constructor arguments are stored as attributes of the same names.

    Raises:
        AssertionError: If the number of coordinates of a graph differs
            from its number of cells.
    """
    def __init__(self, graphs: Dict[str, Data], coords: Dict[str, np.ndarray], spacings: List[float],
            anchor_weights: Optional[Dict[str, np.ndarray]] = None, anchor_floor: float = 0.0, min_fragment: float = 5,
            min_region_cells: float = 20, bank_size: int = 20, cache_dirpath: Optional[str] = None):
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
        # (graph key, seed, draw index) -> patches x k (see module docstring)
        self.patch_features = None
        self.with_positions = False # batches carry hierarchy["pos"]
        self._dev_pos = dict()
        self.device_cache = True # see the class docstring
        # graph key -> crc32 of its partition inputs (see fingerprint)
        self._fingerprint = dict()
        # graph key -> edge_index of the partitions (None: the graphs' own)
        self._partition_edges_map = None

    @property
    def seed(self) -> int:
        """Get or set the partition seed.

        The seed selects the bank of each graph. Setting another value
        drops the device copies of the draws.
        """
        return self._seed

    @seed.setter
    def seed(self, value: int):
        if value != self._seed: self._dev_draw = dict()
        self._seed = value

    @property
    def partition_edges(self) -> Optional[Dict[str, torch.Tensor]]:
        """Get or set the cell edges used for partitioning, by graph key.

        None uses the model's cell edges. Setting this property invalidates
        in-memory fingerprints, banks, level edges, and cached device draws.
        """
        return self._partition_edges_map

    @partition_edges.setter
    def partition_edges(self, value: Optional[Dict[str, torch.Tensor]]):
        self._partition_edges_map = value
        self._fingerprint, self._cell_edges, self._bank, self._dev_draw = dict(), dict(), dict(), dict()

    def fingerprint(self, graph_fname: str) -> int:
        """Return the crc32 of the inputs of the partitions of a graph.

        The inputs are the cell count, the partition edges in order, the
        coordinates and, when set, the anchor weights. The value is kept
        until partition_edges is set.

        Args:
            graph_fname: Graph key.

        Returns:
            The checksum as an unsigned 32-bit int.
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
        """Return the label of a graph as an int.

        The label is the first element of y, whatever shape y is stored in.

        Args:
            graph_fname: Graph key.
        """
        return int(self.graphs[graph_fname].y.reshape(-1)[0])

    def _partition_edges(self, graph_fname: str) -> torch.Tensor:
        """Return the edge_index the partitions of a graph are built on."""
        return self.graphs[graph_fname].edge_index if self.partition_edges is None else self.partition_edges[graph_fname]

    def _cache_fpath(self, graph_fname: str) -> Optional[str]:
        """Return the path of the cached bank of a graph (None: no cache)."""
        if self.cache_dirpath is None: return None
        version = '' if PARTITION_ALGORITHM_VERSION == 1 else f'_v{PARTITION_ALGORITHM_VERSION}'
        return os.path.join(self.cache_dirpath, f'{os.path.splitext(graph_fname)[0]}_s{self.seed}_n{self.bank_size}_{self.fingerprint(graph_fname):08x}{version}.npz')

    def bank(self, graph_fname: str) -> List[List[np.ndarray]]:
        """Return the bank of a graph for the current seed.

        The bank is taken from memory, read from the disk cache or built
        with hierarchy.build_hierarchy, in that order. A new bank is written
        to the disk cache. Its draws come from one generator seeded with the
        seed and the crc32 of the graph key.

        Args:
            graph_fname: Graph key.

        Returns:
            A list of bank_size draws. Each draw is a list with one integer
            array per level. The first array, shape (n_cells,), is the patch
            of each cell. The array of a higher level l is the level-l node
            of each level-(l - 1) node.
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
        # One random stream per seed and graph key.
        rng = np.random.default_rng([self.seed, zlib.crc32(graph_fname.encode())])
        bank = list()
        for _ in range(self.bank_size):
            h = build_hierarchy(self.coords[graph_fname], self._partition_edges(graph_fname).numpy(), self.spacings, rng,
                    None if self.anchor_weights is None else self.anchor_weights[graph_fname], self.anchor_floor,
                    self.min_fragment, self.min_region_cells)
            bank.append([h.cell_groups(1), *h.parent[1:]])
        if fpath is not None:
            os.makedirs(self.cache_dirpath, exist_ok=True)
            # Atomic write: parallel runs never read a half-written bank.
            tmp = f'{fpath[:-4]}.{os.getpid()}.tmp.npz'
            np.savez_compressed(tmp, **{n: a for i, entry in enumerate(bank) for n, a in zip(names(i), entry)})
            os.replace(tmp, fpath)
        self._bank[key] = bank
        return bank

    def get(self, graph_fname: str, index: int) -> HierarchyData:
        """Return one graph with a partition draw from the current seed.

        Args:
            graph_fname: Graph key.
            index: Zero-based index of the draw in the bank of the graph.

        Returns:
            HierarchyData with cell features, model edges, a one-element
            label tensor, level assignments and edges, and patch mass.
            When with_positions is enabled, pos contains cell positions
            in micrometers in cell row order. Precomputed patch features
            are supplied by batch instead.

        Raises:
            IndexError: If index is not below bank_size.
        """
        g = self.graphs[graph_fname]
        if graph_fname not in self._cell_edges:
            self._cell_edges[graph_fname] = undirected_edges(self._partition_edges(graph_fname).numpy())
        # One label per graph.
        data = HierarchyData(x=g.x, edge_index=g.edge_index, y=g.y.reshape(-1)[:1])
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
        """Return the patch mass of each patch of a draw.

        The patch mass is the patch's share of the graph's anchor weight
        mixed with its share of the cells (see the module docstring).

        Args:
            graph_fname: Graph key.
            patch: Patch index of each cell, shape (n_cells,).
            n_patches: Number of patches.

        Returns:
            Float64 array of shape (n_patches,) that sums to 1.
        """
        mass = np.bincount(patch, minlength=n_patches) / len(patch)
        if self.anchor_weights is not None:
            w = self.anchor_weights[graph_fname]
            if w.sum() > 0:
                mass = (1 - self.anchor_floor) * np.bincount(patch, weights=w / w.sum(), minlength=n_patches) + self.anchor_floor * mass
        return mass

    def batch(self, graph_fnames: List[str], indices: List[int], device: torch.device) -> "HierarchyBatch":
        """Combine partition draws into one disjoint batch on the device.

        With device_cache set, the tensors of each graph and draw stay on
        the device for later batches. A call with another device clears
        these copies first.

        Args:
            graph_fnames: Graph keys in batch order.
            indices: One zero-based draw index per graph, in the same order.
            device: Device for the returned tensors.

        Returns:
            HierarchyBatch with graph labels in input order and cell-to-graph
            indices in batch. Cell and hierarchy indices are offset within
            their levels. The hierarchy includes patch_mass and may include
            pos (cell rows by two coordinates in micrometers) and
            patch_features (one row per patch, in patch index order).

        Raises:
            IndexError: If a draw index is not below bank_size.
        """
        # The device caches hold the tensors of one device.
        if self._cache_device != str(torch.device(device)):
            self.clear_device_cache(); self._cache_device = str(torch.device(device))
        xs, eis, ys, bs = list(), list(), list(), list()
        levels = defaultdict(lambda: ([], [])) # l -> (assigns, edge indices)
        # offsets: l -> nodes so far (l = 0 is the cells)
        masses, offsets, extras, poss = list(), defaultdict(int), list(), list()
        # With device_cache False these are per-call dictionaries, released
        # with the batch. The tensors are the same but are not kept on the
        # device.
        dev_graph, dev_draw, dev_pos = (self._dev_graph, self._dev_draw, self._dev_pos) if self.device_cache else (dict(), dict(), dict())
        for k, (gf, index) in enumerate(zip(graph_fnames, indices)):
            if gf not in dev_graph:
                g = self.graphs[gf]
                dev_graph[gf] = (g.x.to(device), g.edge_index.to(device), g.y.reshape(-1)[:1].to(device))
            key = (gf, self.seed, index)
            if key not in dev_draw:
                d = self.get(gf, index)
                dev_draw[key] = ([(getattr(d, f'assign_{l}').to(device), getattr(d, f'edge_index_{l}').to(device),
                        getattr(d, f'num_nodes_{l}')) for l in range(1, d.n_levels + 1)], d.patch_mass.to(device))
            x, ei, y = dev_graph[gf]
            draw, mass = dev_draw[key]
            xs.append(x); eis.append(ei + offsets[0]); ys.append(y)
            bs.append(torch.full((x.size(0),), k, dtype=torch.long, device=device))
            for l, (a, lei, n) in enumerate(draw, start=1):
                levels[l][0].append(a + offsets[l]); levels[l][1].append(lei + offsets[l])
                offsets[l] += n
            offsets[0] += x.size(0)
            masses.append(mass)
            if self.patch_features is not None: extras.append(self.patch_features[key].to(device))
            if self.with_positions:
                if gf not in dev_pos: dev_pos[gf] = torch.as_tensor(self.coords[gf], dtype=torch.double).to(device)
                poss.append(dev_pos[gf])
        hierarchy = {'patch_mass': torch.cat(masses)}
        if self.with_positions: hierarchy['pos'] = torch.cat(poss)
        if self.patch_features is not None: hierarchy['patch_features'] = torch.cat(extras)
        for l, (a, lei) in levels.items():
            hierarchy[f'assign_{l}'], hierarchy[f'edge_index_{l}'] = torch.cat(a), torch.cat(lei, dim=1)
        return HierarchyBatch(torch.cat(xs), torch.cat(eis, dim=1), torch.cat(bs), torch.cat(ys), hierarchy)

    def set_labels(self, labels: dict):
        """Replace the labels of graphs and drop their device copies.

        An SGCStatisticsCache of the dataset keeps its own copy of the
        labels. Update it with SGCStatisticsCache.set_labels as well.

        Args:
            labels: Mapping from graph key to the new label, for example a
                label permutation. Graphs outside the mapping keep their
                label.
        """
        for gf, y in labels.items():
            self.graphs[gf].y = torch.tensor([int(y)])
            self._dev_graph.pop(gf, None)

    def clear_device_cache(self):
        """Free the device copies of the graphs, draws and positions.

        The next batch rebuilds them.
        """
        self._dev_graph, self._dev_draw, self._dev_pos = dict(), dict(), dict()
