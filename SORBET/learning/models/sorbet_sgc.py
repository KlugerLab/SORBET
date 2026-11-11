"""SGC patch model (SGCSorbet): parameter-free neighbour propagation on the cell graph, learned per-patch pooling and a
linear head per level-1 patch of a hierarchical partition (../hierarchy.py, ../dataset_hierarchical.py), read out per
graph. The reference model of the screens (sgc_nf: hops 2, the defaults).

Structure:
    - Standardization of the cell features by fixed statistics (input_mean / input_sd; e.g. input_standardization over
      all cells of all graphs: label-free)
    - Propagation (no learned weights; SGC, Wu et al. 2019): the cell embedding [x | S x | ... | S^K x], K = `hops`, with
      S the mean over a cell's neighbours (`propagation` mean; a cell without neighbours keeps its value) or the GCN
      normalization D^-1/2 (A + I) D^-1/2 of torch_geometric's SGConv (`sgconv`); optionally followed by
        - `ppr`: the personalized-PageRank smoothing (APPNP, Gasteiger et al. 2019) h <- (1 - alpha) S h + alpha x,
          `ppr_steps` times from x (with hops, a SIGN-style set of fixed operators, Frasca et al. 2020)
        - `aggregators`: fixed (unweighted) neighbour aggregations of x among max, min, std (as PNA's aggregators,
          Corso et al. 2020, without learned weights; a cell without neighbours: its value, std 0)
    - Per patch and column: the statistics `stats` (max, mean, q<percent>) of its cells, combined by a learned softmax
      mixture per column; standardized (BatchNorm1d without learned parameters), clipped to +- head_clip
    - Linear head -> one logit per patch
    - Readout: graph logit = sum over the graph's patches of a_p * logit_p, a_p uniform (`mean`) or the patch's marker
      mass (`marker`; HierarchyData.patch_mass); with a calibration (set_calibration; ../train_sgc.py fits it on
      out-of-fold logits), alpha * that / scale + beta. With pool_stats other than ["mean"], the readout is a mixture of
      readout-weighted statistics of the graph's patch logits (mean, max, q<percent>: weighted quantiles interpolated
      between the weight midpoints), with mixture weights fitted with the calibration (equal before)
Loss: per-patch BCE with the graph's label (each graph weighted equally; within a graph, patches weighted equally or by
marker mass, `instance_weight`) + l2_penalty * the squared head weights (../train_sgc.py l2_from_C maps C to it).

The columns after x (S x, ...) are graph-derived: forward_full(..., ablate=True) sets them to their training mean (0
after standardization), so the difference to the full model is what the propagation contributes.

Representations (for the interpretability analyses, ../../reasoning/patch_embeddings.py): represent(st) gives a patch's
mixed statistics and their standardized form rn (the head's input: patch logit = w . rn + b); patch_embedding gives rn and
the head-weighted rn * w (its coordinates sum to the logit minus b) per patch; cell_niche_embedding the same for each
cell's k-hop neighbourhood on the cell graph pooled as a patch (the cell's niche; optionally without the cell itself;
k = 0: the cell's own columns as a one-cell patch, i.e. the patch standardization of its input), so cells and patches
share one space.

SGCSorbetFast (sorbet_sgc_fast.py) is the same model with the per-patch statistics cached per (graph, draw): they have no
learned weights before them. Both have the same parameters (state dicts are interchangeable). KernelSorbet
(sorbet_kernel.py) replaces the propagation by Gaussian distance-kernel means (cell_columns); all else is shared.
"""
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import BatchNorm1d, Linear, Parameter, BCEWithLogitsLoss
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from .base import BaseGraphModel
from .model_specification import StructureSpecification
from ._pooling import group_pool

_SGCSORBETSpecification = StructureSpecification(
        model_serializable_parameters = [],
        model_non_serializable_parameters = [("l2_penalty", float, True), ("head_clip", float, False)],
        model_input_specifier = "in_channel",
        random_seed_specifier = "random_seed"
        )

def khop_pairs(edge_index: Tensor, n: int, hops: int, exclude_center: bool = False):
    """(centers, members): every cell within `hops` hops of each center on the graph (the center included unless
    exclude_center), as two index tensors on edge_index's device
    """
    import numpy as np
    import scipy.sparse as sp
    ei = edge_index.detach().cpu().numpy()
    A = sp.csr_matrix((np.ones(ei.shape[1], dtype=bool), (ei[1], ei[0])), shape=(n, n)) + sp.identity(n, dtype=bool, format='csr')
    R = sp.identity(n, dtype=bool, format='csr')
    for _ in range(hops): R = (R @ A).astype(bool)
    R = R.tocoo()
    keep = R.row != R.col if exclude_center else np.ones(len(R.row), dtype=bool)
    return (torch.from_numpy(R.row[keep].astype(np.int64)).to(edge_index.device),
            torch.from_numpy(R.col[keep].astype(np.int64)).to(edge_index.device))

def weighted_quantile(v: Tensor, w: Tensor, q: float) -> Tensor:
    """The weighted q-quantile of the values v (weights w, summing to 1), interpolated between the weight midpoints
    (Hazen's rule for equal weights; as the stage-2 pooling of the screens)
    """
    vs, order = torch.sort(v)
    ws = w[order]
    cum = torch.cumsum(ws, 0) - 0.5 * ws
    n = v.numel()
    k = int(min(max(int((cum <= q).sum()) - 1, 0), n - 1))
    hi = min(k + 1, n - 1)
    if hi == k: return vs[k]
    t = ((q - cum[k]) / (cum[hi] - cum[k]).clamp(min=1e-12)).clamp(0, 1)
    return vs[k] + t * (vs[hi] - vs[k])

def readout_statistics(logit: Tensor, a: Tensor, patch_graph: Tensor, n_graphs: int, stats: List[str]) -> Tensor:
    """Per graph, the readout-weighted statistics of its patch logits (graphs x stats): mean, max, q<percent>
    """
    out = torch.zeros(n_graphs, len(stats), device=logit.device, dtype=logit.dtype)
    for k, s in enumerate(stats):
        if s == "mean":
            out[:, k] = torch.zeros(n_graphs, device=logit.device, dtype=logit.dtype).index_add_(0, patch_graph, a * logit)
            continue
        for g in range(n_graphs):
            m = patch_graph == g
            if s == "max": out[g, k] = logit[m].max()
            elif s.startswith("q"): out[g, k] = weighted_quantile(logit[m], a[m] / a[m].sum().clamp(min=1e-12), int(s[1:]) / 100)
            else: raise ValueError(f'Unknown readout statistic {s}; use mean, max or q<percent>')
    return out

def operator(x: Tensor, edge_index: Tensor, propagation: str = "mean"):
    """The propagation S as a function h -> S h (see module docstring)
    """
    src, dst = edge_index
    if propagation == "mean":
        deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))[:, None]
        def S(h): # neighbour mean (a cell without neighbours keeps its value)
            return torch.where(deg > 0, torch.zeros_like(h).index_add_(0, dst, h[src]) / deg.clamp(min=1), h)
    elif propagation == "sgconv": # as torch_geometric.nn.SGConv (without its linear layer)
        ei, w = gcn_norm(edge_index, None, x.size(0), add_self_loops=True, dtype=x.dtype)
        def S(h):
            return torch.zeros_like(h).index_add_(0, ei[1], w[:, None] * h[ei[0]])
    else:
        raise ValueError(f'Unknown propagation {propagation}; use mean or sgconv')
    return S

def propagate(x: Tensor, edge_index: Tensor, hops: int, propagation: str = "mean", ppr: bool = False, alpha: float = 0.1,
        ppr_steps: int = 10, aggregators: Sequence[str] = ()) -> Tensor:
    """[x | S x | ... | S^hops x | PPR x | neighbour aggregations] (see module docstring)
    """
    hs, h = [x], x
    if hops == 0 and not ppr and not aggregators: return x
    S = operator(x, edge_index, propagation)
    for _ in range(hops):
        h = S(h); hs.append(h)
    if ppr:
        h = x
        for _ in range(ppr_steps): h = (1 - alpha) * S(h) + alpha * x
        hs.append(h)
    if aggregators:
        src, dst = edge_index
        deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))[:, None]
        for a in aggregators:
            if a in ("max", "min"):
                v = torch.zeros_like(x).scatter_reduce(0, dst[:, None].expand(-1, x.size(1)), x[src], reduce='a' + a, include_self=False)
                hs.append(torch.where(deg > 0, v, x))
            elif a == "std":
                m = torch.zeros_like(x).index_add_(0, dst, x[src]) / deg.clamp(min=1)
                sq = torch.zeros_like(x).index_add_(0, dst, x[src] ** 2) / deg.clamp(min=1)
                hs.append(torch.where(deg > 0, torch.sqrt((sq - m * m).clamp(min=0) + 1e-8), torch.zeros_like(x)))
            else:
                raise ValueError(f'Unknown aggregator {a}; use max, min or std')
    return torch.cat(hs, 1)

class PatchSorbet(BaseGraphModel):
    """The shared patch model (see module docstring): everything after the cell embedding. Subclasses set their
    architecture, then call _setup, and define cell_columns (the cells' embedding, its first in_channel columns the
    standardized input) and config (what the embedding depends on, for the statistics cache)
    """

    def config(self) -> tuple:
        """What the cell columns depend on besides the input standardization (the statistics cache's signature)
        """
        raise NotImplementedError

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """The cells' embedding (cells x n_columns): the standardized input, then the model's derived columns
        """
        raise NotImplementedError

    def get_cell_embedding(self, x, edge_index, batch):
        """See base.py for specification; the model's cell embedding (cell_columns; models that need positions,
        KernelSorbet, also take pos)
        """
        return self.cell_columns(x, edge_index, batch)

    def _setup(self, in_channel, n_blocks, stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
            n_columns: Optional[int] = None, learn_mixture: bool = True, pool_stats: List[str] = ["mean"]):
        """Everything after the cell columns ([x | n_blocks graph-derived blocks of in_channel columns]; n_columns: the
        number of cell columns instead, the first in_channel the input)
        """
        assert readout in ("mean", "marker") and instance_weight in ("graph", "marker"), 'readout mean | marker, instance_weight graph | marker'
        self.in_channel = in_channel
        self.stats, self.readout, self.instance_weight = list(stats), readout, instance_weight
        self.head_clip, self.l2_penalty = head_clip, l2_penalty
        self.F = in_channel * (1 + n_blocks) if n_columns is None else n_columns
        mu = torch.zeros(in_channel) if input_mean is None else torch.as_tensor(input_mean, dtype=torch.float).reshape(-1)
        sd = torch.ones(in_channel) if input_sd is None else torch.as_tensor(input_sd, dtype=torch.float).reshape(-1)
        assert len(mu) == len(sd) == in_channel, 'input_mean / input_sd: one value per input feature'
        self.register_buffer("input_mean", mu.clone()); self.register_buffer("input_sd", sd.clone())
        gm = torch.zeros(self.F, dtype=torch.bool); gm[in_channel:] = True
        self.register_buffer("graph_mask", gm) # the propagated (graph-derived) columns
        self.theta = Parameter(torch.zeros(self.F, len(self.stats)), requires_grad=learn_mixture) # per column, the mixture of the statistics (zeros: equal)
        self.learn_mixture, self.pool_stats = learn_mixture, list(pool_stats)
        assert self.pool_stats and all(s in ("mean", "max") or (s.startswith("q") and s[1:].isdigit()) for s in self.pool_stats), 'pool_stats: mean, max, q<percent>'
        self.register_buffer("pool_weights", torch.full((len(self.pool_stats),), 1.0 / len(self.pool_stats))) # readout mixture (set_calibration)
        self.norm = BatchNorm1d(self.F, affine=False, momentum=bn_momentum)
        self.head = Linear(self.F, 1)
        # calibration (set_calibration): graph logit = alpha * readout / scale + beta; off: the readout
        self.register_buffer("cal_alpha", torch.ones(())); self.register_buffer("cal_beta", torch.zeros(()))
        self.register_buffer("cal_scale", torch.ones(())); self.register_buffer("calibrated", torch.zeros((), dtype=torch.bool))
        self.loss_function = BCEWithLogitsLoss()
        self.output_nonlin = torch.sigmoid

    def set_calibration(self, alpha: float, beta: float, scale: float = 1.0, pool_weights: Optional[Sequence[float]] = None):
        """Graph logit = alpha * (readout of the patch logits) / scale + beta
        """
        self.cal_alpha.fill_(float(alpha)); self.cal_beta.fill_(float(beta)); self.cal_scale.fill_(float(scale))
        if pool_weights is not None:
            assert len(pool_weights) == len(self.pool_stats), 'pool_weights: one per pool statistic'
            self.pool_weights.copy_(torch.as_tensor(list(pool_weights), dtype=self.pool_weights.dtype))
        self.calibrated.fill_(True)

    def patch_statistics(self, x: Tensor, edge_index: Tensor, assign_1: Tensor, n_patches: int, batch: Optional[Tensor] = None,
            pos: Optional[Tensor] = None) -> Tensor:
        """Per patch, the statistics of every column (patches x stats x F); no learned weights
        """
        return self.pool_statistics(self.cell_columns(x, edge_index, batch, pos), assign_1, n_patches)

    def pool_statistics(self, h: Tensor, assign_1: Tensor, n_patches: int) -> Tensor:
        """Per patch, the statistics of every column of the cell embedding h (patches x stats x F)
        """
        return group_pool(h, assign_1, n_patches, self.stats).view(n_patches, len(self.stats), self.F)

    def represent(self, st: Tensor):
        """Per row of statistics st (rows x stats x F): the mixed statistics r and their standardized, clipped form rn
        (the head's input)
        """
        r = (st * torch.softmax(self.theta, 1).T[None]).sum(1)
        if self.training and r.size(0) > 1: rn = self.norm(r)
        else: rn = F.batch_norm(r, self.norm.running_mean, self.norm.running_var, training=False, eps=self.norm.eps)
        if self.head_clip > 0: rn = rn.clamp(-self.head_clip, self.head_clip)
        return r, rn

    def forward_stats(self, st: Tensor, patch_graph: Tensor, n_graphs: int, patch_mass: Tensor, ablate: bool = False) -> Dict[str, Tensor]:
        """The model from the per-patch statistics (patch_statistics; patch_graph: patch -> graph)
        """
        _, rn = self.represent(st)
        if ablate: rn = torch.where(self.graph_mask[None], torch.zeros_like(rn), rn)
        logit = self.head(rn)[:, 0]
        mass = patch_mass.to(logit.dtype)
        a = self._within_graph(mass if self.readout == "marker" else torch.ones_like(mass), patch_graph, n_graphs)
        m = torch.zeros(n_graphs, device=logit.device, dtype=logit.dtype).index_add_(0, patch_graph, a * logit)
        rs = m[:, None]
        if self.pool_stats != ["mean"] and not self.training: # the readout mixture (the training loss is per patch)
            rs = readout_statistics(logit, a, patch_graph, n_graphs, self.pool_stats)
            m = rs @ self.pool_weights.to(rs.dtype)
        graph = self.cal_alpha * m / self.cal_scale + self.cal_beta if bool(self.calibrated) else m
        return {"instance": logit, "graph": graph, "readout": m, "readout_stats": rs, "patch_graph": patch_graph, "attention": a,
                "instance_weight": self._within_graph(mass if self.instance_weight == "marker" else torch.ones_like(mass), patch_graph, n_graphs)}

    def forward_full(self, x: Tensor, edge_index: Tensor, batch: Tensor, ablate: bool = False, **hierarchy) -> Dict[str, Tensor]:
        """Patch logits ("instance"), graph logits ("graph"; calibrated when set), the uncalibrated readout ("readout")
        and the readout statistics ("readout_stats": graphs x 1, the weighted mean, in training; graphs x pool_stats in
        eval), patch -> graph ("patch_graph"), readout weights ("attention") and loss weights ("instance_weight") per
        patch, from a HierarchicalGraphs batch (patch ids 0 .. P - 1, each with at least one cell)
        """
        a1 = hierarchy["assign_1"]
        P = int(a1.max()) + 1
        assert int(torch.bincount(a1, minlength=P).min()) > 0, 'forward_full: patch ids must be contiguous (empty patches)'
        n_graphs = int(batch.max()) + 1
        pg = torch.zeros(P, dtype=torch.long, device=x.device).scatter_(0, a1, batch)
        st = self.patch_statistics(x, edge_index, a1, P, batch, hierarchy.get("pos"))
        return self.forward_stats(st, pg, n_graphs, hierarchy["patch_mass"], ablate)

    def _embedding(self, st: Tensor) -> Dict[str, Tensor]:
        _, rn = self.represent(st)
        w = self.head.weight[0]
        return {"standardized": rn, "weighted": rn * w, "logit": rn @ w + self.head.bias[0]}

    @torch.no_grad()
    def patch_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor, **hierarchy) -> Dict[str, Tensor]:
        """Per patch of a HierarchicalGraphs batch (the model in eval mode): "standardized" rn (patches x F), "weighted"
        rn * w, "logit" (= the sum of weighted + b), "patch_graph", "mass" (switches to eval mode for the call)
        """
        was = self.training
        self.eval()
        try:
            return self._patch_embedding(x, edge_index, batch, **hierarchy)
        finally:
            self.train(was)

    def _patch_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor, **hierarchy) -> Dict[str, Tensor]:
        a1 = hierarchy["assign_1"]
        P = int(a1.max()) + 1
        st = self.patch_statistics(x, edge_index, a1, P, batch, hierarchy.get("pos"))
        out = self._embedding(st)
        out["patch_graph"] = torch.zeros(P, dtype=torch.long, device=x.device).scatter_(0, a1, batch)
        out["mass"] = hierarchy["patch_mass"]
        return out

    @torch.no_grad()
    def cell_niche_embedding(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None,
            hops: int = 2, exclude_center: bool = False, chunk: int = 512) -> Dict[str, Tensor]:
        """Per cell, its niche (the cells within `hops` hops on the cell graph; without the cell with exclude_center)
        pooled as a patch: "standardized", "weighted", "logit" as patch_embedding, and "empty" (cells whose niche has no
        cells, only with exclude_center: representation 0, logit b). chunk: columns pooled at a time (bounds the pooling
        memory; the statistics of all cells, cells x stats x F, are held on the device). Switches to eval mode for the call
        """
        was = self.training
        self.eval()
        try:
            return self._cell_niche_embedding(x, edge_index, batch, pos, hops, exclude_center, chunk)
        finally:
            self.train(was)

    def _cell_niche_embedding(self, x, edge_index, batch, pos, hops, exclude_center, chunk) -> Dict[str, Tensor]:
        h = self.cell_columns(x, edge_index, batch, pos)
        n = h.size(0)
        centers, members = khop_pairs(edge_index, n, hops, exclude_center)
        counts = torch.bincount(centers, minlength=n)
        valid = counts > 0
        compact = torch.cumsum(valid.long(), 0) - 1 # center -> its row among the cells with a niche
        nv = int(valid.sum())
        st = torch.zeros(n, len(self.stats), self.F, device=h.device, dtype=h.dtype)
        if nv:
            parts = [group_pool(h[members, j:j + chunk], compact[centers], nv, self.stats).view(nv, len(self.stats), -1)
                     for j in range(0, self.F, chunk)]
            st[valid] = torch.cat(parts, 2)
        out = self._embedding(st)
        for k in ("standardized", "weighted"): out[k][~valid] = 0
        out["logit"][~valid] = self.head.bias[0]
        out["empty"] = ~valid
        return out

    @staticmethod
    def _within_graph(w: Tensor, patch_graph: Tensor, n_graphs: int) -> Tensor:
        """Patch weights normalized to sum to one within each graph
        """
        return w / torch.zeros(n_graphs, device=w.device, dtype=w.dtype).index_add_(0, patch_graph, w)[patch_graph].clamp(min=1e-12)

    def forward(self, x, edge_index, batch, **hierarchy):
        """See base.py for specification; graph logits
        """
        return self.forward_full(x, edge_index, batch, **hierarchy)["graph"]

    def graph_probabilities(self, out: Dict[str, Tensor]) -> Tensor:
        """Graph predictions from forward_full: the sigmoid of the (calibrated) graph logit
        """
        return self.output_nonlin(out["graph"])

    def mean_patch_probabilities(self, out: Dict[str, Tensor]) -> Tensor:
        """The readout-weighted mean patch probability per graph (the stage-1 score, without calibration)
        """
        p = self.output_nonlin(out["instance"])
        return torch.zeros_like(out["graph"]).index_add_(0, out["patch_graph"], out["attention"] * p)

    def predict(self, x, edge_index, batch, **hierarchy):
        """See base.py for specification
        """
        return self.graph_probabilities(self.forward_full(x, edge_index, batch, **hierarchy))

    def data_loss(self, out: Dict[str, Tensor], labels: Tensor) -> Tensor:
        """Per-patch BCE with the graph's label, weighted (out["instance_weight"]), each graph weighted equally
        """
        logit, pg = out["instance"], out["patch_graph"]
        n_graphs = out["graph"].size(0)
        y = labels.reshape(-1)[pg].to(logit.dtype)
        return (out["instance_weight"] / n_graphs * F.binary_cross_entropy_with_logits(logit, y, reduction='none')).sum()

    def penalty(self) -> Tensor:
        return self.l2_penalty * (self.head.weight ** 2).sum()

    def loss(self, out: Dict[str, Tensor], labels: Tensor) -> Tensor:
        """The data loss plus the L2 penalty
        """
        return self.data_loss(out, labels) + self.penalty()

    def get_loss_function(self, predictions: Tensor, labels: Tensor) -> Tensor:
        """See base.py for specification; graph loss only (use loss() with forward_full for the training objective)
        """
        return self.loss_function(predictions, labels.to(predictions.dtype))

    def get_subgraph_embedding(self, x, edge_index, batch):
        """Not defined: the instances are patches of a partition (see forward_full)
        """
        raise NotImplementedError

    @staticmethod
    def get_model_specification() -> StructureSpecification:
        """See base.py for specification
        """
        return _SGCSORBETSpecification


class SGCSorbet(PatchSorbet):
    """See module docstring
    """

    def __init__(self,
            in_channel: int,
            hops: int = 2,
            propagation: str = "mean",
            ppr: bool = False,
            alpha: float = 0.1,
            ppr_steps: int = 10,
            aggregators: List[str] = [],
            stats: List[str] = ["max", "mean", "q90", "q75"],
            learn_mixture: bool = True,
            pool_stats: List[str] = ["mean"],
            readout: str = "marker",
            instance_weight: str = "marker",
            head_clip: float = 5.0,
            bn_momentum: float = 0.1,
            l2_penalty: float = 0.0,
            input_mean: Optional[Sequence[float]] = None,
            input_sd: Optional[Sequence[float]] = None,
            random_seed: Optional[int] = None
            ):
        """
        Args:
            in_channel: number of input features per cell
            hops: propagation steps K (0: the linear patch model)
            propagation: mean (neighbour mean) or sgconv (GCN normalization with self-loops)
            ppr, alpha, ppr_steps: + the personalized-PageRank block (teleport alpha, ppr_steps iterations)
            aggregators: + fixed neighbour aggregations of the input (max, min, std)
            stats: per-patch statistics mixed per column (max, mean, q<percent>)
            learn_mixture: learn the per-column mixture of the statistics (False: fixed equal weights)
            pool_stats: the readout's statistics of the patch logits (["mean"]: the weighted mean; several: a mixture
                fitted with the calibration, see module docstring)
            readout: mean (uniform over a graph's patches) or marker (weighted by the patches' marker mass)
            instance_weight: patch weights in the loss, graph (uniform) or marker
            head_clip: clip of the standardized patch columns (0: none)
            bn_momentum: momentum of the standardization's running statistics (one update per training step; 1: the
                last step's statistics)
            l2_penalty: on the squared head weights
            input_mean, input_sd: cell standardization (None: 0 / 1)
            random_seed: seeds torch before the parameters are initialized (None: the current state)
        """
        super().__init__()
        if random_seed is not None: torch.manual_seed(random_seed)
        assert propagation in ("mean", "sgconv"), 'propagation mean | sgconv'
        assert set(aggregators) <= {"max", "min", "std"}, 'aggregators: max, min, std'
        self.hops, self.propagation = hops, propagation
        self.ppr, self.alpha, self.ppr_steps, self.aggregators = bool(ppr), float(alpha), int(ppr_steps), list(aggregators)
        self._setup(in_channel, hops + int(self.ppr) + len(self.aggregators), stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                learn_mixture=learn_mixture, pool_stats=pool_stats)

    def config(self) -> tuple:
        """What the cell columns depend on (besides the data)
        """
        return ("sgc", self.in_channel, self.hops, self.propagation, self.ppr, self.alpha, self.ppr_steps, tuple(self.aggregators))

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """The standardized, propagated cell embedding (cells x F); batch, pos: unused (see KernelSorbet)
        """
        return propagate((x - self.input_mean) / self.input_sd, edge_index, self.hops, self.propagation, self.ppr, self.alpha,
                self.ppr_steps, self.aggregators)

    def get_cell_embedding(self, x, edge_index, batch):
        """See base.py for specification; [x | S x | ... | S^K x] of the standardized cells
        """
        return self.cell_columns(x, edge_index, batch)

