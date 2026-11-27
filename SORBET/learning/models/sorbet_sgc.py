"""Define the SGC patch model and the base class of the patch models.

SGCSorbet has a parameter-free neighbor propagation on the cell graph, a
learned per-patch pooling and a linear head per level-1 patch of a
hierarchical partition (SORBET.learning.hierarchy,
SORBET.learning.dataset_hierarchical). The patch logits are read out per
graph. PatchSorbet holds everything after the cell embedding and is shared
by all patch models.

Structure:
    1. Standardization. The cell features are standardized by fixed
       statistics (input_mean, input_sd), for example those of
       SORBET.learning.train_sgc.input_standardization over the cells of
       the training graphs.
    2. Propagation. There are no learned weights (SGC, Wu et al. 2019). The
       cell embedding is [x | S x | ... | S^K x] with K = hops. S is the
       mean over a cell's neighbors (propagation "mean"; a cell without
       neighbors keeps its value) or the GCN normalization
       D^-1/2 (A + I) D^-1/2 of torch_geometric's SGConv ("sgconv"). Two
       optional blocks follow:
         - ppr: the personalized-PageRank smoothing (APPNP, Gasteiger et
           al. 2019), h <- (1 - alpha) S h + alpha x, ppr_steps times from
           x. With hops this is a SIGN-style set of fixed operators
           (Frasca et al. 2020).
         - aggregators: fixed, unweighted neighbor aggregations of x among
           max, min and std. They are the aggregators of PNA (Corso et al.
           2020) without learned weights. A cell without neighbors keeps
           its value (std: 0).
    3. Pooling. Per patch and column, the statistics stats (max, mean, sd,
       q<percent>) of its cells are combined by a learned softmax mixture
       per column. The result is standardized (BatchNorm1d without learned
       parameters) and clipped to +- head_clip.
    4. Head. A linear head gives one logit per patch.
    5. Readout. The graph logit is the sum over the graph's patches of
       a_p * logit_p. The readout weights a_p are uniform (readout "mean")
       or the patch mass (readout "marker"; HierarchyData.patch_mass). With
       a calibration (set_calibration; SORBET.learning.train_sgc fits it on
       out-of-fold readouts) the graph logit is
       alpha * readout / scale + beta. With pool_stats other than ["mean"],
       the readout is a mixture of readout-weighted statistics of the
       graph's patch logits (mean, max, q<percent>; weighted quantiles are
       interpolated between the weight midpoints). The mixture weights are
       fitted with the calibration and are equal before.
       With reweight "softmax" or "gated", the readout weights are
       reweighted per patch in eval mode (readout_scores,
       reweight_readout): a_p is multiplied by exp(score_p) and normalized
       within the graph. The score is tau * logit_p / scale ("softmax",
       one parameter; tau = 0 is the fixed weights, large tau approaches
       the maximum) or the gated attention of Ilse et al. (2018) on the
       input of the head ("gated"), w . (tanh(V rn_p) * sigmoid(U rn_p)).
       The readout stays additive in the patch logits (Javed et al. 2022).
       The parameters are fitted with the calibration
       (SORBET.learning.train_sgc.fit_readout_weights) and are 0 before,
       which gives the fixed weights.

Loss:
    The loss is the per-patch BCE with the graph's label plus l2_penalty
    times the squared head weights
    (SORBET.learning.train_sgc.l2_from_C maps C to l2_penalty). Each graph
    is weighted equally. Within a graph the patches are weighted equally or
    by patch mass (instance_weight).

Output keys:
    The output dictionary of forward_full stores the patch logits under
    "instance" and the fixed readout weights (uniform or patch mass) under
    "attention". "readout_weight" holds the weights the readout used, which
    differ from "attention" only with reweight.

Ablation:
    The columns after x (S x, ...) are graph-derived.
    forward_full(..., ablate=True) sets them to their training mean (0
    after standardization), so the difference to the full model is what the
    propagation contributes.

Representations (for the interpretability analyses in
SORBET.reasoning.patch_embeddings):
    represent(st) gives the mixed statistics of a patch and their
    standardized form rn. rn is the input of the head, so the patch logit
    is w . rn + b. patch_embedding gives rn and the head-weighted rn * w
    per patch. The coordinates of rn * w sum to the logit minus b.

    cell_niche_embedding gives the same for the k-hop neighborhood of each
    cell on the cell graph, pooled as a patch. This is the niche of the
    cell, optionally without the cell itself. With k = 0 the niche is the
    cell's own columns as a one-cell patch, that is, the patch
    standardization of its input. Cells and patches therefore share one
    space.

Related models:
    SGCSorbetFast (sorbet_sgc_fast.py) is the same model with the per-patch
    statistics cached per (graph, draw), which is possible because no
    learned weights come before them. Both have the same parameters, so
    state dicts are interchangeable. KernelSorbet (sorbet_kernel.py)
    replaces the propagation by Gaussian distance-kernel means
    (cell_columns). All else is shared.
"""
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import BatchNorm1d, Linear, Module, Parameter
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from ._pooling import group_pool

def khop_pairs(edge_index: Tensor, n: int, hops: int, exclude_center: bool = False):
    """Return the pairs of each cell with the cells within hops of it.

    Args:
        edge_index: Cell edges of shape (2, E), in both directions.
        n: Number of cells.
        hops: Maximum number of hops. 0 pairs each cell with itself only.
        exclude_center: Leave out the pair of each cell with itself.

    Returns:
        Two int64 tensors (centers, members) of equal length on the device
        of edge_index. Every cell within hops hops of a center appears once
        as one of its members.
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
    """Return the weighted q-quantile of values.

    The quantile is interpolated linearly between the weight midpoints of
    the sorted values (Hazen's rule for equal weights). Below the first and
    above the last midpoint it is the smallest and the largest value.

    Args:
        v: Values, shape (n,).
        w: Weights, shape (n,), summing to 1.
        q: Quantile between 0 and 1.

    Returns:
        The quantile as a scalar tensor.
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
    """Return the readout-weighted statistics of the patch logits per graph.

    Args:
        logit: Patch logits, shape (n_patches,).
        a: Readout weights, shape (n_patches,), summing to 1 in each graph.
        patch_graph: Graph index of each patch, shape (n_patches,).
        n_graphs: Number of graphs.
        stats: Statistics, among "mean" (the weighted mean), "max" and
            "q<percent>" (see weighted_quantile).

    Returns:
        Tensor of shape (n_graphs, len(stats)).

    Raises:
        ValueError: If a statistic is unknown.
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

def readout_scores(kind: str, logit: Tensor, rn: Optional[Tensor], params: Dict[str, Tensor]) -> Tensor:
    """Return the reweighting score of each patch.

    Args:
        kind: "softmax" or "gated".
        logit: Patch logits, shape (n_patches,).
        rn: Input of the head per patch, shape (n_patches, F). Used by
            "gated" only.
        params: Parameters of the scores. "softmax" uses tau and scale
            (scalars): the score is tau * logit / scale. "gated" uses V and
            U of shape (hidden, F), bV and bU of shape (hidden,) and w of
            shape (hidden,): the score is
            (tanh(rn V^T + bV) * sigmoid(rn U^T + bU)) . w.

    Returns:
        Tensor of shape (n_patches,).

    Raises:
        ValueError: If kind is unknown.
    """
    if kind == "softmax": return params["tau"] * logit / params["scale"]
    if kind == "gated":
        return (torch.tanh(rn @ params["V"].T + params["bV"]) * torch.sigmoid(rn @ params["U"].T + params["bU"])) @ params["w"]
    raise ValueError(f'Unknown reweight {kind}; use softmax or gated')

def reweight_readout(a: Tensor, score: Tensor, patch_graph: Tensor, n_graphs: int) -> Tensor:
    """Return readout weights multiplied by exp(score) within each graph.

    Args:
        a: Readout weights, shape (n_patches,), positive.
        score: Score of each patch, shape (n_patches,).
        patch_graph: Graph index of each patch, shape (n_patches,).
        n_graphs: Number of graphs.

    Returns:
        Weights proportional to a * exp(score), shape (n_patches,), summing
        to 1 in each graph. A score that is constant within a graph returns
        the normalized a.
    """
    # The largest score of each graph is subtracted before the exponential.
    top = torch.zeros(n_graphs, device=score.device, dtype=score.dtype).scatter_reduce(0, patch_graph, score.detach(), reduce='amax', include_self=False)
    e = a * torch.exp(score - top[patch_graph])
    return e / torch.zeros(n_graphs, device=e.device, dtype=e.dtype).index_add_(0, patch_graph, e)[patch_graph].clamp(min=1e-12)

# Elements of the mean operator's edge gather done at once (512 MB in
# float32). Larger gathers run in column blocks.
_GATHER_LIMIT = 2 ** 27

def operator(x: Tensor, edge_index: Tensor, propagation: str = "mean"):
    """Return the propagation S as a function h -> S h.

    Args:
        x: Cell features. Only the number of rows, dtype and device are
            used.
        edge_index: Cell edges of shape (2, E), in both directions.
        propagation: "mean" is the mean over the neighbors of a cell, where
            a cell without neighbors keeps its value. "sgconv" is the GCN
            normalization with self-loops, D^-1/2 (A + I) D^-1/2, as in
            torch_geometric.nn.SGConv without its linear layer.

    Returns:
        A function that maps a tensor of shape (n_cells, k) to S h of the
        same shape.

    Raises:
        ValueError: If the propagation is unknown.
    """
    src, dst = edge_index
    if propagation == "mean":
        deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))[:, None]
        def S(h):
            """Return the neighbor mean of h (isolated cells keep h)."""
            if src.numel() * h.size(1) <= _GATHER_LIMIT:
                return torch.where(deg > 0, torch.zeros_like(h).index_add_(0, dst, h[src]) / deg.clamp(min=1), h)
            # Large edge gathers h[src] (edges x columns) run in column
            # blocks. The columns are independent, so each value is summed
            # over the same edges in the same order.
            out = torch.empty_like(h)
            b = max(1, _GATHER_LIMIT // max(src.numel(), 1))
            for j in range(0, h.size(1), b):
                hj = h[:, j:j + b]
                out[:, j:j + b] = torch.where(deg > 0, torch.zeros_like(hj).index_add_(0, dst, hj[src]) / deg.clamp(min=1), hj)
            return out
    elif propagation == "sgconv":
        ei, w = gcn_norm(edge_index, None, x.size(0), add_self_loops=True, dtype=x.dtype)
        def S(h):
            """Return S h for the GCN normalization with self-loops."""
            return torch.zeros_like(h).index_add_(0, ei[1], w[:, None] * h[ei[0]])
    else:
        raise ValueError(f'Unknown propagation {propagation}; use mean or sgconv')
    return S

def propagate(x: Tensor, edge_index: Tensor, hops: int, propagation: str = "mean", ppr: bool = False, alpha: float = 0.1,
        ppr_steps: int = 10, aggregators: Sequence[str] = ()) -> Tensor:
    """Return the propagated cell embedding.

    The columns are [x | S x | ... | S^hops x | PPR x | aggregations] (see
    the module docstring).

    Args:
        x: Standardized cell features, shape (n_cells, n_features).
        edge_index: Cell edges of shape (2, E), in both directions.
        hops: Number of propagation steps.
        propagation: "mean" or "sgconv" (see operator).
        ppr: Append the personalized-PageRank block.
        alpha: Teleport probability of the personalized-PageRank block.
        ppr_steps: Iterations of the personalized-PageRank block.
        aggregators: Neighbor aggregations to append, among "max", "min"
            and "std".

    Returns:
        Tensor of shape (n_cells, n_features * n_blocks), with
        n_blocks = 1 + hops + ppr + len(aggregators).

    Raises:
        ValueError: If the propagation or an aggregator is unknown.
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

class PatchSorbet(Module):
    """Pool cells into patch statistics, score patches and read out graphs.

    Subclasses implement cell_columns and config and initialize the
    shared layers with _setup. The cell embedding contains a block of
    own-cell features followed by any neighborhood-derived features.
    """

    def config(self) -> tuple:
        """Return the embedding family and architecture settings as a tuple.

        Cache-compatible models use this tuple as part of the cache
        signature of the patch statistics, alongside the pooling statistics
        and input standardization.
        """
        raise NotImplementedError

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """Return the cell embedding in input cell order.

        The leading block is usually the in_channel standardized input
        features. With SGCProjSorbet(project_input=True), it contains
        hidden projected own-cell features. Any remaining columns encode
        neighborhood information from the edges or cell coordinates.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Optional graph index of each cell, shape (n_cells,).
            pos: Optional cell coordinates in micrometers, shape
                (n_cells, 2).

        Returns:
            Tensor of shape (n_cells, self.F).
        """
        raise NotImplementedError

    def _setup(self, in_channel, n_blocks, stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
            n_columns: Optional[int] = None, learn_mixture: bool = True, pool_stats: List[str] = ["mean"],
            reweight: str = "none", reweight_hidden: int = 8):
        """Initialize the shared layers and the default graph-derived mask.

        The default layout uses in_channel own-cell columns followed by
        n_blocks blocks of that width. Subclasses can pass n_columns to set
        the total width and adjust graph_mask if the own-cell width differs.
        The other arguments are those of SGCSorbet.

        Raises:
            AssertionError: If readout, instance_weight, pool_stats or
                reweight has an unknown value, reweight is combined with
                pool_stats other than ["mean"], or input_mean or input_sd
                does not have one value per input feature.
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
        # The graph-derived columns.
        self.register_buffer("graph_mask", gm)
        # Per column, the mixture of the statistics (zeros: equal weights).
        self.theta = Parameter(torch.zeros(self.F, len(self.stats)), requires_grad=learn_mixture)
        self.learn_mixture, self.pool_stats = learn_mixture, list(pool_stats)
        assert self.pool_stats and all(s in ("mean", "max") or (s.startswith("q") and s[1:].isdigit()) for s in self.pool_stats), 'pool_stats: mean, max, q<percent>'
        # The readout mixture (see set_calibration).
        self.register_buffer("pool_weights", torch.full((len(self.pool_stats),), 1.0 / len(self.pool_stats)))
        # The reweighting of the readout weights (see set_readout_weights).
        # The buffers exist only with reweight, so the state dict of a
        # model without it is unchanged. Zeros give the fixed weights.
        assert reweight in ("none", "softmax", "gated"), 'reweight: none | softmax | gated'
        assert reweight == "none" or self.pool_stats == ["mean"], 'reweight: needs pool_stats ["mean"]'
        self.reweight, self.reweight_hidden = reweight, int(reweight_hidden)
        if reweight == "softmax":
            self.register_buffer("rw_tau", torch.zeros(())); self.register_buffer("rw_scale", torch.ones(()))
        elif reweight == "gated":
            for name, shape in (("V", (self.reweight_hidden, self.F)), ("bV", (self.reweight_hidden,)), ("U", (self.reweight_hidden, self.F)),
                                ("bU", (self.reweight_hidden,)), ("w", (self.reweight_hidden,))):
                self.register_buffer("rw_" + name, torch.zeros(shape))
        self.norm = BatchNorm1d(self.F, affine=False, momentum=bn_momentum)
        self.head = Linear(self.F, 1)
        # Calibration (set_calibration): the graph logit is
        # alpha * readout / scale + beta, or the readout when it is off.
        self.register_buffer("cal_alpha", torch.ones(())); self.register_buffer("cal_beta", torch.zeros(()))
        self.register_buffer("cal_scale", torch.ones(())); self.register_buffer("calibrated", torch.zeros((), dtype=torch.bool))
        self.output_nonlin = torch.sigmoid

    def set_calibration(self, alpha: float, beta: float, scale: float = 1.0, pool_weights: Optional[Sequence[float]] = None):
        """Set the calibration of the graph logit.

        The graph logit becomes alpha * readout / scale + beta, where the
        readout is that of the patch logits.

        Args:
            alpha: Slope of the calibration.
            beta: Intercept of the calibration.
            scale: Scale of the readout.
            pool_weights: Optional mixture weights of the readout statistics,
                one per entry of pool_stats. None keeps the current weights.

        Raises:
            AssertionError: If pool_weights does not have one weight per
                entry of pool_stats.
        """
        self.cal_alpha.fill_(float(alpha)); self.cal_beta.fill_(float(beta)); self.cal_scale.fill_(float(scale))
        if pool_weights is not None:
            assert len(pool_weights) == len(self.pool_stats), 'pool_weights: one per pool statistic'
            self.pool_weights.copy_(torch.as_tensor(list(pool_weights), dtype=self.pool_weights.dtype))
        self.calibrated.fill_(True)

    def readout_weight_params(self) -> Dict[str, Tensor]:
        """Return the parameters of the reweighting by name.

        The names are those of readout_scores: tau and scale for "softmax",
        and V, bV, U, bU and w for "gated". The dictionary is empty without
        reweight.
        """
        return {k[3:]: v for k, v in self.named_buffers() if k.startswith("rw_")}

    def set_readout_weights(self, params: Dict[str, Sequence]):
        """Set the parameters of the reweighting of the readout weights.

        Args:
            params: Values by name, as returned by readout_weight_params.
                Every parameter of the model's reweight must be present.

        Raises:
            AssertionError: If the names are not those of the model's
                reweight, or a value has another shape.
        """
        own = self.readout_weight_params()
        assert set(params) == set(own), f'set_readout_weights: expected {sorted(own)}, got {sorted(params)}'
        for k, buf in own.items():
            v = torch.as_tensor(params[k], dtype=buf.dtype)
            assert v.shape == buf.shape, f'set_readout_weights: {k} has shape {tuple(v.shape)}, expected {tuple(buf.shape)}'
            buf.copy_(v)

    def patch_statistics(self, x: Tensor, edge_index: Tensor, assign_1: Tensor, n_patches: int, batch: Optional[Tensor] = None,
            pos: Optional[Tensor] = None) -> Tensor:
        """Return the per-patch statistics of the current cell embedding.

        Pooling applies fixed reductions. The embedding can depend on
        learned parameters, depending on the model.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            assign_1: Patch index of each cell, shape (n_cells,). Every patch
                0 .. n_patches - 1 must have a cell.
            n_patches: Number of patches.
            batch: Optional graph index of each cell, shape (n_cells,).
            pos: Optional cell coordinates in micrometers, shape
                (n_cells, 2).

        Returns:
            Tensor of shape (n_patches, len(self.stats), self.F).
        """
        return self.pool_statistics(self.cell_columns(x, edge_index, batch, pos), assign_1, n_patches)

    def pool_statistics(self, h: Tensor, assign_1: Tensor, n_patches: int) -> Tensor:
        """Return the per-patch statistics of every column of a cell embedding.

        Args:
            h: Cell embedding, shape (n_cells, self.F).
            assign_1: Patch index of each cell, shape (n_cells,).
            n_patches: Number of patches.

        Returns:
            Tensor of shape (n_patches, len(self.stats), self.F).
        """
        return group_pool(h, assign_1, n_patches, self.stats).view(n_patches, len(self.stats), self.F)

    def represent(self, st: Tensor):
        """Return the mixed statistics and the input of the head.

        In training mode with more than one row, the standardization uses
        the statistics of the rows and updates the running statistics.
        Otherwise it uses the running statistics.

        Args:
            st: Statistics, shape (n_rows, len(self.stats), self.F).

        Returns:
            A tuple (r, rn) of tensors of shape (n_rows, self.F). r is the
            statistics mixed per column. rn is r standardized and clipped to
            +- head_clip, the input of the head.
        """
        r = (st * torch.softmax(self.theta, 1).T[None]).sum(1)
        if self.training and r.size(0) > 1: rn = self.norm(r)
        else: rn = F.batch_norm(r, self.norm.running_mean, self.norm.running_var, training=False, eps=self.norm.eps)
        if self.head_clip > 0: rn = rn.clamp(-self.head_clip, self.head_clip)
        return r, rn

    def forward_stats(self, st: Tensor, patch_graph: Tensor, n_graphs: int, patch_mass: Tensor, ablate: bool = False) -> Dict[str, Tensor]:
        """Run the model from the per-patch statistics.

        Args:
            st: Statistics from patch_statistics, shape
                (n_patches, len(self.stats), self.F).
            patch_graph: Graph index of each patch, shape (n_patches,).
            n_graphs: Number of graphs.
            patch_mass: Patch mass of each patch, shape (n_patches,).
            ablate: Set the graph-derived columns of the input of the head to
                their training mean, which is 0.

        Returns:
            A dictionary with these keys:
                instance: Patch logits, shape (n_patches,).
                graph: Graph logits, shape (n_graphs,), calibrated when a
                    calibration is set.
                readout: Uncalibrated readout, shape (n_graphs,).
                readout_stats: Readout statistics. In training mode the shape
                    is (n_graphs, 1), the weighted mean. In eval mode it is
                    (n_graphs, len(self.pool_stats)).
                patch_graph: Graph index of each patch, shape (n_patches,).
                attention: Fixed readout weights (uniform or patch mass),
                    shape (n_patches,), summing to 1 in each graph.
                readout_weight: Weights used by the readout, shape
                    (n_patches,), summing to 1 in each graph. They are the
                    reweighted weights in eval mode with reweight, and
                    attention otherwise.
                embedding: Input of the head, shape (n_patches, self.F).
                instance_weight: Loss weights, shape (n_patches,), summing to
                    1 in each graph.
        """
        _, rn = self.represent(st)
        if ablate: rn = torch.where(self.graph_mask[None], torch.zeros_like(rn), rn)
        logit = self.head(rn)[:, 0]
        mass = patch_mass.to(logit.dtype)
        a = self._within_graph(mass if self.readout == "marker" else torch.ones_like(mass), patch_graph, n_graphs)
        # The reweighting applies in eval mode only, as the readout mixture.
        aw = a
        if self.reweight != "none" and not self.training:
            aw = reweight_readout(a, readout_scores(self.reweight, logit, rn, self.readout_weight_params()), patch_graph, n_graphs)
        m = torch.zeros(n_graphs, device=logit.device, dtype=logit.dtype).index_add_(0, patch_graph, aw * logit)
        rs = m[:, None]
        # The readout mixture applies in eval mode only. The training loss is
        # per patch.
        if self.pool_stats != ["mean"] and not self.training:
            rs = readout_statistics(logit, a, patch_graph, n_graphs, self.pool_stats)
            m = rs @ self.pool_weights.to(rs.dtype)
        graph = self.cal_alpha * m / self.cal_scale + self.cal_beta if bool(self.calibrated) else m
        return {"instance": logit, "graph": graph, "readout": m, "readout_stats": rs, "patch_graph": patch_graph, "attention": a,
                "readout_weight": aw, "embedding": rn,
                "instance_weight": self._within_graph(mass if self.instance_weight == "marker" else torch.ones_like(mass), patch_graph, n_graphs)}

    def forward_full(self, x: Tensor, edge_index: Tensor, batch: Tensor, ablate: bool = False, **hierarchy) -> Dict[str, Tensor]:
        """Run the model on a HierarchicalGraphs batch.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Graph index of each cell, shape (n_cells,).
            ablate: Set the graph-derived columns to their training mean.
            **hierarchy: Hierarchy keyword arguments of the batch (see
                HierarchyBatch.hierarchy_kwargs). assign_1 and patch_mass are
                required, and pos is passed to cell_columns when present. The
                patch indices must be 0 .. P - 1, each with at least one cell.

        Returns:
            The output dictionary of forward_stats.

        Raises:
            AssertionError: If a patch index up to the largest has no cell.
        """
        a1 = hierarchy["assign_1"]
        P = int(a1.max()) + 1
        assert int(torch.bincount(a1, minlength=P).min()) > 0, 'forward_full: patch ids must be contiguous (empty patches)'
        n_graphs = int(batch.max()) + 1
        pg = torch.zeros(P, dtype=torch.long, device=x.device).scatter_(0, a1, batch)
        st = self.patch_statistics(x, edge_index, a1, P, batch, hierarchy.get("pos"))
        return self.forward_stats(st, pg, n_graphs, hierarchy["patch_mass"], ablate)

    def _embedding(self, st: Tensor) -> Dict[str, Tensor]:
        """Return the representations and logits of rows of statistics."""
        _, rn = self.represent(st)
        w = self.head.weight[0]
        return {"standardized": rn, "weighted": rn * w, "logit": rn @ w + self.head.bias[0]}

    @torch.no_grad()
    def patch_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor, **hierarchy) -> Dict[str, Tensor]:
        """Return the representation of each patch of a batch.

        The model is switched to eval mode for the call and returned to its
        previous mode afterwards.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Graph index of each cell, shape (n_cells,).
            **hierarchy: Hierarchy keyword arguments of the batch, as in
                forward_full.

        Returns:
            A dictionary with these keys:
                standardized: rn, shape (n_patches, self.F).
                weighted: rn * w, shape (n_patches, self.F).
                logit: Patch logits, shape (n_patches,). Each is the sum of
                    the patch's weighted row plus b.
                patch_graph: Graph index of each patch, shape (n_patches,).
                mass: Patch mass of each patch, shape (n_patches,).
        """
        was = self.training
        self.eval()
        try:
            return self._patch_embedding(x, edge_index, batch, **hierarchy)
        finally:
            self.train(was)

    def _patch_embedding(self, x: Tensor, edge_index: Tensor, batch: Tensor, **hierarchy) -> Dict[str, Tensor]:
        """Compute patch_embedding in the current mode of the model."""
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
        """Return the representation of the niche of each cell.

        The niche of a cell is the set of cells within hops hops on the cell
        graph, without the cell itself with exclude_center. It is pooled as
        a patch. The model is switched to eval mode for the call and
        returned to its previous mode afterwards.

        The statistics of all cells, shape
        (n_cells, len(self.stats), self.F), are held on the device.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Optional graph index of each cell, shape (n_cells,).
            pos: Optional cell coordinates in micrometers, shape
                (n_cells, 2).
            hops: Radius of the niche in hops. 0 pools each cell alone.
            exclude_center: Leave the cell out of its own niche.
            chunk: Number of columns pooled at a time. It bounds the memory
                of the pooling.

        Returns:
            A dictionary with the keys standardized, weighted and logit as in
            patch_embedding, with one row per cell, and empty. empty is the
            boolean mask, shape (n_cells,), of the cells whose niche has no
            cells, which occurs only with exclude_center. Their
            representation is 0 and their logit is b.
        """
        was = self.training
        self.eval()
        try:
            return self._cell_niche_embedding(x, edge_index, batch, pos, hops, exclude_center, chunk)
        finally:
            self.train(was)

    def _cell_niche_embedding(self, x, edge_index, batch, pos, hops, exclude_center, chunk) -> Dict[str, Tensor]:
        """Compute cell_niche_embedding in the current mode of the model."""
        h = self.cell_columns(x, edge_index, batch, pos)
        n = h.size(0)
        centers, members = khop_pairs(edge_index, n, hops, exclude_center)
        counts = torch.bincount(centers, minlength=n)
        valid = counts > 0
        # center -> its row among the cells with a niche
        compact = torch.cumsum(valid.long(), 0) - 1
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
        """Return patch weights normalized to sum to 1 within each graph."""
        return w / torch.zeros(n_graphs, device=w.device, dtype=w.dtype).index_add_(0, patch_graph, w)[patch_graph].clamp(min=1e-12)

    def forward(self, x, edge_index, batch, **hierarchy):
        """Return the graph logits of a HierarchicalGraphs batch.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Graph index of each cell, shape (n_cells,).
            **hierarchy: Hierarchy keyword arguments of the batch, as in
                forward_full.

        Returns:
            Tensor of shape (n_graphs,), calibrated when a calibration is
            set.
        """
        return self.forward_full(x, edge_index, batch, **hierarchy)["graph"]

    def graph_probabilities(self, out: Dict[str, Tensor]) -> Tensor:
        """Return the graph probabilities of a forward_full output.

        The probability is the sigmoid of the graph logit, which is
        calibrated when a calibration is set.
        """
        return self.output_nonlin(out["graph"])

    def mean_patch_probabilities(self, out: Dict[str, Tensor]) -> Tensor:
        """Return the readout-weighted mean patch probability of each graph.

        The patch probabilities are the sigmoids of the patch logits and are
        not calibrated. The weights are the fixed readout weights, also with
        reweight.
        """
        p = self.output_nonlin(out["instance"])
        return torch.zeros_like(out["graph"]).index_add_(0, out["patch_graph"], out["attention"] * p)

    def data_loss(self, out: Dict[str, Tensor], labels: Tensor) -> Tensor:
        """Return the per-patch BCE with the label of each patch's graph.

        The patches are weighted by out["instance_weight"], and every graph
        has the same total weight.

        Args:
            out: Output dictionary of forward_full.
            labels: Graph labels, shape (n_graphs,).

        Returns:
            The loss as a scalar tensor.
        """
        logit, pg = out["instance"], out["patch_graph"]
        n_graphs = out["graph"].size(0)
        y = labels.reshape(-1)[pg].to(logit.dtype)
        return (out["instance_weight"] / n_graphs * F.binary_cross_entropy_with_logits(logit, y, reduction='none')).sum()

    def penalty(self) -> Tensor:
        """Return the squared L2 norm of the head weights times l2_penalty."""
        return self.l2_penalty * (self.head.weight ** 2).sum()

    def loss(self, out: Dict[str, Tensor], labels: Tensor) -> Tensor:
        """Return the data loss plus the L2 penalty."""
        return self.data_loss(out, labels) + self.penalty()

class SGCSorbet(PatchSorbet):
    """Score tissue patches with fixed propagation of the cell features.

    The module docstring describes the model.

    Args:
        in_channel: Number of input features per cell.
        hops: Number of propagation steps K. 0 without further blocks is
            the linear patch model.
        propagation: "mean" (neighbor mean) or "sgconv" (GCN normalization
            with self-loops).
        ppr: Add the personalized-PageRank block.
        alpha: Teleport probability of the personalized-PageRank block.
        ppr_steps: Iterations of the personalized-PageRank block.
        aggregators: Fixed neighbor aggregations of the input to add,
            among "max", "min" and "std".
        stats: Per-patch statistics mixed per column, among "max", "mean",
            "sd" and "q<percent>".
        learn_mixture: Learn the per-column mixture of the statistics.
            False fixes equal weights.
        pool_stats: Statistics of the patch logits used by the readout,
            among "mean", "max" and "q<percent>". ["mean"] is the weighted
            mean. Several statistics give a mixture whose weights are
            fitted with the calibration (see the module docstring).
        reweight: Reweighting of the readout weights per patch, "none",
            "softmax" (one temperature on the patch logits) or "gated"
            (gated attention on the input of the head). The parameters are
            fitted with the calibration and are 0 before, which gives the
            fixed weights. It needs pool_stats ["mean"].
        reweight_hidden: Hidden width of the "gated" reweighting.
        readout: Readout weights of the patches of a graph, "mean"
            (uniform) or "marker" (the patch mass).
        instance_weight: Loss weights of the patches of a graph, "graph"
            (uniform) or "marker" (the patch mass).
        head_clip: Clip of the standardized patch columns. 0 disables it.
        bn_momentum: Momentum of the running statistics of the patch
            standardization, with one update per training step. 1 keeps
            the statistics of the last step.
        l2_penalty: Weight of the squared head weights in the loss.
        input_mean: Mean of each input feature for the cell
            standardization. None uses 0.
        input_sd: Sd of each input feature for the cell standardization.
            None uses 1.
        random_seed: Seed of torch, set before the parameters are
            initialized. None keeps the current state of the generator.

    Raises:
        AssertionError: If propagation, aggregators, readout,
            instance_weight, pool_stats or reweight has an unknown value,
            or input_mean or input_sd does not have one value per input
            feature.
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
            random_seed: Optional[int] = None,
            reweight: str = "none",
            reweight_hidden: int = 8
            ):
        super().__init__()
        if random_seed is not None: torch.manual_seed(random_seed)
        assert propagation in ("mean", "sgconv"), 'propagation mean | sgconv'
        assert set(aggregators) <= {"max", "min", "std"}, 'aggregators: max, min, std'
        self.hops, self.propagation = hops, propagation
        self.ppr, self.alpha, self.ppr_steps, self.aggregators = bool(ppr), float(alpha), int(ppr_steps), list(aggregators)
        self._setup(in_channel, hops + int(self.ppr) + len(self.aggregators), stats, readout, instance_weight, head_clip, bn_momentum, l2_penalty, input_mean, input_sd,
                learn_mixture=learn_mixture, pool_stats=pool_stats, reweight=reweight, reweight_hidden=reweight_hidden)

    def config(self) -> tuple:
        """Return the SGC family, input width and propagation settings."""
        return ("sgc", self.in_channel, self.hops, self.propagation, self.ppr, self.alpha, self.ppr_steps, tuple(self.aggregators))

    def cell_columns(self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, pos: Optional[Tensor] = None) -> Tensor:
        """Return the standardized, propagated cell embedding.

        Args:
            x: Cell features, shape (n_cells, in_channel).
            edge_index: Cell edges of shape (2, E), in both directions.
            batch: Unused.
            pos: Unused.

        Returns:
            Tensor of shape (n_cells, self.F).
        """
        return propagate((x - self.input_mean) / self.input_sd, edge_index, self.hops, self.propagation, self.ppr, self.alpha,
                self.ppr_steps, self.aggregators)
