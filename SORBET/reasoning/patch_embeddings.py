"""Compute cell and patch representations of a fitted patch model.

compute_patch_model_embeddings supports the patch models of
SORBET.learning (SGCSorbet, KernelSorbet, ConvSorbet, SGCProjSorbet,
SGCSorbetFast and KernelSorbetFast). It writes two files of a
reasoning directory (see SORBET.reasoning.experiment_management),
embeddings/cell_embeddings.npz and embeddings/sg_embeddings.npz. The
files support dimension reduction, IDWS, niche analysis and sparse CCA.
Stored file and key names say "subgraph" (sg_embeddings.npz, subgraphs)
where the prose says patch, and the stored keys spell "neighbourhood".

Below, rn is the standardized mixed statistics of a patch, which is
the input of the model's head, w is the head weight and b the head
bias. The patch logit is w . rn + b.

Patch file (sg_embeddings.npz), one row per patch and partition draw:
    embeddings      The head-weighted representation rn * w. Its
                    coordinates sum to the patch logit minus the
                    bias, so distances are in what the model uses.
    standardized    rn.
    predictions     The sigmoid of the patch logit.
    subgraphs       The patch names, "<graph>_d<draw>_sg_<patch>".
    mass            The readout weight of the patch.
    centroids       The mean position of the patch's cells
                    (micrometers).
    labels, graphs, draws
                    The graph label, graph ID and partition draw.

Cell file (cell_embeddings.npz), one row per cell:
    embeddings      The head-weighted representation of the cell in
                    the patch space (see below).
    standardized    Its rn.
    predictions     The sigmoid of its patch logit, w . rn + b.
    neighbourhood   The standardized graph-derived columns of the
                    cell's neighborhood within neighbourhood_hops
                    hops, without the cell itself, pooled as a
                    patch. Written only for neighbourhood_hops > 0.
    neighbourhood_logit
                    The logit of that neighborhood.
    neighbourhood_empty
                    True for cells without neighbors. Their
                    neighbourhood rows are 0.
    subgraphs       The cell names, "<graph>_vertex_<cell index>".
    vertices        The OmicsGraph IDs of the cells.
    positions       The cell positions (micrometers).
    labels, graphs  The graph label and graph ID.

Both files:
    columns         The column names of the representation,
                    "<marker>|<block>".
    mixture         Softmax weights of shape (columns, statistics).
    graph_mask      Marks the graph-derived columns. The cell file
                    also stores their names, graph_derived_columns.
    head_weight, head_bias, stats, niche_hops, neighbourhood_hops
    draws_written   The partition draws of the patch file.

Cell rows. With niche_hops = 0, the row is the cell's own columns h_i
taken as a one-cell patch. For SGCSorbet, h_i = [x | Sx | S^2 x], with
x the standardized profile and S the neighbor mean, and likewise for
the kernel and conv models. Every pooled statistic of a one-cell patch
(max, mean, quantiles) equals h_i, so the mixture returns h_i and rn
is the patch standardization of h_i, a per-column affine map clipped
at head_clip. The row then compares the cell's input with the patches.
With niche_hops = k > 0 (default 2), the cells within k hops, the cell
included, are pooled as a patch instead. This is more comparable to
pooling over a tissue patch, because the upper statistics of one cell
are just that cell's own values.

graph_of gives the graph ID of any cell or patch name.
"""
import os, re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_NAME = re.compile(r'^(.*?)(?:_d\d+_sg_\d+|_sg_\d+|_vertex_?\d*)$')

def graph_of(name: str) -> str:
    """Return the graph ID of a cell or patch name.

    Recognized names are "<graph>_vertex_<i>", "<graph>_d<draw>_sg_<k>"
    and "<graph>_sg_<k>". Any other name is returned unchanged.
    """
    m = _NAME.match(str(name))
    return m.group(1) if m else str(name)

def column_blocks(model) -> List[str]:
    """Return the names of the model's column blocks in order.

    The first block is own, the input. The graph-derived blocks follow.
    SGC models have hop1..hopK, then ppr if enabled, then one block
    nbr_<aggregator> per aggregator (e.g. nbr_max, nbr_min). Kernel
    models have one block k<b>um per bandwidth b. Conv models have one
    block layer<l> per layer. Models of kind sgcproj have own, then
    proj1..projK for S X T_1 .. S^K X T_K. With project_input, proj0
    (X T_0) takes the place of own.

    Raises:
        ValueError: If the model kind is unknown.
    """
    kind = model.config()[0]
    if kind == 'sgc':
        return ['own'] + [f'hop{k}' for k in range(1, model.hops + 1)] + (['ppr'] if model.ppr else []) + [f'nbr_{a}' for a in model.aggregators]
    if kind == 'kernel':
        return ['own'] + [f'k{b:g}um' for b in model.bandwidths]
    if kind == 'conv':
        return ['own'] + [f'layer{l}' for l in range(1, model.layers + 1)]
    if kind == 'sgcproj':
        return ['proj0' if model.project_input else 'own'] + [f'proj{k}' for k in range(1, model.hops + 1)]
    raise ValueError(f'Unknown model kind {kind}')

def column_names(model, markers: Sequence[str]) -> List[str]:
    """Return one name per representation column.

    Names are "<marker>|<block>". The columns of learned layers and
    projections are named "<block>|<unit>".

    Raises:
        AssertionError: If the number of markers differs from the
            model's in_channel, or the number of names from model.F.
    """
    markers = [m.decode() if isinstance(m, bytes) else str(m) for m in markers]
    assert len(markers) == model.in_channel, f'{len(markers)} marker names for {model.in_channel} input columns'
    out = list()
    for b in column_blocks(model):
        if b.startswith(('layer', 'proj')): out.extend(f'{b}|{u}' for u in range(model.hidden))
        else: out.extend(f'{m}|{b}' for m in markers)
    assert len(out) == model.F
    return out

def model_summary(model, markers: Sequence[str]) -> Dict[str, np.ndarray]:
    """Return the model arrays stored in both embedding files.

    The keys are columns, head_weight, head_bias, mixture, stats and
    graph_mask (see the module docstring).
    """
    return {"columns": np.array(column_names(model, markers)), "head_weight": model.head.weight[0].detach().cpu().numpy(),
            "head_bias": np.array(float(model.head.bias[0])), "mixture": torch.softmax(model.theta, 1).detach().cpu().numpy(),
            "stats": np.array(model.stats), "graph_mask": model.graph_mask.cpu().numpy()}

@torch.no_grad()
def compute_patch_model_embeddings(model, graphs, vertex_ids: Dict[str, Sequence], markers: Sequence[str], ids: Optional[List[str]] = None,
        draws: Sequence[int] = range(5), niche_hops: int = 2, neighbourhood_hops: int = 0, device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        cell_ofpath: Optional[str] = None, sg_ofpath: Optional[str] = None, dtype=np.float32, chunk: int = 512) -> Tuple[dict, dict]:
    """Compute the cell and patch representations of graphs.

    The arrays are described in the module docstring.

    Args:
        model: Fitted patch model. It is moved to device and set to
            eval mode.
        graphs: The model's HierarchicalGraphs dataset, with the seed
            of its partition banks set and with_positions enabled for
            KernelSorbet.
        vertex_ids: Mapping from dataset graph key (the graph file
            name) to the OmicsGraph ID of each cell, in the graph's
            cell order.
        markers: Names of the input features, used for column names.
        ids: Dataset graph keys to process. None processes all graphs
            in sorted order.
        draws: Partition draws (bank entries) whose patches are
            written.
        niche_hops: Radius in hops of the niche pooled for each cell
            row. 0 uses each cell's own columns h_i.
        neighbourhood_hops: Radius in hops of the neighborhood without
            the cell. 0 computes none. A positive value costs one more
            pooling of every cell's neighborhood. For example, 2
            covers the receptive field of a two-hop SGCSorbet.
        device: Device for computing representations.
        cell_ofpath: Output .npz file of the cell arrays. None writes
            no file.
        sg_ofpath: Output .npz file of the patch arrays. None writes no
            file.
        dtype: Data type of the saved representations, for example
            np.float16 for large panels.
        chunk: Number of representation columns pooled at a time for
            the cell rows, which bounds the pooling memory.

    Returns:
        The cell dictionary and the patch dictionary, with the keys of
        the saved files.

    Raises:
        AssertionError: If vertex_ids of a graph does not have one ID
            per cell.
    """
    model = model.to(device).eval()
    ids = sorted(graphs.graphs) if ids is None else ids
    cells, patches = {k: list() for k in ("embeddings", "standardized", "predictions", "neighbourhood", "neighbourhood_logit",
            "neighbourhood_empty", "labels", "subgraphs", "vertices", "graphs", "positions")}, \
        {k: list() for k in ("embeddings", "standardized", "predictions", "labels", "subgraphs", "graphs", "draws", "mass", "centroids")}
    gm = model.graph_mask.cpu().numpy()
    for gf in ids:
        gid = os.path.splitext(gf)[0]
        y = int(graphs.graphs[gf].y.reshape(-1)[0])
        data = graphs.batch([gf], [0], device)
        pos = data.hierarchy_kwargs().get("pos")
        full = model.cell_niche_embedding(data.x, data.edge_index, data.batch, pos, niche_hops, False, chunk)
        nbr = model.cell_niche_embedding(data.x, data.edge_index, data.batch, pos, neighbourhood_hops, True, chunk) if neighbourhood_hops > 0 else None
        n = data.x.size(0)
        vids = np.asarray(vertex_ids[gf])
        assert len(vids) == n, f'{gf}: {len(vids)} vertex ids for {n} cells'
        cells["embeddings"].append(full["weighted"].cpu().numpy().astype(dtype))
        cells["standardized"].append(full["standardized"].cpu().numpy().astype(dtype))
        cells["predictions"].append(torch.sigmoid(full["logit"]).cpu().numpy())
        if nbr is not None:
            cells["neighbourhood"].append(nbr["standardized"][:, model.graph_mask].cpu().numpy().astype(dtype))
            cells["neighbourhood_logit"].append(nbr["logit"].cpu().numpy())
            cells["neighbourhood_empty"].append(nbr["empty"].cpu().numpy())
        cells["labels"].append(np.full(n, y)); cells["graphs"].append(np.full(n, gid, dtype=object))
        cells["subgraphs"].append(np.array([f'{gid}_vertex_{i}' for i in range(n)], dtype=object)); cells["vertices"].append(vids)
        cells["positions"].append(np.asarray(graphs.coords[gf], dtype=np.float64))
        for d in draws:
            data = graphs.batch([gf], [d], device)
            hk = data.hierarchy_kwargs()
            pe = model.patch_embedding(data.x, data.edge_index, data.batch, **hk)
            P = pe["logit"].size(0)
            a1 = hk["assign_1"].cpu().numpy()
            cnt = np.bincount(a1, minlength=P)[:, None]
            cen = np.stack([np.bincount(a1, weights=graphs.coords[gf][:, k], minlength=P) for k in (0, 1)], 1) / np.maximum(cnt, 1)
            patches["embeddings"].append(pe["weighted"].cpu().numpy().astype(dtype))
            patches["standardized"].append(pe["standardized"].cpu().numpy().astype(dtype))
            patches["predictions"].append(torch.sigmoid(pe["logit"]).cpu().numpy())
            patches["labels"].append(np.full(P, y)); patches["graphs"].append(np.full(P, gid, dtype=object))
            patches["subgraphs"].append(np.array([f'{gid}_d{d}_sg_{k}' for k in range(P)], dtype=object))
            patches["draws"].append(np.full(P, d)); patches["mass"].append(pe["mass"].cpu().numpy()); patches["centroids"].append(cen)
    cells = {k: np.concatenate(v) for k, v in cells.items() if len(v)}
    patches = {k: np.concatenate(v) for k, v in patches.items()}
    summary = model_summary(model, markers)
    cells.update(summary); patches.update(summary)
    cells["graph_derived_columns"] = summary["columns"][gm]
    for arrs in (cells, patches):
        arrs.update(niche_hops=np.array(niche_hops), neighbourhood_hops=np.array(neighbourhood_hops), draws_written=np.array(list(draws)))
    for fp, arrs in ((cell_ofpath, cells), (sg_ofpath, patches)):
        if fp is not None:
            os.makedirs(os.path.dirname(os.path.abspath(fp)), exist_ok=True)
            np.savez(fp, **{k: (v.astype(str) if v.dtype == object else v) for k, v in arrs.items()})
    return cells, patches

def load_embeddings(fpath: str) -> Dict[str, np.ndarray]:
    """Return every array stored in a cell or patch embedding file.

    Args:
        fpath: Path of the .npz file.

    Returns:
        A dictionary from stored key to array.
    """
    with np.load(fpath, allow_pickle=True) as f:
        return {k: f[k] for k in f.files}
