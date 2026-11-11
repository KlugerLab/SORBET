"""Cell and patch representations of the patch models (SORBET.learning SGCSorbet, KernelSorbet, ConvSorbet and their fast
versions) for the interpretability analyses: embeddings/cell_embeddings.npz and sg_embeddings.npz of a reasoning
directory (experiment_management.py), read by the dimension reduction, IDWS, niche and sCCA scripts:

    patches (sg_embeddings.npz; the subgraphs' rows), per partition draw:
        embeddings      the head-weighted representation rn * w (rn: the patch's standardized mixed statistics, the
                        head's input; its coordinates sum to the patch logit minus the bias): distances in what the
                        model uses
        standardized    rn
        labels, predictions (sigmoid of the patch logit), subgraphs ("<graph>_d<draw>_sg_<patch>"), graphs, draws,
        mass (the readout weight), centroids (um)
    cells (cell_embeddings.npz), one row per cell:
        embeddings      the head-weighted representation of the cell's input to the patches, h_i (the model's cell
                        columns: SGCSorbet [x | Sx | S^2 x], x the standardized profile, S the neighbour mean; the
                        kernel / conv models' columns likewise), in the patch space: h_i as a one-cell patch (every
                        statistic of the presets, max / mean / quantiles, equals h_i; the mixture returns it), so rn = the patch standardization of h_i (a per-
                        column affine map, clipped at head_clip) and the row compares a cell's input with the patches
                        (niche_hops 0); niche_hops k > 0 (default 2): the cells within k hops, the cell included, pooled
                        as a patch instead, which keeps the rows in the patch distribution (a one-cell patch's upper
                        statistics are its own values, below those of a ~25-cell patch: scripts/2_2's docstring)
        standardized    its rn
        predictions     the sigmoid of its logit (w . rn + b: the model's score of the cell as a one-cell patch)
        neighbourhood   (neighbourhood_hops > 0; default 0: not written) the standardized graph-derived columns of the
                        cell's neighbourhood within neighbourhood_hops hops, without the cell itself, pooled as a patch
        neighbourhood_logit   the logit of that neighbourhood
        neighbourhood_empty   cells without neighbours (their neighbourhood rows are 0)
        labels, subgraphs ("<graph>_vertex_<cell index>"), vertices (OmicsGraph vertex ids), graphs, positions (um)
    both: columns (the representation's column names, "<marker>|<block>"), head_weight, head_bias, mixture (columns x
    statistics softmax weights), stats, graph_mask (graph-derived columns), niche_hops, neighbourhood_hops,
    draws_written (the partition draws of the patch file); the cell file also graph_derived_columns (its names)

graph_of(name) gives the graph id of any cell / patch / subgraph name of either pipeline.
"""
import os, re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_NAME = re.compile(r'^(.*?)(?:_d\d+_sg_\d+|_sg_\d+|_vertex_?\d*)$')

def graph_of(name: str) -> str:
    """The graph id of a cell, patch or subgraph name ("<graph>_vertex_<i>", "<graph>_d<draw>_sg_<k>", "<graph>_sg_<k>")
    """
    m = _NAME.match(str(name))
    return m.group(1) if m else str(name)

def column_blocks(model) -> List[str]:
    """Names of the model's column blocks in order: own (the input), then the graph-derived blocks (SGC hops hop1..hopK,
    ppr, nbr_max / nbr_min / nbr_std; kernel k<b>um; conv layer<l>; sgcproj: own, then proj1..projK for S X T_1 .. S^K X T_K,
    with project_input proj0 (X T_0) in place of own)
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
    """"<marker>|<block>" per representation column (learned layers and projections: "<block>|<unit>")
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
    """The arrays shared by both files (see module docstring)
    """
    return {"columns": np.array(column_names(model, markers)), "head_weight": model.head.weight[0].detach().cpu().numpy(),
            "head_bias": np.array(float(model.head.bias[0])), "mixture": torch.softmax(model.theta, 1).detach().cpu().numpy(),
            "stats": np.array(model.stats), "graph_mask": model.graph_mask.cpu().numpy()}

@torch.no_grad()
def compute_patch_model_embeddings(model, graphs, vertex_ids: Dict[str, Sequence], markers: Sequence[str], ids: Optional[List[str]] = None,
        draws: Sequence[int] = range(5), niche_hops: int = 2, neighbourhood_hops: int = 0, device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        cell_ofpath: Optional[str] = None, sg_ofpath: Optional[str] = None, dtype=np.float32, chunk: int = 512) -> Tuple[dict, dict]:
    """Cell and patch representations (see module docstring) of the graphs ids (default: all)

    Args:
        model: a fitted patch model (moved to device, eval mode)
        graphs: its HierarchicalGraphs dataset (the seed of its partition banks set; with_positions for KernelSorbet)
        vertex_ids: graph file name -> the OmicsGraph vertex id of each cell, in the order of the graph's nodes
        markers: the input feature names (column names)
        draws: the partition draws (bank entries) whose patches are written
        niche_hops: the cell rows' radius in hops (default 2: its 2-hop niche pooled as a patch; 0: each cell's own columns h_i)
        neighbourhood_hops: the radius of the neighbourhood without the cell (default 0: not computed; it costs a pooling
            of every cell's neighbourhood, e.g. 2: SGCSorbet's receptive field)
        cell_ofpath, sg_ofpath: output .npz files (None: not written)
        dtype: of the saved representations (e.g. np.float16 for large panels)

    Returns:
        The cell and patch dictionaries (as saved)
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
    """All arrays of a cell / patch (or subgraph) embedding file
    """
    with np.load(fpath, allow_pickle=True) as f:
        return {k: f[k] for k in f.files}
