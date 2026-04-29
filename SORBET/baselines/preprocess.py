"""Precompute cell types for baselines that need them (Augur, Space-GM) using Leiden on combined node data."""
import os
import random
from typing import List

import numpy as np
import pickle
import anndata as ad
import scanpy as sc

from .utils import extract_graph_data


def precompute_cell_types(
    graph_ids: List[str],
    vertices: List[List[int]],
    data_arrays: List[np.ndarray],
    random_seed: int = 42,
):
    """Pre-computes cell types using Leiden clustering (ScanPy defaults).

    Args:
        graph_ids: Graph identifiers (e.g. filenames without extension).
        vertices: Vertex IDs per graph. List of lists.
        data_arrays: Node data per graph. List of numpy arrays.

    Returns:
        Dict[str, Dict[int, Any]]: graph_id -> vertex_id -> cell_type (e.g. leiden cluster).
    """
    assert len(graph_ids) == len(vertices) == len(data_arrays)
    assert all(len(vi) == len(di) for vi, di in zip(vertices, data_arrays))

    combined_vertices = [vi for _graph_vertices in vertices for vi in _graph_vertices]
    combined_data = np.vstack(data_arrays)
    combined_graph_ids = [
        gid for gid, di in zip(graph_ids, data_arrays) for _ in range(di.shape[0])
    ]

    random.seed(random_seed)
    np.random.seed(random_seed)

    adata = ad.AnnData(combined_data)
    sc.tl.pca(adata, random_state=random_seed)
    sc.pp.neighbors(adata, random_state=random_seed)
    print("Started cell clustering")
    sc.tl.leiden(adata, flavor="igraph", random_state=random_seed)

    computed_cell_types = adata.obs["leiden"]
    print(f"Computed cell clustering. Includes {len(set(computed_cell_types))} Cell Types")

    cell_types_dict = {gid: dict() for gid in graph_ids}
    for gi, vi, ct in zip(combined_graph_ids, combined_vertices, computed_cell_types):
        cell_types_dict[gi][vi] = ct

    return cell_types_dict


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("data_dirpath", type=str)
    parser.add_argument("-k", "--data_key", type=str, default="non_normalized")
    parser.add_argument("-f", "--cell_types_fpath", type=str, default=None)
    parser.add_argument("--random_seed", type=int, default=42)
    opts = parser.parse_args()

    try:
        graph_ids, _, (vertices, _), data_arrs, _ = extract_graph_data(
            opts.data_dirpath, opts.data_key
        )
        cell_types_dict = precompute_cell_types(
            graph_ids,
            vertices,
            data_arrs,
            random_seed=opts.random_seed,
        )
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if opts.cell_types_fpath is not None:
        out_dir = os.path.dirname(opts.cell_types_fpath)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        try:
            with open(opts.cell_types_fpath, "wb") as ofile:
                pickle.dump(cell_types_dict, ofile)
        except OSError as e:
            print(f"Error writing {opts.cell_types_fpath}: {e}", file=sys.stderr)
            sys.exit(1)
