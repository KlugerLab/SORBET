#!/usr/bin/env python3
"""
Add SCVI embeddings as node data to existing OmicsGraph .h5py files.
Reads embeddings from data/CosMx/scvi_embeddings/run_5612_fov_1.npz (cell_ids, embeddings)
and sets node_data key 'scvi' on each graph. Writes to --output_dir (default graphs_scvi).
"""
import os
import sys
import argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling


def main():
    ap = argparse.ArgumentParser(description="Add SCVI node data to graphs")
    ap.add_argument("--graphs_dir", default="data/CosMx/graphs", help="Input .h5py graphs")
    ap.add_argument("--embeddings_dir", default="data/CosMx/scvi_embeddings", help="Dir of run_*_fov_*.npz")
    ap.add_argument("--output_dir", default="data/CosMx/graphs_scvi", help="Output graphs (default: graphs_scvi)")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for fname in sorted(os.listdir(args.graphs_dir)):
        if not fname.endswith(".h5py"):
            continue
        base = os.path.splitext(fname)[0]
        npz_name = base + ".npz"
        npz_path = os.path.join(args.embeddings_dir, npz_name)
        if not os.path.isfile(npz_path):
            print(f"Skip {fname}: no {npz_name}")
            continue
        data = np.load(npz_path, allow_pickle=True)
        cell_ids = data["cell_ids"]
        if cell_ids.dtype.kind == "U" or cell_ids.dtype.kind == "O":
            cell_ids = [str(x) for x in cell_ids.tolist()]
        else:
            cell_ids = [str(x) for x in cell_ids.tolist()]
        embeddings = np.asarray(data["embeddings"], dtype=np.float64)
        n_latent = embeddings.shape[1]
        markers = [f"scvi_{i}" for i in range(n_latent)]

        graph_path = os.path.join(args.graphs_dir, fname)
        g = data_handling.load_omicsgraph(graph_path)
        vertices = g.vertices
        vertices_str = [str(v) for v in vertices]
        cell_to_idx = {c: i for i, c in enumerate(cell_ids)}
        keep_mask = np.array([vid in cell_to_idx for vid in vertices_str], dtype=bool)
        if not np.any(keep_mask):
            print(f"Skip {fname}: no vertex in graph has embedding")
            continue
        n_dropped = len(vertices) - int(np.sum(keep_mask))
        if n_dropped > 0:
            print(f"  {fname}: dropping {n_dropped} vertices without SCVI embedding")
        sub = g.make_subgraph(keep_mask)
        emb_ordered = np.array([embeddings[cell_to_idx[str(v)]] for v in sub.vertices], dtype=np.float64)
        sub.set_node_data(emb_ordered, "scvi", markers)
        out_path = os.path.join(args.output_dir, fname)
        data_handling.dump_omicsgraph(sub, out_path)
        print(f"  {fname} -> {out_path}")


if __name__ == "__main__":
    main()
