#!/usr/bin/env python3
"""
Add a 'spanorm' node_data key to existing OmicsGraph .h5py files.

SpaNorm = spatially-aware normalization using median total count over graph neighbors.
Run this once so experiments with --normalization_key spanorm can use the same graph dir.

Usage (from repo root):
  python scripts/add_spanorm_to_graphs.py --graphs_dir data/CosMx/graphs
  python scripts/add_spanorm_to_graphs.py --graphs_dir data/CosMx/graphs --input_key to-range
"""
import os
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import sys
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs_dir", default="data/CosMx/graphs", help="Directory of .h5py graphs")
    p.add_argument("--input_key", default="mnn", help="Source node_data key (mnn or to-range)")
    p.add_argument("--output_key", default="spanorm", help="Output node_data key (default: spanorm; use spanorm_to_range for QC variant)")
    p.add_argument("--k_hop", type=int, default=1, help="Neighborhood for median size factor")
    opts = p.parse_args()
    graphs_dir = os.path.abspath(opts.graphs_dir)
    if not os.path.isdir(graphs_dir):
        raise FileNotFoundError(graphs_dir)
    for fname in sorted(os.listdir(graphs_dir)):
        if not fname.endswith(".h5py"):
            continue
        fpath = os.path.join(graphs_dir, fname)
        g = data_handling.load_omicsgraph(fpath)
        keys = g.get_node_data_types()
        if opts.input_key not in keys:
            print(f"Skip {fname}: no key '{opts.input_key}'")
            continue
        data_handling.normalize_graph_spatial_neighbor_median(
            g, input_data_key=opts.input_key, output_data_key=opts.output_key, k_hop=opts.k_hop
        )
        data_handling.dump_omicsgraph(g, fpath)
        print(f"Added {opts.output_key} to {fname}")
    print("Done.")


if __name__ == "__main__":
    main()
