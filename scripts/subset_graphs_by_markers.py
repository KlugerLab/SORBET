#!/usr/bin/env python3
"""
Subset graphs to a given marker set. For each graph and each node_data key,
keep only columns (markers) in the marker file; keys with no overlap are skipped.
Overwrites or creates files in --output_dir.

Usage (from repo root):
  PYTHONPATH=. python scripts/subset_graphs_by_markers.py \\
    --graphs_dir data/CosMx/graphs --markers_file markers.txt --output_dir data/CosMx/graphs_subset
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs_dir", required=True)
    parser.add_argument("--markers_file", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    graphs_dir = os.path.join(ROOT, args.graphs_dir) if not os.path.isabs(args.graphs_dir) else args.graphs_dir
    output_dir = os.path.join(ROOT, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    markers_path = os.path.join(ROOT, args.markers_file) if not os.path.isabs(args.markers_file) else args.markers_file
    if not os.path.isdir(graphs_dir):
        raise FileNotFoundError(graphs_dir)
    if not os.path.isfile(markers_path):
        raise FileNotFoundError(markers_path)
    with open(markers_path) as f:
        want = set(line.strip() for line in f if line.strip())
    if not want:
        raise ValueError("Markers file is empty")

    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dir, fname))
        keys_to_drop = []
        for key in g.get_node_data_types():
            markers, data = g.get_node_data(key)
            data = getattr(data, "__array__", lambda: data)() if hasattr(data, "__array__") else data
            import numpy as np
            data = np.asarray(data)
            idx = [i for i, m in enumerate(markers) if m in want]
            if not idx:
                keys_to_drop.append(key)
                continue
            new_markers = [markers[i] for i in idx]
            new_data = data[:, idx]
            g.set_node_data(new_data, key, new_markers)
        for key in keys_to_drop:
            del g.node_attributes[key]
        out_path = os.path.join(output_dir, fname)
        data_handling.dump_omicsgraph(g, out_path)
    print(f"Subset {len(want)} markers -> {output_dir}")


if __name__ == "__main__":
    main()
