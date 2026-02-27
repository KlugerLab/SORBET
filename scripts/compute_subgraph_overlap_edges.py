#!/usr/bin/env python3
"""
Compute subgraph overlap edges from SubgraphMasking: two subgraphs are connected
if they share at least one cell. Saves graph_id -> edge_index (2, E) in local subgraph indices.

Used by the SubgraphGNN pooler to build a meta-graph over subgraphs.

Usage (from repo root):
  PYTHONPATH=. python scripts/compute_subgraph_overlap_edges.py \
    --masks data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
    --out data/CosMx/subgraph_masks/overlap_edges_Mean.S100B_10_50_0.p
"""
import os
import sys
import argparse
import pickle
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from SORBET.data_handling import load_subgraph_masking_record


def compute_overlap_edges(subgraph_masks) -> dict:
    """Returns dict graph_id -> edge_index (2, E) in local subgraph indices (0..n_sg-1)."""
    out = {}
    for graph_id, subgraph_ids in subgraph_masks.subgraph_mapping.items():
        if not subgraph_ids:
            continue
        n = len(subgraph_ids)
        mask_arrays = [np.asarray(subgraph_masks.masks[sg_id], dtype=bool) for sg_id in subgraph_ids]
        L = len(mask_arrays[0])
        assert all(len(m) == L for m in mask_arrays), "Masks length mismatch"
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if (mask_arrays[i] & mask_arrays[j]).sum() > 0:
                    edges.append((i, j))
                    edges.append((j, i))
        if edges:
            edge_index = np.array(edges, dtype=np.int64).T  # (2, E)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
        out[graph_id] = edge_index
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p")
    parser.add_argument("--out", default=None, help="Output pickle path (default: same dir as masks, overlap_edges_<mask_basename>.p)")
    args = parser.parse_args()
    masks_path = os.path.join(ROOT, args.masks) if not os.path.isabs(args.masks) else args.masks
    if not os.path.isfile(masks_path):
        print(f"Masks not found: {masks_path}")
        sys.exit(1)
    subgraph_masks = load_subgraph_masking_record(masks_path)
    edges_dict = compute_overlap_edges(subgraph_masks)
    if args.out:
        out_path = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    else:
        base = os.path.splitext(os.path.basename(masks_path))[0]
        out_dir = os.path.dirname(masks_path)
        out_path = os.path.join(out_dir, f"overlap_edges_{base}.p")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(edges_dict, f)
    total_edges = sum(e.shape[1] for e in edges_dict.values())
    print(f"Saved overlap edges for {len(edges_dict)} graphs, {total_edges} total edges to {out_path}")


if __name__ == "__main__":
    main()
