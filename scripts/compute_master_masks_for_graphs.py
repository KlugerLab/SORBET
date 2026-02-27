#!/usr/bin/env python3
"""
Compute the three master-experiment subgraph masks from a graphs directory
so masks align with that graph set (e.g. graphs_qc has different vertex counts than graphs).

Output filenames use the same base as the default masks, with a suffix before .p
(e.g. _qc for graphs_qc → microenvironment_Mean.S100B_10_50_0_qc.p).

  python scripts/compute_master_masks_for_graphs.py --graphs_dir data/CosMx/graphs_qc --suffix _qc
"""
import os
import sys
import argparse
from functools import partial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling

K, MS, O = 10, 50, 0
N_SUBGRAPHS_WEIGHTED = 20

# (mask_key, extraction_method, extraction_args, output_basename_no_ext)
MASTER_MASK_SPECS = [
    ("s100b", "microenvironment", {"marker": "Mean.S100B", "k": K, "minimum_size": MS, "overlap": O},
     "microenvironment_Mean.S100B_10_50_0"),
    ("weighted_s100b_20", "microenvironment_weighted",
     {"marker": "Mean.S100B", "k": K, "minimum_size": MS, "overlap": O, "n_subgraphs": N_SUBGRAPHS_WEIGHTED},
     "microenvironment_weighted_Mean.S100B_10_50_0_20"),
    ("pdcd1", "microenvironment", {"marker": "PDCD1", "k": K, "minimum_size": MS, "overlap": O},
     "microenvironment_PDCD1_10_50_0"),
]


def main():
    ap = argparse.ArgumentParser(description="Compute master-experiment masks for a graph set (e.g. graphs_qc)")
    ap.add_argument("--graphs_dir", required=True, help="e.g. data/CosMx/graphs_qc")
    ap.add_argument("--suffix", default="_qc", help="Suffix before .p (default _qc)")
    ap.add_argument("--out_dir", default="data/CosMx/subgraph_masks", help="Directory for output .p files")
    args = ap.parse_args()

    graphs_dir = os.path.join(ROOT, args.graphs_dir) if not os.path.isabs(args.graphs_dir) else args.graphs_dir
    if not os.path.isdir(graphs_dir):
        print(f"ERROR: not a directory: {graphs_dir}")
        sys.exit(1)

    out_dir = os.path.join(ROOT, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    for mask_key, method, extraction_args, base_name in MASTER_MASK_SPECS:
        out_path = os.path.join(out_dir, f"{base_name}{args.suffix}.p")
        f = partial(
            data_handling.subgraph_extraction,
            extraction_method=method,
            extraction_args=extraction_args,
        )
        smap = data_handling.get_subgraphs_from_dataset(graphs_dir, f)
        data_handling.dump_subgraph_masking_record(smap, out_path)
        print(f"Wrote {out_path} ({len(smap.graphs)} graphs)")

    print("Done.")


if __name__ == "__main__":
    main()
