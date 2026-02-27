#!/usr/bin/env python3
"""
Compute subgraph masks from a graphs directory (e.g. graphs_scvi) so masks align
with that graph set. Use the output as --subgraph_masks when running the baseline
on that graph set.

Example (for SCVI): after add_scvi_to_graphs, run this on graphs_scvi and pass
the output to run_baseline_export_perf.

  python scripts/compute_subgraph_masks_for_graphs.py \
    --graphs_dir data/CosMx/graphs_scvi \
    --out data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0_scvi.p
"""
import os
import sys
import argparse
from functools import partial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import SORBET.data_handling as data_handling


def main():
    ap = argparse.ArgumentParser(description="Compute subgraph masks from a graphs directory")
    ap.add_argument("--graphs_dir", required=True, help="Directory of .h5py graphs (e.g. data/CosMx/graphs_scvi)")
    ap.add_argument("--out", required=True, help="Output .p path (e.g. .../microenvironment_Mean.S100B_10_50_0_scvi.p)")
    ap.add_argument("--marker", default="Mean.S100B", help="Marker for microenvironment extraction")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--minimum_size", type=int, default=50)
    ap.add_argument("--overlap", type=int, default=0)
    args = ap.parse_args()

    graphs_dir = os.path.abspath(args.graphs_dir)
    if not os.path.isdir(graphs_dir):
        print(f"ERROR: not a directory: {graphs_dir}")
        sys.exit(1)

    extraction_args = {
        "marker": args.marker,
        "k": args.k,
        "minimum_size": args.minimum_size,
        "overlap": args.overlap,
    }
    f = partial(
        data_handling.subgraph_extraction,
        extraction_method="microenvironment",
        extraction_args=extraction_args,
    )
    smap = data_handling.get_subgraphs_from_dataset(graphs_dir, f)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    data_handling.dump_subgraph_masking_record(smap, args.out)
    print(f"Wrote {args.out} (graphs_dir={graphs_dir}, {len(smap.graphs)} graphs)")


if __name__ == "__main__":
    main()
