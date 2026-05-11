#!/usr/bin/env python3
"""Run Augur baseline: cell-type-aware Random Forest, then weighted combination."""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from SORBET.baselines import augur
from SORBET.baselines.utils import extract_graph_data


def _run_one_split(
    idir,
    idx,
    train_c,
    test,
    combined_data,
    combined_labels,
    combined_graph_ids,
    combined_cell_type_clusters,
    output_dirpath,
    n_jobs,
    random_seed,
    subsample_size,
    n_subsamples,
    n_trees,
):
    """Run Augur for one (repeat, fold); return (idir, idx, None) or (idir, idx, exception)."""
    try:
        combined_results = augur.augur(
            combined_data,
            combined_labels,
            combined_graph_ids,
            combined_cell_type_clusters,
            [train_c, test],
            subsample_size=subsample_size,
            n_subsamples=n_subsamples,
            n_trees=n_trees,
            n_jobs=n_jobs,
            random_seed=random_seed,
        )
        ofpath = os.path.join(output_dirpath, f"split_{idx}_results.p")
        with open(ofpath, "wb") as ofile:
            pickle.dump(combined_results, ofile)
        return (idir, idx, None)
    except ValueError as e:
        return (idir, idx, e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_directory", type=str)
    parser.add_argument("splits_directory", type=str)
    parser.add_argument("cell_types_filepath", type=str)
    parser.add_argument("output_directory", type=str)
    parser.add_argument("--data_key", type=str, default="non_normalized")
    parser.add_argument(
        "--n_workers",
        type=int,
        default=1,
        help="Number of parallel workers for (repeat, split) jobs. Each worker uses 1 RF thread to avoid oversubscription.",
    )
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--subsample-size", type=int, default=20)
    parser.add_argument("--n-subsamples", type=int, default=50)
    parser.add_argument("--n-trees", type=int, default=1000)
    opts = parser.parse_args()

    if not os.path.isdir(opts.data_directory):
        print(f"Error: data directory not found: {opts.data_directory}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(opts.splits_directory):
        print(f"Error: splits directory not found: {opts.splits_directory}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(opts.cell_types_filepath):
        print(f"Error: cell types file not found: {opts.cell_types_filepath}", file=sys.stderr)
        sys.exit(1)

    try:
        graph_ids, graph_labels, (vertices, _), data_arrs, _ = extract_graph_data(
            opts.data_directory, opts.data_key
        )
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"Error loading graph data: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(opts.cell_types_filepath, "rb") as ifile:
            cell_typing_dct = pickle.load(ifile)
    except OSError as e:
        print(f"Error reading cell types: {e}", file=sys.stderr)
        sys.exit(1)

    combined_graph_ids = np.array(
        [gi for gi, di in zip(graph_ids, data_arrs) for _ in range(di.shape[0])]
    )
    combined_labels = np.array(
        [li for li, di in zip(graph_labels, data_arrs) for _ in range(di.shape[0])]
    )
    combined_vertices = np.array([vi for vis in vertices for vi in vis])
    combined_data = np.vstack(data_arrs)
    combined_cell_type_clusters = np.array(
        [cell_typing_dct[gi].get(vi, -1) for gi, vi in zip(combined_graph_ids, combined_vertices)]
    )

    repeat_dirs = sorted(d for d in os.listdir(opts.splits_directory) if "repeat_" in d)
    if not repeat_dirs:
        print(f"Warning: no repeat_* directories in {opts.splits_directory}", file=sys.stderr)
        return

    # When using multiple workers: ProcessPoolExecutor for true CPU parallelism (threads
    # are limited by the GIL for this CPU-bound sklearn work). Each process uses 1 RF
    # thread to avoid oversubscription.
    n_jobs = 1 if opts.n_workers > 1 else -1  # -1 = use all cores when single worker

    tasks = []
    for idir in repeat_dirs:
        data_split_filepath = os.path.join(opts.splits_directory, idir, "data_split.json")
        if not os.path.isfile(data_split_filepath):
            print(f"Warning: skipping {idir}, missing data_split.json", file=sys.stderr)
            continue
        with open(data_split_filepath, "r") as f:
            data_split = json.load(f)
        output_dirpath = os.path.join(opts.output_directory, idir, "augur")
        os.makedirs(output_dirpath, exist_ok=True)
        for idx, (train, val, test) in enumerate(data_split):
            result_path = os.path.join(output_dirpath, f"split_{idx}_results.p")
            if os.path.exists(result_path):
                print(f"Skipping split {idx} in {idir}; existing result found")
                continue
            train_c = [*train, *val]
            tasks.append(
                (
                    idir,
                    idx,
                    train_c,
                    test,
                    output_dirpath,
                    opts.seed_base + int(idir.split("_")[-1]) * 100 + idx,
                )
            )

    if opts.n_workers <= 1:
        for t in tasks:
            idir, idx, train_c, test, output_dirpath, random_seed = t
            _, _, err = _run_one_split(
                idir, idx, train_c, test,
                combined_data, combined_labels, combined_graph_ids, combined_cell_type_clusters,
                output_dirpath, n_jobs, random_seed,
                opts.subsample_size, opts.n_subsamples, opts.n_trees,
            )
            if err is not None:
                print(f"Warning: Augur failed for {idir} split {idx}: {err}", file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=opts.n_workers) as executor:
            futures = {
                executor.submit(
                    _run_one_split,
                    idir, idx, train_c, test,
                    combined_data, combined_labels, combined_graph_ids, combined_cell_type_clusters,
                    output_dirpath, n_jobs, random_seed,
                    opts.subsample_size, opts.n_subsamples, opts.n_trees,
                ): (idir, idx)
                for (idir, idx, train_c, test, output_dirpath, random_seed) in tasks
            }
            for fut in as_completed(futures):
                idir, idx = futures[fut]
                try:
                    _, _, err = fut.result()
                    if err is not None:
                        print(f"Warning: Augur failed for {idir} split {idx}: {err}", file=sys.stderr)
                except Exception as e:
                    print(f"Warning: Augur failed for {idir} split {idx}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
