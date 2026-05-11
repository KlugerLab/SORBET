#!/usr/bin/env python3
"""Run CITRUS baseline: hierarchical clustering features + logistic regression."""
import argparse
import json
import os
import pickle
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from SORBET.baselines import citrus
from SORBET.baselines.utils import extract_graph_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_directory", type=str)
    parser.add_argument("splits_directory", type=str)
    parser.add_argument("output_directory", type=str)
    parser.add_argument("--citrus_features_filename", type=str, default="citrus_features.npz")
    parser.add_argument("--force_recompute", action="store_true", default=False)
    parser.add_argument("--data_key", type=str, default="non_normalized")
    parser.add_argument("--seed-base", type=int, default=42)
    opts = parser.parse_args()

    if not os.path.isdir(opts.data_directory):
        print(f"Error: data directory not found: {opts.data_directory}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(opts.splits_directory):
        print(f"Error: splits directory not found: {opts.splits_directory}", file=sys.stderr)
        sys.exit(1)
    os.makedirs(opts.output_directory, exist_ok=True)

    try:
        graph_ids, graph_labels, (vertices, _), data_arrs, _ = extract_graph_data(
            opts.data_directory, opts.data_key
        )
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"Error loading graph data: {e}", file=sys.stderr)
        sys.exit(1)

    label_map = {gid: gl for gid, gl in zip(graph_ids, graph_labels)}
    citrus_features_filepath = os.path.join(opts.output_directory, opts.citrus_features_filename)

    if not os.path.exists(citrus_features_filepath) or opts.force_recompute:
        try:
            citrus_graph_ids, citrus_features = citrus.citrus_precompute_features(
                data_arrs, graph_ids
            )
        except ValueError as e:
            print(f"Error precomputing CITRUS features: {e}", file=sys.stderr)
            sys.exit(1)
        np.savez(
            citrus_features_filepath,
            citrus_graph_ids=citrus_graph_ids,
            citrus_features=citrus_features,
        )
    else:
        citrus_precomputed = np.load(citrus_features_filepath, allow_pickle=True)
        citrus_graph_ids = citrus_precomputed["citrus_graph_ids"]
        citrus_features = citrus_precomputed["citrus_features"]
        if hasattr(citrus_graph_ids, "tolist"):
            citrus_graph_ids = citrus_graph_ids.tolist()

    citrus_labels = np.array([label_map[gid] for gid in citrus_graph_ids])

    for idir in sorted(os.listdir(opts.splits_directory)):
        if "repeat_" not in idir:
            continue
        data_split_filepath = os.path.join(opts.splits_directory, idir, "data_split.json")
        if not os.path.isfile(data_split_filepath):
            print(f"Warning: skipping {idir}, missing data_split.json", file=sys.stderr)
            continue
        with open(data_split_filepath, "r") as f:
            data_split = json.load(f)

        output_dirpath = os.path.join(opts.output_directory, idir, "citrus")
        os.makedirs(output_dirpath, exist_ok=True)

        for idx, (train, val, test) in enumerate(data_split):
            ofpath = os.path.join(output_dirpath, f"split_{idx}_results.p")
            if os.path.exists(ofpath) and not opts.force_recompute:
                print(f"Skipping split {idx} in {idir}; existing result found")
                continue

            train_c = [*train, *val]
            repeat_idx = int(idir.split("_")[-1])
            lr_model, (labels, preds), auroc, test_ids = citrus.citrus(
                citrus_features,
                citrus_labels,
                citrus_graph_ids,
                [train_c, test],
                random_seed=opts.seed_base + repeat_idx * 100 + idx,
            )
            if len(test_ids) != len(test) or any(ti != tj for ti, tj in zip(sorted(test), sorted(test_ids))):
                print(f"Warning: {idir} split {idx} test ID mismatch", file=sys.stderr)
            print(f"Split Idx {idx} in {idir} with AUROC: {auroc:.3f}")

            with open(ofpath, "wb") as ofile:
                pickle.dump([labels, preds, [test_ids]], ofile)
            ofpath = os.path.join(output_dirpath, f"split_{idx}_model.p")
            with open(ofpath, "wb") as ofile:
                pickle.dump(lr_model, ofile)


if __name__ == "__main__":
    main()
