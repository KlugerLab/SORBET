#!/usr/bin/env python3
"""Run CytoCommunity baseline on explicit repeat/fold split JSONs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SORBET.baselines.cytocommunity import learning
from SORBET.baselines.cytocommunity.spatial_graphs import create_spatial_omics_image_dataset
from SORBET.baselines.utils import extract_graph_data


def build_dataset(data_directory: Path, data_key: str, output_directory: Path, force_recompute: bool):
    graph_ids, graph_labels, (vertices, edges), data_arrs, _ = extract_graph_data(
        str(data_directory),
        data_key,
    )

    dataset_root = output_directory / "cytocommunity_data"
    processed_path = dataset_root / "processed" / "SpatialOmicsImageDataset.pt"
    if processed_path.exists() and force_recompute:
        processed_path.unlink()

    dataset = create_spatial_omics_image_dataset(
        vertices,
        edges,
        data_arrs,
        graph_labels,
        str(dataset_root),
    )
    return list(graph_ids), dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    parser.add_argument("splits_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--data_key", type=str, default="non_normalized")
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--force_recompute", action="store_true", default=False)
    args = parser.parse_args()

    if not args.data_directory.is_dir():
        print(f"Error: data directory not found: {args.data_directory}", file=sys.stderr)
        return 1
    if not args.splits_directory.is_dir():
        print(f"Error: splits directory not found: {args.splits_directory}", file=sys.stderr)
        return 1

    args.output_directory.mkdir(parents=True, exist_ok=True)
    learning.Num_Epoch = args.epochs
    graph_ids, dataset = build_dataset(
        args.data_directory,
        args.data_key,
        args.output_directory,
        args.force_recompute,
    )
    graph_index = {graph_id: idx for idx, graph_id in enumerate(graph_ids)}

    for repeat_dir in sorted(args.splits_directory.iterdir()):
        if not repeat_dir.is_dir() or "repeat_" not in repeat_dir.name:
            continue
        split_path = repeat_dir / "data_split.json"
        if not split_path.is_file():
            print(f"Warning: skipping {repeat_dir.name}, missing data_split.json", file=sys.stderr)
            continue

        data_split = json.loads(split_path.read_text())
        output_dir = args.output_directory / repeat_dir.name / "cytocommunity"
        output_dir.mkdir(parents=True, exist_ok=True)
        repeat_idx = int(repeat_dir.name.split("_")[-1])

        for idx, (train, val, test) in enumerate(data_split):
            result_path = output_dir / f"split_{idx}_results.p"
            if result_path.exists() and not args.force_recompute:
                print(f"Skipping split {idx} in {repeat_dir.name}; existing result found")
                continue

            train_c = [*train, *val]
            missing = [graph_id for graph_id in [*train_c, *test] if graph_id not in graph_index]
            if missing:
                print(
                    f"Error: {repeat_dir.name} split {idx} has IDs not present in graphs: {missing}",
                    file=sys.stderr,
                )
                return 1

            train_indices = [graph_index[graph_id] for graph_id in train_c]
            test_indices = [graph_index[graph_id] for graph_id in test]
            random_seed = args.seed_base + repeat_idx * 100 + idx

            labels, preds, model = learning.train_combined_model(
                dataset,
                train_indices,
                test_indices,
                random_seed=random_seed,
            )

            with result_path.open("wb") as handle:
                pickle.dump([labels, preds, [test]], handle)

            model_path = output_dir / f"split_{idx}_model.p"
            with model_path.open("wb") as handle:
                pickle.dump(model, handle)

            print(f"Split Idx {idx} in {repeat_dir.name} complete")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
