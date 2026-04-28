#!/usr/bin/env python3
"""Create repeated stratified split JSONs for regenerated graph datasets.

This intentionally reads graph labels directly from OmicsGraph HDF5 files via
h5py so split creation does not depend on the training runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def read_graph_labels(graphs_dir: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    for path in sorted(graphs_dir.glob("*.h5py")):
        with h5py.File(path, "r") as handle:
            labels[path.stem] = int(handle["graph_label"][:].flat[0])
    if not labels:
        raise FileNotFoundError(f"No .h5py graphs found in {graphs_dir}")
    return labels


def stratified_kfold_split(
    graph_label_map: dict[str, int],
    n_folds: int,
    include_validation: bool,
    random_state: int,
) -> list[list[list[str]]]:
    positives = [key for key, value in graph_label_map.items() if value != 0]
    negatives = [key for key, value in graph_label_map.items() if value == 0]
    rng = np.random.default_rng(random_state)
    positive_folds = np.array_split(rng.permutation(positives), n_folds)
    negative_folds = np.array_split(rng.permutation(negatives), n_folds)

    split: list[list[list[str]]] = []
    for fold_idx in range(n_folds):
        test = [*positive_folds[fold_idx], *negative_folds[fold_idx]]
        if include_validation:
            val_idx = (fold_idx + 1) % n_folds
            val = [*positive_folds[val_idx], *negative_folds[val_idx]]
            train: list[str] = []
            for train_idx in range(n_folds):
                if train_idx not in {fold_idx, val_idx}:
                    train.extend([*positive_folds[train_idx], *negative_folds[train_idx]])
            split.append([list(map(str, train)), list(map(str, val)), list(map(str, test))])
        else:
            train = []
            for train_idx in range(n_folds):
                if train_idx != fold_idx:
                    train.extend([*positive_folds[train_idx], *negative_folds[train_idx]])
            split.append([list(map(str, train)), list(map(str, test))])
    return split


def write_splits(
    labels: dict[str, int],
    output_dir: Path,
    n_repeats: int,
    n_folds: int,
    seed_base: int,
    allow_existing: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for repeat in range(n_repeats):
        repeat_dir = output_dir / f"repeat_{repeat}"
        data_split = repeat_dir / "data_split.json"
        no_val_split = repeat_dir / "data_split_no_val.json"
        if (data_split.exists() or no_val_split.exists()) and not allow_existing:
            raise FileExistsError(
                f"Refusing to overwrite existing split files in {repeat_dir}; "
                "use --allow-existing to keep existing files."
            )
        repeat_dir.mkdir(parents=True, exist_ok=True)
        seed = seed_base + repeat
        split_3way = stratified_kfold_split(labels, n_folds, include_validation=True, random_state=seed)
        split_2way = stratified_kfold_split(labels, n_folds, include_validation=False, random_state=seed)
        if not data_split.exists() or allow_existing:
            data_split.write_text(json.dumps(split_3way), encoding="utf-8")
        if not no_val_split.exists() or allow_existing:
            no_val_split.write_text(json.dumps(split_2way), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--allow-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    labels = read_graph_labels(args.graphs_dir)
    write_splits(
        labels,
        args.output_dir,
        n_repeats=args.n_repeats,
        n_folds=args.n_folds,
        seed_base=args.seed_base,
        allow_existing=args.allow_existing,
    )
    positives = sum(labels.values())
    print(
        f"Wrote {args.n_repeats} repeat(s) x {args.n_folds} folds to {args.output_dir} "
        f"for {len(labels)} graphs ({positives} positive, {len(labels) - positives} negative)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
