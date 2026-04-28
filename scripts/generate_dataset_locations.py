#!/usr/bin/env python3
"""Regenerate simple cell-location pickle files from raw IMC/CODEX inputs."""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import pandas as pd


def generate_imc(raw_dir: Path, output_file: Path) -> None:
    locations: dict[str, dict[int, tuple[float, float]]] = {}
    for label_dir in ("DCB", "NDB"):
        input_dir = raw_dir / label_dir
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Missing IMC raw directory: {input_dir}")
        for csv_path in sorted(input_dir.glob("*.csv")):
            graph_locations: dict[int, tuple[float, float]] = {}
            with csv_path.open(newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                if len(header) <= 45:
                    raise ValueError(f"IMC file lacks expected x/y columns 44/45: {csv_path}")
                for row in reader:
                    cell_id = int(row[1])
                    graph_locations[cell_id] = (float(row[44]), float(row[45]))
            locations[csv_path.stem] = graph_locations

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("wb") as handle:
        pickle.dump(locations, handle)


def generate_codex(raw_dir: Path, output_file: Path) -> None:
    csv_path = raw_dir / "CRC_clusters_neighborhoods_markers.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CODEX raw marker file: {csv_path}")
    codex_data = pd.read_csv(csv_path)

    locations: dict[str, dict[int, tuple[float, float]]] = {}
    for patient_id in sorted(codex_data["patients"].unique()):
        patient_data = codex_data[codex_data["patients"] == patient_id]
        labels = set(patient_data["groups"])
        if len(labels) != 1:
            raise ValueError(f"Expected one CODEX label group for patient {patient_id}, got {sorted(labels)}")
        graph_label = labels.pop() % 2
        graph_id = f"patient_{patient_id}_label_{graph_label}"
        locations[graph_id] = {
            int(cell_id): (float(x), float(y))
            for cell_id, x, y in patient_data[["CellID", "X:X", "Y:Y"]].itertuples(index=False, name=None)
        }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("wb") as handle:
        pickle.dump(locations, handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("imc", "codex"))
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset == "imc":
        generate_imc(args.raw_dir, args.output_file)
    elif args.dataset == "codex":
        generate_codex(args.raw_dir, args.output_file)
    else:
        raise AssertionError(args.dataset)
    print(f"Wrote {args.dataset} cell locations to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
