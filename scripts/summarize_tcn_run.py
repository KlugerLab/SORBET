#!/usr/bin/env python3
"""Summarize a regenerated TCN run and write small submission manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except pd.errors.EmptyDataError:
        return 0


def load_pickle_len(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fh:
        obj = pickle.load(fh)
    return int(len(obj)) if hasattr(obj, "__len__") else 0


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "figures").rglob("*")):
        if not path.is_file():
            continue
        rows.append(
            {
                "path": str(path),
                "relative_path": str(path.relative_to(root / "figures")),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--chosen-p", required=True, type=float)
    parser.add_argument("--idws-threshold", required=True, type=float)
    parser.add_argument("--write-summary", required=True, type=Path)
    parser.add_argument("--write-manifest", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Missing TCN run root: {root}")
    figures = root / "figures"
    cache = root / "cache"
    scores_path = cache / "chosen_scores.npy"
    score_stats = {
        "chosen_score_min": "",
        "chosen_score_max": "",
        "chosen_score_mean": "",
        "chosen_score_std": "",
        "n_score_positive": "",
        "n_score_negative": "",
    }
    if scores_path.exists():
        scores = np.load(scores_path)
        score_stats = {
            "chosen_score_min": f"{float(np.min(scores)):.10f}",
            "chosen_score_max": f"{float(np.max(scores)):.10f}",
            "chosen_score_mean": f"{float(np.mean(scores)):.10f}",
            "chosen_score_std": f"{float(np.std(scores)):.10f}",
            "n_score_positive": int(np.sum(scores > 0)),
            "n_score_negative": int(np.sum(scores < 0)),
        }

    metadata = read_json(cache / "chosen_scores_metadata.json")
    row = {
        "run_root": str(root),
        "chosen_p": f"{float(args.chosen_p):g}",
        "metadata_chosen_p": metadata.get("chosen_p", ""),
        "idws_threshold": f"{float(args.idws_threshold):g}",
        "idws_significant_combinations": load_pickle_len(cache / "sclusters_indices_idws.pkl"),
        "original_label_significant_combinations": load_pickle_len(cache / "sclusters_indices_org.pkl"),
        "signature_idws_rows": count_csv_rows(figures / "signature_idws.csv"),
        "signature_origin_rows": count_csv_rows(figures / "signature_originL.csv"),
        "performance_panel_count": len(list((figures / "performance").glob("*.svg"))) if (figures / "performance").is_dir() else 0,
        **score_stats,
    }
    write_csv(args.write_summary, [row])
    rows = manifest_rows(root)
    write_csv(args.write_manifest, rows or [{"path": str(figures), "relative_path": "", "size_bytes": 0, "sha256": ""}])
    print(f"Wrote {args.write_summary}")
    print(f"Wrote {args.write_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
