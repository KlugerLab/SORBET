#!/usr/bin/env python3
"""Validate that the sparse CCA marker-prioritization packet is Fig. 5-ready."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REQUIRED = (
    "component_weights_long.csv",
    "marker_weight_norms.csv",
    "ranked_markers_cosmx.csv",
    "ranked_markers_imc.csv",
    "ranked_markers_codex.csv",
    "marker_program_heatmap_source.csv",
    "local_moran_summary.csv",
    "marker_subset_performance.csv",
    "sparse_cca_artifact_manifest.csv",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = []
    failures = []
    for name in REQUIRED:
        path = args.output_root / name
        exists = path.is_file()
        rows.append({"check": f"exists:{name}", "status": "pass" if exists else "fail", "detail": str(path)})
        if not exists:
            failures.append(name)

    ranked = args.output_root / "ranked_markers_cosmx.csv"
    if ranked.is_file():
        marker_rows = read_csv(ranked)
        selected = [row for row in marker_rows if int(float(row["selected"]))]
        excluded = [row for row in marker_rows if not int(float(row["selected"]))]
        checks = {
            "cosmx_selected_nonempty": bool(selected),
            "cosmx_excluded_nonempty": bool(excluded),
        }
        for check, ok in checks.items():
            rows.append({"check": check, "status": "pass" if ok else "fail", "detail": f"selected={len(selected)} excluded={len(excluded)}"})
            if not ok:
                failures.append(check)

    perf = args.output_root / "marker_subset_performance.csv"
    if perf.is_file():
        perf_rows = read_csv(perf)
        complete_sets = {row["marker_set"] for row in perf_rows if row.get("status") in {"complete", "official_full_reference"}}
        ok = {"full", "scca_selected", "scca_excluded"} <= complete_sets
        rows.append({"check": "marker_subset_all_complete", "status": "pass" if ok else "fail", "detail": ",".join(sorted(complete_sets))})
        if not ok:
            failures.append("marker_subset_all_complete")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["check", "status", "detail"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    if failures:
        print("Marker-prioritization QA failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Marker-prioritization QA passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
