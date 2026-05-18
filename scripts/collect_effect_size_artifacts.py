#!/usr/bin/env python3
"""Collect effect-size and confidence-interval artifacts for submission docs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TCN_ROOT = Path(
    "/banach1/shay/submission_ready_20260428/downstream_runs/"
    "tcn_model_faithful_cps_by_dataset_20260516_001"
)
DEFAULT_TCELL_COSMX_TESTS = ROOT / "docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv"
DEFAULT_TCELL_OTHER_TESTS = ROOT / "docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_tests_20260517.csv"
DEFAULT_MANIFEST = ROOT / "docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv"
DEFAULT_SUMMARY = ROOT / "docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def add_manifest_row(
    rows: list[dict[str, Any]],
    artifact_id: str,
    analysis: str,
    role: str,
    path: Path,
) -> None:
    rows.append(
        {
            "artifact_id": artifact_id,
            "analysis": analysis,
            "role": role,
            "path": str(path),
            "exists": int(path.is_file()),
            "sha256": sha256_file(path) if path.is_file() else "",
        }
    )


def summarize_tcn_effect_sizes(tcn_root: Path, manifest_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    top_marker_dir = tcn_root / "figures" / "top_markers"
    for path in sorted(top_marker_dir.glob("top_markers_effect_sizes_*.csv")):
        cell_type = path.stem.replace("top_markers_effect_sizes_", "")
        add_manifest_row(manifest_rows, f"tcn_effect_sizes_{cell_type}", "TCN marker effects", "effect_size_csv", path)
        data = read_csv(path)
        significant = [
            row
            for row in data
            if finite_float(row.get("P_Adj_BY", "nan")) <= 0.05
        ]
        with_ci = [
            row
            for row in data
            if math.isfinite(finite_float(row.get("Delta_CI_Low", "nan")))
            and math.isfinite(finite_float(row.get("Delta_CI_High", "nan")))
        ]
        rows.append(
            {
                "analysis": "TCN marker effects",
                "dataset": "cosmx",
                "stratum": cell_type,
                "source_path": str(path),
                "n_rows": len(data),
                "n_significant_q05": len(significant),
                "n_rows_with_ci": len(with_ci),
                "effect_size_column": "Cliffs_Delta",
                "ci_columns": "Delta_CI_Low;Delta_CI_High",
                "q_value_column": "P_Adj_BY",
            }
        )
        forest = path.with_name(f"top_markers_effect_size_forest_{cell_type}.svg")
        add_manifest_row(manifest_rows, f"tcn_effect_size_forest_{cell_type}", "TCN marker effects", "forest_svg", forest)
    return rows


def summarize_tcell_tests(
    path: Path,
    dataset_scope: str,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    add_manifest_row(manifest_rows, f"tcell_tests_{dataset_scope}", "T-cell/MHC proximity", "tests_csv", path)
    if not path.is_file():
        return [
            {
                "analysis": "T-cell/MHC proximity",
                "dataset": dataset_scope,
                "stratum": "all",
                "source_path": str(path),
                "n_rows": 0,
                "n_significant_q05": 0,
                "n_rows_with_ci": 0,
                "effect_size_column": "cliffs_delta",
                "ci_columns": "median_diff_ci_low;median_diff_ci_high",
                "q_value_column": "q_value_by_all_tests",
                "status": "missing",
            }
        ]
    data = read_csv(path)
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in data:
        dataset = row.get("dataset", dataset_scope)
        graph_label = row.get("graph_label", "all")
        groups.setdefault((dataset, graph_label), []).append(row)
    rows: list[dict[str, Any]] = []
    for (dataset, graph_label), group in sorted(groups.items()):
        tested = [row for row in group if row.get("status", "tested") == "tested"]
        significant = [
            row
            for row in tested
            if finite_float(row.get("q_value_by_all_tests", "nan")) <= 0.05
        ]
        with_ci = [
            row
            for row in tested
            if math.isfinite(finite_float(row.get("median_diff_ci_low", "nan")))
            and math.isfinite(finite_float(row.get("median_diff_ci_high", "nan")))
        ]
        rows.append(
            {
                "analysis": "T-cell/MHC proximity",
                "dataset": dataset,
                "stratum": f"graph_label_{graph_label}",
                "source_path": str(path),
                "n_rows": len(group),
                "n_tested_rows": len(tested),
                "n_significant_q05": len(significant),
                "n_rows_with_ci": len(with_ci),
                "effect_size_column": "cliffs_delta",
                "ci_columns": "median_diff_ci_low;median_diff_ci_high",
                "q_value_column": "q_value_by_all_tests",
                "status": "ok",
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcn-root", default=str(DEFAULT_TCN_ROOT))
    parser.add_argument("--tcell-cosmx-tests", default=str(DEFAULT_TCELL_COSMX_TESTS))
    parser.add_argument("--tcell-other-tests", default=str(DEFAULT_TCELL_OTHER_TESTS))
    parser.add_argument("--manifest-output", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    summary_rows.extend(summarize_tcn_effect_sizes(Path(args.tcn_root), manifest_rows))
    summary_rows.extend(summarize_tcell_tests(Path(args.tcell_cosmx_tests), "cosmx", manifest_rows))
    summary_rows.extend(summarize_tcell_tests(Path(args.tcell_other_tests), "imc_codex", manifest_rows))
    if not args.no_write:
        write_csv(manifest_rows, Path(args.manifest_output))
        write_csv(summary_rows, Path(args.summary_output))
    for row in summary_rows:
        print(
            "{analysis},{dataset},{stratum},{n_rows},{n_significant_q05},{n_rows_with_ci}".format(
                **row
            )
        )
    if not summary_rows:
        print("No effect-size artifacts found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
