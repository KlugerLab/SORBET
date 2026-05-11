#!/usr/bin/env python3
"""Move untracked exploratory files out of the submission working tree.

The script archives untracked files reported by git while preserving the
current submission packet, validation manifests, and audit outputs.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_ROOT = Path("/banach1/shay/SORBET_submission_cleanup_20260511/untracked_exploration")

KEEP_EXACT = {
    "docs/CODEX_FULL_STOCHASTIC_TOP2_RESULTS.md",
    "docs/COSMX_GRAPH_GENERATION_PIPELINE_AUDIT.md",
    "docs/COSMX_GRAPH_SOURCE_AUDIT.md",
    "docs/IMC_CODEX_REGRESSION_AUDIT.md",
    "docs/IMC_CODEX_TOP3_STOCHASTIC_FINAL_TEST.md",
    "scripts/archive_legacy_outputs_for_submission.py",
    "scripts/archive_unrelated_exploration_files.py",
    "scripts/assemble_promoted_figure_packet.py",
    "scripts/plot_baselines_vs_sorbet_roc.py",
    "scripts/prepare_imc_codex_regression_artifacts.py",
    "scripts/prepare_origin_paper_norm_variants.py",
    "scripts/report_baselines_and_sorbet_auc.py",
    "scripts/run_baselines_combine_plots.py",
    "scripts/run_baselines_cytocommunity.py",
    "scripts/run_full_pipeline_from_raw.sh",
    "scripts/run_imc_codex_regression_experiments.py",
    "scripts/run_imc_codex_sorbet_variants.py",
    "scripts/summarize_imc_codex_regression_results.py",
}

KEEP_PREFIXES = (
    "docs/canonical_revision_reference_2026-04-28/",
    "docs/cosmx_graph_generation_pipeline/",
    "docs/external_top_models_repro/",
    "scripts/audit/",
)


def untracked_files() -> list[Path]:
    output = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
    )
    return [Path(item.decode()) for item in output.split(b"\0") if item]


def should_keep(path: Path) -> bool:
    rel = path.as_posix()
    if rel in KEEP_EXACT:
        return True
    return any(rel.startswith(prefix) for prefix in KEEP_PREFIXES)


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["action", "source", "destination", "status", "reason"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def remove_empty_dirs() -> None:
    for root_name in ("docs", "scripts"):
        root = ROOT / root_name
        for path in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                path.rmdir()
            except OSError:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "docs/external_top_models_repro/manifests/untracked_exploration_archive_20260511.csv"),
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    archive_root = Path(args.archive_root)
    rows: list[dict[str, str]] = []
    for rel_path in untracked_files():
        if should_keep(rel_path):
            rows.append(
                {
                    "action": "keep",
                    "source": rel_path.as_posix(),
                    "destination": "",
                    "status": "kept",
                    "reason": "submission-critical audit, manifest, metric, or command surface",
                }
            )
            continue
        source = ROOT / rel_path
        destination = archive_root / rel_path
        rows.append(
            {
                "action": "archive",
                "source": rel_path.as_posix(),
                "destination": str(destination),
                "status": "planned" if not args.execute else "moved",
                "reason": "untracked exploratory file outside the promoted-model submission packet",
            }
        )
        if args.execute:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    if args.execute:
        remove_empty_dirs()
    write_manifest(Path(args.manifest), rows)
    for row in rows:
        print(f"{row['status']:8s} {row['action']:8s} {row['source']} {('-> ' + row['destination']) if row['destination'] else ''}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
