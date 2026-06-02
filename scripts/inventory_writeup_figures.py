#!/usr/bin/env python3
"""Inventory manuscript figure paths and original-layout references."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

from PIL import Image


INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


FIGURE_REQUIREMENTS: dict[str, dict[str, str]] = {
    "fig.1.overview_perf": {
        "figure_group": "main",
        "required_sources": "CosMx final_summary; batch holdout; graph prediction panel",
        "current_status": "partial",
        "layout_goal": "Original method/performance multi-panel structure with refreshed promoted-model metrics.",
    },
    "fig.3.tissue_prioritization": {
        "figure_group": "main",
        "required_sources": "model-faithful CPS/IDWS embeddings; tissue maps; PCA/kNN; T-cell/MHC association tables",
        "current_status": "partial",
        "layout_goal": "Original CPS/IDWS embedding, tissue, PCA/kNN, and immune-association panel order.",
    },
    "fig.4.tcn_analysis": {
        "figure_group": "main",
        "required_sources": "model-faithful TCN patterns; CT-distance significance; marker heatmaps; RBO/performance tables",
        "current_status": "partial",
        "layout_goal": "Original TCN schematic/statistical cascade plus TCN marker/significance panels.",
    },
    "fig.5.marker_prioritization": {
        "figure_group": "main",
        "required_sources": "combined sparse CCA weights; ranked markers; Local Moran's I; same-split marker-subset ROC",
        "current_status": "blocked",
        "layout_goal": "Original sparse-CCA schematic, marker ranking, heatmaps, ROC, and Local Moran's I panels.",
    },
    "fig.6.additional_datasets": {
        "figure_group": "main",
        "required_sources": "same-split IMC/CODEX metrics; CPS/IDWS embeddings; tissue panels; marker/biology summaries",
        "current_status": "partial",
        "layout_goal": "Original IMC/CODEX performance, CPS/tissue, and marker-importance layout.",
    },
    "graph_predictions.validation": {
        "figure_group": "supplement",
        "required_sources": "graph-level predictions from validation/rescore outputs",
        "current_status": "partial",
        "layout_goal": "Original graph-prediction validation panel, with validation clearly labeled non-final.",
    },
    "sfig.2.cosmx_tissue": {
        "figure_group": "supplement",
        "required_sources": "CosMx model-faithful CPS tissue visualizations",
        "current_status": "partial",
        "layout_goal": "Original CosMx tissue montage structure using regenerated CPS maps.",
    },
    "sfig.3.c1_tissue": {
        "figure_group": "supplement",
        "required_sources": "IMC model-faithful CPS tissue visualizations",
        "current_status": "partial",
        "layout_goal": "Original IMC/C1 tissue montage structure using regenerated CPS maps.",
    },
    "sfig.4.CODEX_tissue": {
        "figure_group": "supplement",
        "required_sources": "CODEX model-faithful CPS tissue visualizations",
        "current_status": "partial",
        "layout_goal": "Original CODEX tissue montage structure using regenerated CPS maps.",
    },
    "sfig.5.cell_niche_embeddings": {
        "figure_group": "supplement",
        "required_sources": "CosMx/IMC/CODEX CNE UMAPs",
        "current_status": "partial",
        "layout_goal": "Original cross-dataset CNE embedding panel grid.",
    },
    "sfig.6.subgraph_embeddings": {
        "figure_group": "supplement",
        "required_sources": "CosMx/IMC/CODEX SE/subgraph UMAPs",
        "current_status": "partial",
        "layout_goal": "Original cross-dataset subgraph embedding panel grid.",
    },
    "sfig.7.marker_programs": {
        "figure_group": "supplement",
        "required_sources": "combined sparse CCA marker-program weights for all datasets",
        "current_status": "blocked",
        "layout_goal": "Original marker-program heatmap panels across datasets.",
    },
    "sfig.8.tcell_analysis": {
        "figure_group": "supplement",
        "required_sources": "CosMx/IMC/CODEX T-cell-style association tables and heatmaps",
        "current_status": "ready",
        "layout_goal": "Original T-cell association panel style, with cautious association wording.",
    },
    "sfig.9.pca_center": {
        "figure_group": "supplement",
        "required_sources": "model-faithful CPS PCA/mislabeling plots",
        "current_status": "ready",
        "layout_goal": "Original PCA/mislabeling panel structure.",
    },
    "sfig.9.cosmx_qc": {
        "figure_group": "supplement",
        "required_sources": "CosMx graph/preprocessing QC summaries",
        "current_status": "partial",
        "layout_goal": "Original CosMx QC diagnostics structure.",
    },
    "sfig.10.TCN_patterns": {
        "figure_group": "supplement",
        "required_sources": "TCN pattern heatmaps",
        "current_status": "ready",
        "layout_goal": "Original selected TCN-pattern heatmap montage.",
    },
    "sfig.11.TCN_ct_significance": {
        "figure_group": "supplement",
        "required_sources": "TCN CT-distance significance heatmaps",
        "current_status": "ready",
        "layout_goal": "Original selected CT-distance significance montage.",
    },
    "sfig.12.TCN_marker_heatmap.a": {
        "figure_group": "supplement",
        "required_sources": "TCN marker heatmap signatures",
        "current_status": "ready",
        "layout_goal": "Original marker-heatmap supplement part A.",
    },
    "sfig.12.TCN_marker_heatmap.b": {
        "figure_group": "supplement",
        "required_sources": "TCN marker heatmap signatures",
        "current_status": "ready",
        "layout_goal": "Original marker-heatmap supplement part B.",
    },
    "sfig.13.TCN_classifier_perf": {
        "figure_group": "supplement",
        "required_sources": "TCN marker/cell-type classifier performance tables",
        "current_status": "ready",
        "layout_goal": "Original TCN classifier-performance panel structure.",
    },
    "sfig.14.TCN_Marker_Per_CT": {
        "figure_group": "supplement",
        "required_sources": "TCN marker-per-cell-type effect tables",
        "current_status": "ready",
        "layout_goal": "Original marker-per-cell-type heatmap/violin structure.",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def figure_id_from_include(include_path: str) -> str:
    return Path(include_path).stem


def strip_latex_comment(line: str) -> str:
    escaped = False
    for idx, char in enumerate(line):
        if char == "\\":
            escaped = not escaped
            continue
        if char == "%" and not escaped:
            return line[:idx]
        escaped = False
    return line


def parse_includes(tex: Path) -> list[tuple[int, str]]:
    includes: list[tuple[int, str]] = []
    with tex.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            for match in INCLUDE_RE.finditer(strip_latex_comment(line)):
                includes.append((lineno, match.group(1)))
    return includes


def image_size(path: Path) -> tuple[int, int]:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        return image.size


def build_rows(tex: Path, image_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for lineno, include_path in parse_includes(tex):
        figure_id = figure_id_from_include(include_path)
        original_path = (tex.parent / include_path).resolve()
        if not original_path.exists():
            original_path = (image_root / Path(include_path).name).resolve()
        exists = original_path.is_file()
        width, height = image_size(original_path) if exists else (0, 0)
        requirement = FIGURE_REQUIREMENTS.get(
            figure_id,
            {
                "figure_group": "unknown",
                "required_sources": "unclassified",
                "current_status": "unknown",
                "layout_goal": "Unclassified figure; inspect manuscript before use.",
            },
        )
        rows.append(
            {
                "figure_id": figure_id,
                "figure_group": requirement["figure_group"],
                "include_path": include_path,
                "tex_line": lineno,
                "original_path": str(original_path),
                "original_exists": int(exists),
                "original_width_px": width,
                "original_height_px": height,
                "original_sha256": sha256_file(original_path) if exists else "",
                "target_path": include_path,
                "required_sources": requirement["required_sources"],
                "current_status": requirement["current_status"],
                "layout_goal": requirement["layout_goal"],
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "figure_id",
        "figure_group",
        "include_path",
        "tex_line",
        "original_path",
        "original_exists",
        "original_width_px",
        "original_height_px",
        "original_sha256",
        "target_path",
        "required_sources",
        "current_status",
        "layout_goal",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", required=True, type=Path)
    parser.add_argument("--image-root", type=Path, default=Path("/home/shay/SORBET_writeup_rev/Wrteup/images"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/external_top_models_repro/manifests/faithful_figure_layout_spec_20260521.csv"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = build_rows(args.tex.resolve(), args.image_root.resolve())
    write_csv(args.output, rows)
    blocked = sum(row["current_status"] == "blocked" for row in rows)
    print(f"Inventoried {len(rows)} manuscript figure includes")
    print(f"Blocked by source-data status: {blocked}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
