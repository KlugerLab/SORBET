#!/usr/bin/env python3
"""Validate faithful manuscript figure outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


MIN_DOUBLE_COL_WIDTH_PX = int(183 / 25.4 * 300)
MIN_REASONABLE_HEIGHT_PX = 900
MAX_NATURE_HEIGHT_PX = int(170 / 25.4 * 300 * 1.12)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "figure_id",
        "png_exists",
        "pdf_exists",
        "source_data_exists",
        "width_px",
        "height_px",
        "status",
        "layout_status",
        "qa_status",
        "issues",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_row(row: dict[str, str]) -> dict[str, object]:
    issues: list[str] = []
    png = Path(row["png"])
    pdf = Path(row["pdf"])
    source_data = Path(row["source_data"])
    width = 0
    height = 0
    if not png.is_file():
        issues.append("missing_png")
    else:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(png) as image:
            width, height = image.size
        if width < MIN_DOUBLE_COL_WIDTH_PX:
            issues.append("png_width_below_183mm_300dpi")
        if height < MIN_REASONABLE_HEIGHT_PX:
            issues.append("png_height_unusually_small")
        if height > MAX_NATURE_HEIGHT_PX:
            issues.append("png_height_exceeds_nature_target")
    if not pdf.is_file():
        issues.append("missing_pdf")
    if not source_data.is_file():
        issues.append("missing_source_data")
    if row.get("status") == "blocked":
        issues.append("science_status_blocked")
    if row.get("layout_status") == "blocked":
        issues.append("layout_status_blocked")
    if row.get("layout_status") == "faithful_partial":
        issues.append("layout_faithful_partial")
    return {
        "figure_id": row["figure_id"],
        "png_exists": int(png.is_file()),
        "pdf_exists": int(pdf.is_file()),
        "source_data_exists": int(source_data.is_file()),
        "width_px": width,
        "height_px": height,
        "status": row.get("status", ""),
        "layout_status": row.get("layout_status", ""),
        "qa_status": "pass" if not issues else "fail",
        "issues": ";".join(issues),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-blocked", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_csv(args.manifest)
    qa_rows = [validate_row(row) for row in rows]
    write_csv(args.output, qa_rows)
    failures = [row for row in qa_rows if row["qa_status"] == "fail"]

    hard_failures = []
    for row in failures:
        issues = set(row["issues"].split(";"))
        allowed = set()
        if args.allow_blocked:
            allowed.update({"science_status_blocked", "layout_status_blocked"})
        if args.allow_partial:
            allowed.add("layout_faithful_partial")
        if not issues.issubset(allowed):
            hard_failures.append(row)

    print(f"Validated {len(qa_rows)} faithful figures")
    print(f"Failures: {len(failures)}")
    if failures:
        for row in failures:
            print(f"{row['figure_id']}: {row['issues']}")
    if hard_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
