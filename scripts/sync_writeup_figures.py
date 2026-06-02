#!/usr/bin/env python3
"""Sync ready regenerated figures into the writeup image directory."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--writeup-image-root", default="/home/shay/SORBET_writeup_rev/Wrteup/images", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_csv(args.manifest)
    planned: list[tuple[Path, Path, str]] = []
    skipped: list[tuple[str, str, str]] = []
    for row in rows:
        status = row.get("status", "")
        layout_status = row.get("layout_status", "")
        can_sync = status == "ready" and layout_status in {"faithful", "ready"}
        if args.allow_partial and status == "ready" and layout_status.startswith("faithful"):
            can_sync = True
        if not can_sync:
            skipped.append((row["figure_id"], status, layout_status))
            continue
        source = Path(row["png"])
        target = args.writeup_image_root / Path(row["target_path"]).name
        planned.append((source, target, row["figure_id"]))
    for source, target, figure_id in planned:
        print(f"{figure_id}: {source} -> {target}")
        if args.execute:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    print(f"Planned sync: {len(planned)} figures")
    print(f"Skipped not-final: {len(skipped)} figures")
    for figure_id, status, layout_status in skipped:
        print(f"SKIP {figure_id}: {status}/{layout_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
