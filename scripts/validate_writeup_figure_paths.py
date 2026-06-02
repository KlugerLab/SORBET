#!/usr/bin/env python3
"""Validate manuscript includegraphics paths and write a checksum manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEX = Path("/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex")
DEFAULT_OUTPUT = ROOT / "docs/external_top_models_repro/manifests/writeup_figure_paths_20260518.csv"
INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def iter_includegraphics(tex_path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for lineno, line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
        for match in INCLUDE_RE.finditer(strip_latex_comment(line)):
            rows.append((lineno, match.group(1)))
    return rows


def write_csv(rows: Sequence[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", default=str(DEFAULT_TEX))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tex_path = Path(args.tex)
    if not tex_path.is_file():
        raise SystemExit(f"Missing manuscript source: {tex_path}")
    tex_root = tex_path.parent
    rows: list[dict[str, Any]] = []
    for lineno, include_path in iter_includegraphics(tex_path):
        resolved = (tex_root / include_path).resolve()
        exists = resolved.is_file()
        rows.append(
            {
                "tex_path": str(tex_path),
                "line": lineno,
                "include_path": include_path,
                "resolved_path": str(resolved),
                "exists": int(exists),
                "size_bytes": resolved.stat().st_size if exists else "",
                "sha256": sha256_file(resolved) if exists else "",
            }
        )
    if not args.no_write:
        write_csv(rows, Path(args.output))
    missing = [row for row in rows if not row["exists"]]
    print(f"Checked {len(rows)} includegraphics paths in {tex_path}")
    print(f"Existing: {len(rows) - len(missing)}; missing: {len(missing)}")
    for row in missing:
        print(f"Missing line {row['line']}: {row['include_path']}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
