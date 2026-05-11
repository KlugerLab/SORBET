#!/usr/bin/env python3
"""Archive non-primary local outputs and externalize duplicate CosMx graphs.

This is intentionally conservative:

- source-of-truth CosMx final outputs stay local;
- legacy output directories are moved to a dated archive root, not discarded;
- the local CosMx graph directory is removed only after every file hashes
  identically to the copy under /banach1/shay/CosMx_graphs.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_ROOT = Path("/banach1/shay/SORBET_submission_cleanup_20260511")
DEFAULT_COSMX_GRAPH_ARCHIVE = Path("/banach1/shay/CosMx_graphs")

KEEP_OUTPUTS = {
    "model_search_10x5_docker",
    "model_search_10x5_docker_batch_holdout_20260428T102100Z",
    "submission_ready_artifacts_20260428",
}


@dataclass(frozen=True)
class ManifestRow:
    action: str
    source: str
    destination: str
    size_bytes: int
    status: str
    reason: str


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def tree_size(path: Path) -> int:
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_symlink():
            continue
        if child.is_file():
            total += child.stat().st_size
    return total


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def graph_hash_rows(local_graphs: Path, archived_graphs: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    local_files = sorted(local_graphs.glob("*.h5py"))
    archive_files = {path.name: path for path in archived_graphs.glob("*.h5py")}
    for local in local_files:
        archived = archive_files.get(local.name)
        local_sha = sha256_file(local)
        archive_sha = sha256_file(archived) if archived and archived.exists() else ""
        rows.append(
            {
                "graph": local.name,
                "local_path": str(local),
                "archive_path": str(archived) if archived else "",
                "local_size_bytes": str(local.stat().st_size),
                "archive_size_bytes": str(archived.stat().st_size) if archived and archived.exists() else "",
                "local_sha256": local_sha,
                "archive_sha256": archive_sha,
                "matches": str(bool(archived and local_sha == archive_sha)),
            }
        )
    extra = sorted(set(archive_files) - {path.name for path in local_files})
    for name in extra:
        archived = archive_files[name]
        rows.append(
            {
                "graph": name,
                "local_path": "",
                "archive_path": str(archived),
                "local_size_bytes": "",
                "archive_size_bytes": str(archived.stat().st_size),
                "local_sha256": "",
                "archive_sha256": sha256_file(archived),
                "matches": "False",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]] | list[ManifestRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    first = rows[0]
    if isinstance(first, ManifestRow):
        fieldnames = list(first.__dataclass_fields__)
        dict_rows = [row.__dict__ for row in rows]
    else:
        fieldnames = list(first)
        dict_rows = rows
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dict_rows)


def archive_outputs(args: argparse.Namespace, rows: list[ManifestRow]) -> None:
    outputs_dir = ROOT / "outputs"
    archive_dir = Path(args.archive_root) / "outputs"
    for path in sorted(outputs_dir.iterdir()):
        if path.name in KEEP_OUTPUTS:
            rows.append(
                ManifestRow(
                    action="keep",
                    source=str(path.relative_to(ROOT)),
                    destination="",
                    size_bytes=tree_size(path),
                    status="kept",
                    reason="source-of-truth, batch holdout, or current submission stub",
                )
            )
            continue
        if not path.is_dir():
            continue
        destination = archive_dir / path.name
        if destination.exists():
            rows.append(
                ManifestRow(
                    action="archive",
                    source=str(path.relative_to(ROOT)),
                    destination=str(destination),
                    size_bytes=tree_size(path),
                    status="skipped_destination_exists",
                    reason="legacy/non-promoted output; destination already present",
                )
            )
            continue
        rows.append(
            ManifestRow(
                action="archive",
                source=str(path.relative_to(ROOT)),
                destination=str(destination),
                size_bytes=tree_size(path),
                status="planned" if not args.execute else "moved",
                reason="legacy/non-promoted output not used by uncertainty_heuristic_final submission packet",
            )
        )
        if args.execute:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))


def externalize_cosmx_graphs(args: argparse.Namespace, rows: list[ManifestRow]) -> None:
    local_graphs = ROOT / "data" / "CosMx" / "graphs"
    archived_graphs = Path(args.cosmx_graph_archive)
    if local_graphs.is_symlink():
        rows.append(
            ManifestRow(
                action="externalize_cosmx_graphs",
                source=str(local_graphs.relative_to(ROOT)),
                destination=os.readlink(local_graphs),
                size_bytes=0,
                status="already_symlink",
                reason="local graph path already points to external storage",
            )
        )
        return
    if not local_graphs.exists():
        raise FileNotFoundError(local_graphs)
    if not archived_graphs.exists():
        raise FileNotFoundError(archived_graphs)

    hash_rows = graph_hash_rows(local_graphs, archived_graphs)
    graph_manifest = ROOT / "docs" / "external_top_models_repro" / "manifests" / "cosmx_graphs_local_to_banach_manifest.csv"
    write_csv(graph_manifest, hash_rows)
    all_match = bool(hash_rows) and all(row["matches"] == "True" for row in hash_rows)
    if not all_match:
        raise SystemExit(
            "Refusing to remove local CosMx graphs because the /banach1 copy does not hash-match. "
            f"See {graph_manifest}"
        )

    rows.append(
        ManifestRow(
            action="externalize_cosmx_graphs",
            source=str(local_graphs.relative_to(ROOT)),
            destination=str(archived_graphs),
            size_bytes=tree_size(local_graphs),
            status="planned" if not args.execute else "replaced_with_symlink",
            reason="47 local graph files hash-match /banach1/shay/CosMx_graphs; keep path via symlink",
        )
    )
    if args.execute:
        shutil.rmtree(local_graphs)
        local_graphs.symlink_to(archived_graphs, target_is_directory=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    parser.add_argument("--cosmx-graph-archive", default=str(DEFAULT_COSMX_GRAPH_ARCHIVE))
    parser.add_argument("--manifest", default=str(ROOT / "docs/external_top_models_repro/manifests/submission_cleanup_20260511.csv"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--skip-outputs", action="store_true")
    parser.add_argument("--skip-cosmx-graphs", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[ManifestRow] = []
    rows.append(
        ManifestRow(
            action="run",
            source=str(ROOT),
            destination=str(args.archive_root),
            size_bytes=0,
            status="execute" if args.execute else "dry_run",
            reason=f"created_at_utc={utc_now()}",
        )
    )
    if not args.skip_outputs:
        archive_outputs(args, rows)
    if not args.skip_cosmx_graphs:
        externalize_cosmx_graphs(args, rows)
    write_csv(Path(args.manifest), rows)
    for row in rows:
        print(
            f"{row.status:28s} {row.action:28s} {row.source} "
            f"{'-> ' + row.destination if row.destination else ''}"
        )
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
