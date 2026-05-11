#!/usr/bin/env python3
"""Fail-fast audit that CosMx submission graphs come from this repo's graph root.

Raw CosMx inputs may live on shared storage, but generated graph artifacts for
the source-of-truth submission run must resolve to:

    /home/shay/SORBET/data/CosMx/graphs

The historical Joe project graph directory is allowed only as an explicit
reference/comparison path in audit code and documentation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = DEFAULT_REPO_ROOT / "outputs/model_search_10x5_docker"
DEFAULT_INVENTORY = DEFAULT_OUTPUT_ROOT / "reproduction_bundle/provenance/input_file_inventory.csv"
DEFAULT_DATASET_SUMMARY = DEFAULT_OUTPUT_ROOT / "reproduction_bundle/provenance/dataset_summary.json"
DEFAULT_COMMAND_AUDIT = DEFAULT_OUTPUT_ROOT / "reproduction_bundle/provenance/final_command_audit.json"
DEFAULT_LOCAL_GRAPHS = DEFAULT_REPO_ROOT / "data/CosMx/graphs"
DEFAULT_JOE_GRAPHS = Path("/banach1/joe/projects/SORBET/data/CosMx/graphs")
DEFAULT_REPORT = DEFAULT_REPO_ROOT / "docs/COSMX_GRAPH_SOURCE_AUDIT.md"
DEFAULT_JSON = DEFAULT_REPO_ROOT / "docs/external_top_models_repro/manifests/cosmx_graph_source_audit.json"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def resolve_path(value: str, repo_root: Path) -> Path:
    if value.startswith("/workspace/"):
        return (repo_root / value.removeprefix("/workspace/")).resolve(strict=False)
    if value == "/workspace":
        return repo_root.resolve(strict=False)
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.resolve(strict=False)


def is_under(path: Path, root: Path) -> bool:
    path = path.resolve(strict=False)
    root = root.resolve(strict=False)
    return path == root or root in path.parents


def command_arg(command: str, arg: str) -> str:
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    for index, part in enumerate(parts):
        if part == arg and index + 1 < len(parts):
            return parts[index + 1]
        if part.startswith(f"{arg}="):
            return part.split("=", 1)[1]
    return ""


def add_check(checks: list[Check], name: str, passed: bool, detail: str) -> None:
    checks.append(Check(name=name, status="PASS" if passed else "FAIL", detail=detail))


def add_warn(checks: list[Check], name: str, detail: str) -> None:
    checks.append(Check(name=name, status="WARN", detail=detail))


def graph_rows(inventory_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in inventory_rows if row.get("kind") == "graph_h5py"]


def audit_runtime_source_files(repo_root: Path, joe_graphs: Path) -> tuple[bool, list[str]]:
    """Search runtime code for accidental hardcoded Joe graph-root usage."""
    searched_roots = [repo_root / "SORBET", repo_root / "scripts"]
    searched_files = [repo_root / "Makefile"]
    suffixes = {".py", ".sh", ".R", ".r"}
    allowed_reference_files = {
        repo_root / "scripts/audit/fixed_mask_graph_alignment_audit.py",
        repo_root / "scripts/audit/cosmx_graph_generation_pipeline_audit.py",
        Path(__file__).resolve(),
    }
    hits: list[str] = []
    needle = str(joe_graphs)

    for root in searched_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in suffixes:
                searched_files.append(path)

    for path in sorted(set(searched_files)):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if needle not in text:
            continue
        if path.resolve(strict=False) in {p.resolve(strict=False) for p in allowed_reference_files}:
            continue
        rel = path.relative_to(repo_root) if is_under(path, repo_root) else path
        for lineno, line in enumerate(text.splitlines(), start=1):
            if needle in line:
                hits.append(f"{rel}:{lineno}: {line.strip()}")

    return len(hits) == 0, hits


def audit_commands(command_audit: Path, repo_root: Path, local_graphs: Path, joe_graphs: Path) -> tuple[bool, list[dict[str, str]]]:
    data = read_json(command_audit)
    command_rows: list[dict[str, str]] = []
    ok = True
    for record in data.get("commands", []):
        command = record.get("command", "")
        raw_graphs_dir = command_arg(command, "--graphs_dir")
        if not raw_graphs_dir:
            continue
        resolved = resolve_path(raw_graphs_dir, repo_root)
        uses_local = resolved == local_graphs.resolve(strict=False)
        uses_joe = is_under(resolved, joe_graphs)
        if not uses_local or uses_joe:
            ok = False
        command_rows.append(
            {
                "repeat": str(record.get("repeat", "")),
                "output_dirname": command_arg(command, "--output_dirname"),
                "raw_graphs_dir": raw_graphs_dir,
                "resolved_graphs_dir": str(resolved),
                "uses_local_graphs": str(uses_local),
                "uses_joe_graphs": str(uses_joe),
            }
        )
    return ok, command_rows


def write_report(
    path: Path,
    *,
    checks: list[Check],
    repo_root: Path,
    local_graphs: Path,
    joe_graphs: Path,
    inventory_graph_count: int,
    local_hash_matches: int,
    joe_hash_matches: int | None,
    command_rows: list[dict[str, str]],
    generated_at: str,
) -> None:
    failures = [check for check in checks if check.status == "FAIL"]
    status = "PASS" if not failures else "FAIL"
    joe_detail = "not checked"
    if joe_hash_matches is not None:
        joe_detail = f"{joe_hash_matches}/{inventory_graph_count} graph SHA256s match the source-of-truth inventory"

    lines = [
        "# CosMx Graph Source Audit",
        "",
        f"Generated: {generated_at}",
        f"Result: **{status}**",
        "",
        "## Policy",
        "",
        "- Raw CosMx inputs may be read from shared storage.",
        f"- Generated CosMx graph artifacts for this repo must resolve to `{local_graphs}`.",
        f"- `{joe_graphs}` is a historical reference graph root only; it must not be used as the submission graph input.",
        "",
        "## Summary",
        "",
        f"- Repo root: `{repo_root}`",
        f"- Source-of-truth graph root: `{local_graphs}`",
        f"- Historical Joe graph root: `{joe_graphs}`",
        f"- Inventory graph rows: `{inventory_graph_count}`",
        f"- Local graph checksum matches: `{local_hash_matches}/{inventory_graph_count}`",
        f"- Historical Joe graph checksum overlap: `{joe_detail}`",
        f"- Audited final command graph-dir entries: `{len(command_rows)}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for check in checks:
        detail = check.detail.replace("|", "\\|")
        lines.append(f"| {check.name} | {check.status} | {detail} |")

    lines.extend(
        [
            "",
            "## Final Command Graph Roots",
            "",
            "| Model | Repeat | Raw `--graphs_dir` | Resolved Path | Local | Joe |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in command_rows:
        lines.append(
            "| {output_dirname} | {repeat} | `{raw_graphs_dir}` | `{resolved_graphs_dir}` | {uses_local_graphs} | {uses_joe_graphs} |".format(
                **row
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--dataset-summary", type=Path, default=DEFAULT_DATASET_SUMMARY)
    parser.add_argument("--command-audit", type=Path, default=DEFAULT_COMMAND_AUDIT)
    parser.add_argument("--local-graphs", type=Path, default=DEFAULT_LOCAL_GRAPHS)
    parser.add_argument("--joe-graphs", type=Path, default=DEFAULT_JOE_GRAPHS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--skip-joe-hashes", action="store_true", help="Do not hash historical Joe graph files.")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve(strict=False)
    local_graphs = args.local_graphs.resolve(strict=False)
    joe_graphs = args.joe_graphs.resolve(strict=False)
    generated_at = datetime.now(tz=timezone.utc).isoformat()
    checks: list[Check] = []

    raw_script = repo_root / "scripts/0_preprocess_cosmx_raw_to_graphs.py"
    raw_text = raw_script.read_text(errors="ignore") if raw_script.exists() else ""
    raw_default_ok = 'parser.add_argument("--output_data_dir", default="data/CosMx/graphs"' in raw_text
    add_check(
        checks,
        "raw_preprocess_default_output",
        raw_script.exists() and raw_default_ok,
        "`0_preprocess_cosmx_raw_to_graphs.py` defaults `--output_data_dir` to `data/CosMx/graphs`.",
    )

    pipeline_script = repo_root / "scripts/run_full_pipeline_from_raw.sh"
    pipeline_text = pipeline_script.read_text(errors="ignore") if pipeline_script.exists() else ""
    pipeline_local_ok = 'GRAPHS_DIR="$(pwd)/data/CosMx/graphs"' in pipeline_text and '--output_data_dir "$GRAPHS_DIR"' in pipeline_text
    pipeline_no_joe = str(joe_graphs) not in pipeline_text
    add_check(
        checks,
        "raw_pipeline_writes_local_graph_root",
        pipeline_script.exists() and pipeline_local_ok and pipeline_no_joe,
        "`run_full_pipeline_from_raw.sh` writes regenerated graphs to `$(pwd)/data/CosMx/graphs` and passes that path into training.",
    )

    runtime_ok, runtime_hits = audit_runtime_source_files(repo_root, joe_graphs)
    add_check(
        checks,
        "runtime_code_has_no_joe_graph_root",
        runtime_ok,
        "No non-audit runtime code hardcodes the historical Joe CosMx graph root."
        if runtime_ok
        else "; ".join(runtime_hits[:5]),
    )

    inventory_rows = read_csv(args.inventory)
    graphs = graph_rows(inventory_rows)
    add_check(
        checks,
        "inventory_has_47_graphs",
        len(graphs) == 47,
        f"Source-of-truth input inventory contains {len(graphs)} graph_h5py rows.",
    )

    inventory_paths: list[Path] = []
    for row in graphs:
        inventory_paths.append(resolve_path(row["path"], repo_root))
    inventory_under_local = all(is_under(path, local_graphs) for path in inventory_paths)
    inventory_under_joe = any(is_under(path, joe_graphs) for path in inventory_paths)
    add_check(
        checks,
        "inventory_paths_are_local",
        inventory_under_local and not inventory_under_joe,
        "All source-of-truth graph inventory paths resolve under the repo-local graph root.",
    )

    local_files = sorted(local_graphs.glob("*.h5py"))
    add_check(
        checks,
        "local_graph_file_count",
        len(local_files) == 47,
        f"Repo-local graph root contains {len(local_files)} `.h5py` files.",
    )

    local_hash_matches = 0
    local_mismatches: list[str] = []
    for row in graphs:
        path = local_graphs / Path(row["path"]).name
        expected = row.get("sha256", "")
        if not path.exists():
            local_mismatches.append(f"{path.name}: missing")
            continue
        observed = sha256_file(path)
        if observed == expected:
            local_hash_matches += 1
        else:
            local_mismatches.append(f"{path.name}: expected {expected}, observed {observed}")
    add_check(
        checks,
        "local_graph_hashes_match_inventory",
        local_hash_matches == len(graphs),
        f"{local_hash_matches}/{len(graphs)} repo-local graph SHA256s match the source-of-truth inventory."
        if not local_mismatches
        else "; ".join(local_mismatches[:5]),
    )

    dataset_summary = read_json(args.dataset_summary)
    summary_graphs_dir = resolve_path(str(dataset_summary.get("graphs_dir", "")), repo_root)
    add_check(
        checks,
        "dataset_summary_uses_local_graphs",
        summary_graphs_dir == local_graphs and not is_under(summary_graphs_dir, joe_graphs),
        f"`dataset_summary.json` graphs_dir resolves to `{summary_graphs_dir}`.",
    )

    command_ok, command_rows = audit_commands(args.command_audit, repo_root, local_graphs, joe_graphs)
    add_check(
        checks,
        "final_commands_use_local_graphs",
        command_ok and len(command_rows) == 30,
        f"{len(command_rows)} final command graph-dir entries resolve to `{local_graphs}`.",
    )

    joe_hash_matches: int | None = None
    if args.skip_joe_hashes:
        add_warn(checks, "historical_joe_hash_overlap", "Skipped hashing historical Joe graph files.")
    elif joe_graphs.exists():
        joe_hash_matches = 0
        for row in graphs:
            path = joe_graphs / Path(row["path"]).name
            if path.exists() and sha256_file(path) == row.get("sha256", ""):
                joe_hash_matches += 1
        add_check(
            checks,
            "historical_joe_graphs_not_source_of_truth",
            joe_hash_matches == 0,
            f"{joe_hash_matches}/{len(graphs)} historical Joe graph SHA256s match the source-of-truth inventory.",
        )
    else:
        add_warn(checks, "historical_joe_graphs_not_source_of_truth", f"Historical Joe graph root does not exist: `{joe_graphs}`.")

    write_report(
        args.report,
        checks=checks,
        repo_root=repo_root,
        local_graphs=local_graphs,
        joe_graphs=joe_graphs,
        inventory_graph_count=len(graphs),
        local_hash_matches=local_hash_matches,
        joe_hash_matches=joe_hash_matches,
        command_rows=command_rows,
        generated_at=generated_at,
    )

    json_payload = {
        "generated_at": generated_at,
        "status": "PASS" if not any(check.status == "FAIL" for check in checks) else "FAIL",
        "repo_root": str(repo_root),
        "local_graphs": str(local_graphs),
        "historical_joe_graphs": str(joe_graphs),
        "inventory_graph_count": len(graphs),
        "local_hash_matches": local_hash_matches,
        "historical_joe_hash_matches": joe_hash_matches,
        "command_graph_dir_entries": command_rows,
        "checks": [check.__dict__ for check in checks],
        "report": str(args.report),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(json_payload, indent=2, sort_keys=True) + "\n")

    failures = [check for check in checks if check.status == "FAIL"]
    if failures:
        for failure in failures:
            print(f"FAIL {failure.name}: {failure.detail}", file=sys.stderr)
        print(f"CosMx graph source audit failed. See {args.report}", file=sys.stderr)
        return 1

    print(f"CosMx graph source audit passed. See {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
