#!/usr/bin/env python3
"""Inventory submission reference roots without copying derived artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_ROOTS = [
    Path("/banach1/joe/share"),
    Path("/banach1/joe/projects/SORBET"),
    Path("/banach1/joe/SORBET_raw"),
    Path("/banach1/joe/omics/IMC/reasoning"),
    Path("/banach1/joe/projects/tmp_spatial_omics_reimp"),
    Path("/banach1/joe/projects/tmp_spatial_omics_reimp_1"),
]

SORBET_REV_CANDIDATES = [
    Path("/home/shay/SORBET-rev"),
    Path("/banach1/joe/projects/SORBET-rev"),
    Path("/banach1/joe/SORBET-rev"),
    Path("/banach1/joe/share/SORBET-rev"),
]


def human_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num_bytes} B"


def fmt_mtime(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a"
    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def norm(path: Path) -> str:
    return str(path).lower()


def git_info(path: Path) -> str:
    if not (path / ".git").exists():
        return "not a git checkout"
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(path), "branch", "--show-current"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "git checkout, commit unavailable"
    return f"{branch or 'detached'} @ {commit}"


@dataclass
class Category:
    name: str
    predicate: Callable[[Path], bool]
    usability: str
    count: int = 0
    size: int = 0
    latest_mtime: float | None = None
    samples: list[str] = field(default_factory=list)

    def add(self, path: Path, stat: os.stat_result, max_samples: int) -> None:
        self.count += 1
        self.size += stat.st_size
        self.latest_mtime = stat.st_mtime if self.latest_mtime is None else max(self.latest_mtime, stat.st_mtime)
        if len(self.samples) < max_samples:
            self.samples.append(str(path))


def categories() -> list[Category]:
    def contains(path: Path, *needles: str) -> bool:
        text = norm(path)
        return any(needle.lower() in text for needle in needles)

    def all_contains(path: Path, *needles: str) -> bool:
        text = norm(path)
        return all(needle.lower() in text for needle in needles)

    def ext(path: Path, *suffixes: str) -> bool:
        return path.suffix.lower() in suffixes

    def output_candidate(path: Path) -> bool:
        text = norm(path)
        return "/.git/" not in text and path.suffix.lower() not in {".py", ".pyc"}

    return [
        Category(
            "IMC raw DCB/NDB CSV inputs",
            lambda p: ext(p, ".csv") and all_contains(p, "imc", "raw_data") and contains(p, "/dcb/", "/ndb/"),
            "Preferred input for regeneration",
        ),
        Category(
            "CODEX raw CSV inputs",
            lambda p: ext(p, ".csv") and all_contains(p, "codex", "raw_data"),
            "Preferred input for regeneration",
        ),
        Category(
            "CosMx raw/processed CSV inputs",
            lambda p: ext(p, ".csv") and contains(p, "cosmx") and contains(p, "raw_data", "processed_data"),
            "Preferred input for regeneration or provenance comparison",
        ),
        Category("IMC graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "imc"), "Reference comparison only"),
        Category("CODEX graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "codex"), "Reference comparison only"),
        Category("CosMx graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "cosmx"), "Reference comparison only"),
        Category(
            "Dataset subgraph masks",
            lambda p: contains(p, "subgraph_masks", "microenvironment") and ext(p, ".p", ".pkl", ".pickle"),
            "Reference comparison only unless regenerated here",
        ),
        Category(
            "Previous learning perf JSONs",
            lambda p: "/learning/" in norm(p) and "/perf/" in norm(p) and p.name.startswith("split_") and p.suffix == ".json",
            "Comparison/provenance only",
        ),
        Category(
            "Previous trained model checkpoints",
            lambda p: "/learning/" in norm(p) and (p.name.endswith("_model_statedict.pt") or p.name.endswith("_model_init.p")),
            "Do not commit; reference only",
        ),
        Category(
            "Manuscript figure image assets",
            lambda p: ext(p, ".png", ".pdf", ".svg", ".tif", ".tiff")
            and contains(
                p,
                "fig.",
                "sfig",
                "overview",
                "tissue_prioritization",
                "marker_prioritization",
                "additional_datasets",
            ),
            "Use only with provenance validation",
        ),
        Category(
            "Embedding / CNE / SE assets",
            lambda p: output_candidate(p) and contains(p, "embedding", "cne", "cell_niche", "subgraph_embedding"),
            "Candidate downstream inputs; regenerate when feasible",
        ),
        Category("IDWS / CPS assets", lambda p: output_candidate(p) and contains(p, "idws", "cps"), "Candidate downstream inputs"),
        Category("Sparse CCA assets", lambda p: output_candidate(p) and contains(p, "cca", "scca"), "Candidate downstream inputs"),
        Category("TCN assets", lambda p: output_candidate(p) and contains(p, "tcn"), "Candidate downstream inputs"),
        Category("T-cell analysis assets", lambda p: output_candidate(p) and contains(p, "tcell", "t-cell", "t_cell"), "Candidate downstream inputs"),
        Category("Mislabeling / PCA assets", lambda p: output_candidate(p) and contains(p, "mislabel", "pca"), "Candidate downstream inputs"),
        Category(
            "Downstream analysis scripts",
            lambda p: p.suffix == ".py"
            and contains(p, "embedding", "idws", "cps", "cca", "tcn", "tcell", "t-cell", "t_cell", "mislabel", "pca"),
            "Useful lineage; current repo scripts remain preferred",
        ),
    ]


def iter_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in {".cache", "__pycache__", ".git", ".ipynb_checkpoints", "node_modules"}
        ]
        for filename in filenames:
            yield Path(dirpath) / filename


def summarize_root(path: Path) -> tuple[int, int, float | None]:
    count = 0
    size = 0
    latest: float | None = None
    if not path.exists():
        return count, size, latest
    for file_path in iter_files(path):
        try:
            stat = file_path.stat()
        except OSError:
            continue
        count += 1
        size += stat.st_size
        latest = stat.st_mtime if latest is None else max(latest, stat.st_mtime)
    return count, size, latest


def build_doc(repo_root: Path, roots: list[Path], max_samples: int) -> str:
    cats = categories()
    existing_roots = [root for root in roots if root.exists()]
    for root in existing_roots:
        for file_path in iter_files(root):
            try:
                stat = file_path.stat()
            except OSError:
                continue
            for category in cats:
                if category.predicate(file_path):
                    category.add(file_path, stat, max_samples)

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d UTC")
    lines = [
        "# Shared Storage Asset Inventory",
        "",
        f"Generated: {now}",
        "",
        "This inventory records metadata only. No reference artifacts were copied into this repo.",
        "",
        "## Regeneration-First Interpretation",
        "",
        "- Raw data under `/banach1/joe` are preferred inputs for regeneration.",
        "- The current `/home/shay/SORBET` codebase is the preferred generation source.",
        "- Historical SORBET, SORBET-rev, and shared outputs are reference/provenance sources, not artifact authorities.",
        "- Existing derived graphs, masks, embeddings, and figures may be used to compare counts, shapes, checksums, and expected metrics, but should not be promoted as regenerated submission artifacts unless regeneration is blocked and the exception is documented.",
        "- Masks must be regenerated from the same graph set and dataset-specific marker policy used by the model pipeline.",
        "",
        "## Reference Roots",
        "",
        "| Path | Exists | Git status | File count | Size | Latest mtime | Role |",
        "|---|---|---|---:|---:|---|---|",
    ]
    root_roles = {
        str(repo_root): "current codebase and source-of-truth docs",
        "/banach1/joe/share": "previous shared outputs/context",
        "/banach1/joe/projects/SORBET": "historical raw data and derived artifact reference",
        "/banach1/joe/SORBET_raw": "raw data reference",
        "/banach1/joe/omics/IMC/reasoning": "downstream IMC reasoning asset reference",
        "/banach1/joe/projects/tmp_spatial_omics_reimp": "historical downstream code reference",
        "/banach1/joe/projects/tmp_spatial_omics_reimp_1": "historical downstream code/run-script reference",
    }
    for root in [repo_root] + roots:
        exists = root.exists()
        if root == repo_root:
            count, size, latest = 0, 0, None
        else:
            count, size, latest = summarize_root(root)
        lines.append(
            f"| `{root}` | {'yes' if exists else 'no'} | {git_info(root) if exists else 'n/a'} | "
            f"{count} | {human_size(size)} | {fmt_mtime(latest)} | {root_roles.get(str(root), 'reference')} |"
        )

    lines.extend(
        [
            "",
            "## SORBET-rev Search",
            "",
            "| Candidate path | Status |",
            "|---|---|",
        ]
    )
    found_rev = False
    for candidate in SORBET_REV_CANDIDATES:
        exists = candidate.exists()
        found_rev = found_rev or exists
        lines.append(f"| `{candidate}` | {'found: ' + git_info(candidate) if exists else 'not found'} |")
    if not found_rev:
        lines.append("")
        lines.append("No local SORBET-rev checkout was found in the configured candidate paths. Locate or clone it before manuscript edits are finalized.")

    lines.extend(
        [
            "",
            "## Asset Categories",
            "",
            "| Category | File count | Size | Latest mtime | Use policy |",
            "|---|---:|---:|---|---|",
        ]
    )
    for category in cats:
        policy = category.usability if category.count else "Absent in scanned reference roots"
        lines.append(
            f"| {category.name} | {category.count} | {human_size(category.size)} | "
            f"{fmt_mtime(category.latest_mtime)} | {policy} |"
        )

    lines.extend(["", "## Representative Paths", ""])
    for category in cats:
        lines.append(f"### {category.name}")
        if category.samples:
            for sample in category.samples:
                lines.append(f"- `{sample}`")
        else:
            lines.append("- None found")
        lines.append("")

    lines.extend(
        [
            "## Submission Interpretation",
            "",
            "- IMC and CODEX raw inputs are present under `/banach1/joe/projects/SORBET/data` and/or `/banach1/joe/SORBET_raw/data`.",
            "- IMC and CODEX historical graph/mask artifacts are present under `/banach1/joe/projects/SORBET/data`, but they should be used as reference comparisons after regeneration from raw data.",
            "- CosMx historical raw/processed inputs, graphs, and masks are present under `/banach1/joe/projects/SORBET/data/CosMx`; the official source-of-truth benchmark remains `outputs/model_search_10x5_docker`.",
            "- `/banach1/joe/omics/IMC/reasoning` contains candidate downstream IMC embeddings/plots; use them for provenance comparison or inherited-context labeling only unless regenerated.",
            "- New regenerated artifacts should be written outside this repo. The active writable staging root for this pass is `/banach1/shay/submission_ready_20260428/`, with committed small manifests and checksums.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--root", action="append", default=None, type=Path, help="Reference root to scan; repeatable.")
    parser.add_argument("--write-doc", type=Path)
    parser.add_argument("--max-samples", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    roots = args.root if args.root is not None else DEFAULT_ROOTS
    doc = build_doc(Path(args.repo_root).resolve(), roots, args.max_samples)
    if args.write_doc:
        args.write_doc.write_text(doc)
        print(f"Wrote {args.write_doc}")
    else:
        print(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
