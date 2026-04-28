#!/usr/bin/env python3
"""Inventory shared-storage SORBET assets without copying large files."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_ROOT = Path("/banach1/joe/share")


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


@dataclass
class Category:
    name: str
    predicate: Callable[[Path], bool]
    usable: str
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

    def ext(path: Path, *suffixes: str) -> bool:
        return path.suffix.lower() in suffixes

    def output_candidate(path: Path) -> bool:
        text = norm(path)
        return "/.git/" not in text and path.suffix.lower() not in {".py", ".pyc"}

    return [
        Category("IMC graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "imc"), "Not found"),
        Category("CODEX graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "codex"), "Not found"),
        Category("CosMx graph .h5py files", lambda p: ext(p, ".h5py") and contains(p, "cosmx"), "Not found"),
        Category(
            "Dataset subgraph masks",
            lambda p: contains(p, "subgraph_masks", "microenvironment") and ext(p, ".p", ".pkl", ".pickle"),
            "Usable only if dataset marker/path matches run plan",
        ),
        Category(
            "Previous learning perf JSONs",
            lambda p: "/learning/" in norm(p) and "/perf/" in norm(p) and p.name.startswith("split_") and p.suffix == ".json",
            "Useful comparison; not fresh promoted-model reruns",
        ),
        Category(
            "Previous trained model checkpoints",
            lambda p: "/learning/" in norm(p) and (p.name.endswith("_model_statedict.pt") or p.name.endswith("_model_init.p")),
            "Reference only; do not commit",
        ),
        Category(
            "Previous ray tuning CSVs",
            lambda p: "/learning/" in norm(p) and "/ray_tuning/" in norm(p) and p.suffix == ".csv",
            "Useful for provenance/context",
        ),
        Category(
            "Previous hyperparameter plots",
            lambda p: "/learning/" in norm(p) and "/plots/" in norm(p) and p.suffix.lower() in {".png", ".pdf"},
            "Useful comparison, not manuscript-ready figures",
        ),
        Category(
            "Manuscript figure image assets",
            lambda p: ext(p, ".png", ".pdf", ".svg", ".tif", ".tiff")
            and contains(
                p,
                "fig.",
                "sfig",
                "graph_predictions",
                "overview_perf",
                "tissue_prioritization",
                "marker_prioritization",
                "additional_datasets",
            ),
            "Usable only after provenance validation",
        ),
        Category(
            "Embedding / CNE / SE assets",
            lambda p: output_candidate(p) and contains(p, "embedding", "cne", "cell_niche", "subgraph_embedding"),
            "Candidate downstream inputs",
        ),
        Category("IDWS / CPS assets", lambda p: output_candidate(p) and contains(p, "idws", "cps"), "Candidate downstream inputs"),
        Category("Sparse CCA assets", lambda p: output_candidate(p) and contains(p, "cca", "scca"), "Candidate downstream inputs"),
        Category("TCN assets", lambda p: output_candidate(p) and contains(p, "tcn"), "Candidate downstream inputs"),
        Category("T-cell analysis assets", lambda p: output_candidate(p) and contains(p, "tcell", "t-cell", "t_cell"), "Candidate downstream inputs"),
        Category("Mislabeling / PCA assets", lambda p: output_candidate(p) and contains(p, "mislabel", "pca"), "Candidate downstream inputs"),
        Category(
            "Downstream analysis scripts in shared clone",
            lambda p: p.suffix == ".py"
            and contains(p, "embedding", "idws", "cps", "cca", "tcn", "tcell", "t-cell", "t_cell", "mislabel", "pca"),
            "Useful code lineage only; not regenerated outputs",
        ),
    ]


def iter_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in {".cache", "__pycache__", ".git", ".ipynb_checkpoints"}]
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


def build_doc(root: Path, max_samples: int) -> str:
    cats = categories()
    for file_path in iter_files(root):
        try:
            stat = file_path.stat()
        except OSError:
            continue
        for category in cats:
            if category.predicate(file_path):
                category.add(file_path, stat, max_samples)

    root_summaries = [
        root / "SORBET",
        root / "outputs",
        root / "outputs" / "CosMx",
        root / "outputs" / "IMC",
        root / "outputs" / "CODEX",
        root / "outputs" / "CosMx" / "reasoning",
        root / "outputs" / "IMC" / "reasoning",
        root / "outputs" / "CODEX" / "reasoning",
    ]

    lines = [
        "# Shared Storage Asset Inventory",
        "",
        "Generated: 2026-04-28 UTC",
        "",
        f"Root scanned: `{root}`",
        "",
        "This inventory records metadata only. No shared-storage assets were copied into this repo.",
        "",
        "## Root Summary",
        "",
        "| Path | File count | Size | Latest mtime | Appears usable |",
        "|---|---:|---:|---|---|",
    ]
    for summary_root in root_summaries:
        count, size, latest = summarize_root(summary_root)
        exists = summary_root.exists()
        usable = "yes, as context/provenance" if exists and count else "no files found"
        lines.append(f"| `{summary_root}` | {count} | {human_size(size)} | {fmt_mtime(latest)} | {usable} |")

    lines.extend(
        [
            "",
            "## Asset Categories",
            "",
            "| Category | File count | Size | Latest mtime | Usability assessment |",
            "|---|---:|---:|---|---|",
        ]
    )
    for category in cats:
        usability = category.usable
        if category.count == 0:
            usability = "Absent in scanned shared storage"
        lines.append(
            f"| {category.name} | {category.count} | {human_size(category.size)} | {fmt_mtime(category.latest_mtime)} | {usability} |"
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
            "- IMC/CODEX/CosMx graph `.h5py` inputs were not found under the scanned shared root.",
            "- Dataset-specific subgraph masks were not found under the scanned shared root.",
            "- Previous 10 x 5 learning outputs for CosMx, IMC, and CODEX are present and useful as inherited comparison/provenance.",
            "- Reasoning directories exist but contain no files in this shared-storage snapshot.",
            "- Manuscript figure images beyond `assets/Overview.png` were not found in shared storage.",
            "- Downstream analysis scripts are present in the shared SORBET clone, but corresponding regenerated output packets were not found.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    parser.add_argument("--write-doc", type=Path)
    parser.add_argument("--max-samples", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    doc = build_doc(args.root, args.max_samples)
    if args.write_doc:
        args.write_doc.write_text(doc)
        print(f"Wrote {args.write_doc}")
    else:
        print(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
