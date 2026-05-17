#!/usr/bin/env python3
"""Assemble a manuscript-facing T-cell association panel from generated heatmaps."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_COSMX_ROOT = DEFAULT_STAGE_ROOT / "downstream_runs/tcell_activation_model_faithful_cps_20260516_001"
DEFAULT_OTHER_ROOT = DEFAULT_STAGE_ROOT / "downstream_runs/tcell_style_biology_imc_codex_20260517_002"
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "paper_figures/tcell_style_biology_20260517_002"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, artifacts: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for artifact in sorted(artifacts):
        if artifact.exists():
            rows.append(
                {
                    "path": str(artifact),
                    "relative_name": artifact.name,
                    "size_bytes": artifact.stat().st_size,
                    "sha256": sha256_file(artifact),
                }
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "relative_name", "sha256", "size_bytes"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel_sources(cosmx_root: Path, other_root: Path) -> list[tuple[str, Path]]:
    return [
        ("CosMx CD8", cosmx_root / "figures/CD8_all_mhc_cps_heatmap.png"),
        ("CosMx CD4", cosmx_root / "figures/CD4_all_mhc_cps_heatmap.png"),
        ("IMC CD8", other_root / "imc/figures/imc_CD8_all_tcell_style_heatmap.png"),
        ("IMC CD4", other_root / "imc/figures/imc_CD4_all_tcell_style_heatmap.png"),
        ("CODEX CD8", other_root / "codex/figures/codex_CD8_all_tcell_style_heatmap.png"),
        ("CODEX CD4", other_root / "codex/figures/codex_CD4_all_tcell_style_heatmap.png"),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosmx-root", type=Path, default=DEFAULT_COSMX_ROOT)
    parser.add_argument("--other-root", type=Path, default=DEFAULT_OTHER_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--write-manifest", type=Path)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sources = panel_sources(args.cosmx_root, args.other_root)
    print(f"Output root: {args.output_root}")
    for label, path in sources:
        print(f"{label}: {path}")
    if args.dry_run:
        return 0
    missing = [path for _, path in sources if not path.exists()]
    if missing and not args.allow_missing:
        raise SystemExit("Missing panel sources:\n" + "\n".join(str(path) for path in missing))
    args.output_root.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    for ax, (label, path) in zip(axes.ravel(), sources):
        ax.axis("off")
        ax.set_title(label, fontsize=14, loc="left")
        if path.exists():
            ax.imshow(mpimg.imread(path))
        else:
            ax.text(0.5, 0.5, "Missing", ha="center", va="center", fontsize=18)
    fig.suptitle("Model-faithful CPS T-cell / immune-marker association panels", fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    png = args.output_root / "tcell_style_biology_panel.png"
    svg = args.output_root / "tcell_style_biology_panel.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    manifest = args.write_manifest or (args.output_root / "artifact_manifest.csv")
    write_manifest(manifest, [png, svg, *[path for _, path in sources if path.exists()]])
    print(f"Wrote {png}")
    print(f"Wrote {svg}")
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
