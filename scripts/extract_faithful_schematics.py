#!/usr/bin/env python3
"""Reproducibly extract the reused schematic crops for the faithful figures.

The faithful main figures (Fig. 1, 3, 4, 5) reuse the hand-designed,
publication-quality schematic illustrations from the original manuscript
figures (SORBET_writeup commit ``a9c58c8``). Rather than redrawing these
mechanism diagrams, we crop them at fixed fractional bounding boxes and reuse
them as panel art. This script documents and regenerates those crops so the
provenance of every file in ``assets/faithful_schematics/`` is explicit.

Source figures
--------------
The original full-resolution manuscript figures are vendored under
``assets/manuscript_source_figures/`` (copied from SORBET_writeup commit
``a9c58c8``, ``Wrteup/images/``). Each crop is a fractional box ``(x0, x1,
y0, y1)`` of one of those figures, optionally white-masked to remove a baked-in
panel letter, then white-trimmed with a small padding.

The committed crops in ``assets/faithful_schematics/`` are the canonical,
review-approved assets. Re-running this script overwrites them only with
``--force`` (a regenerated crop can differ by a few pixels of trim margin
depending on source resolution).

Usage
-----
    python scripts/extract_faithful_schematics.py            # dry-run / preview
    python scripts/extract_faithful_schematics.py --force    # rewrite assets
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "assets/manuscript_source_figures"
DEFAULT_OUTPUT = REPO_ROOT / "assets/faithful_schematics"

# name -> (source figure stem, x0, x1, y0, y1, white_mask or None)
# white_mask = (mx0, mx1, my0, my1) fractional box (of the CROP) painted white
# to remove a baked-in panel letter before trimming.
CROPS = {
    "fig1_a_workflow": ("fig.1.overview_perf", 0.00, 1.00, 0.000, 0.186, None),
    "fig1_b_subgraph": ("fig.1.overview_perf", 0.00, 0.27, 0.198, 0.470, None),
    "fig1_c_architecture": ("fig.1.overview_perf", 0.27, 1.00, 0.198, 0.470, None),
    "fig3_a_idws": ("fig.3.tissue_prioritization", 0.00, 1.00, 0.000, 0.306, None),
    "fig3_g_tcell": ("fig.3.tissue_prioritization", 0.65, 1.00, 0.556, 0.645, (0.0, 0.07, 0.0, 0.30)),
    "fig4_a_tcn": ("fig.4.tcn_analysis", 0.00, 0.485, 0.000, 0.216, None),
    "fig4_b_cascade": ("fig.4.tcn_analysis", 0.485, 1.00, 0.000, 0.216, None),
    "fig5_a_scca": ("fig.5.marker_prioritization", 0.00, 1.00, 0.000, 0.198, None),
}


def white_trim(img: Image.Image, thr: int = 247, pad: int = 16) -> Image.Image:
    arr = np.asarray(img.convert("RGB"))
    mask = np.any(arr < thr, axis=2)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    left = max(int(xs.min()) - pad, 0)
    right = min(int(xs.max()) + pad, img.width)
    top = max(int(ys.min()) - pad, 0)
    bottom = min(int(ys.max()) + pad, img.height)
    return img.crop((left, top, right, bottom))


def extract_one(source_dir: Path, name: str, spec, output_dir: Path, force: bool) -> None:
    stem, x0, x1, y0, y1, mask = spec
    src = source_dir / f"{stem}.png"
    if not src.is_file():
        print(f"  SKIP {name}: source missing ({src})")
        return
    img = Image.open(src).convert("RGB")
    w, h = img.size
    crop = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    if mask is not None:
        cw, ch = crop.size
        mx0, mx1, my0, my1 = mask
        box = (int(mx0 * cw), int(my0 * ch), int(mx1 * cw), int(my1 * ch))
        white = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
        crop.paste(white, box[:2])
    crop = white_trim(crop)
    out = output_dir / f"{name}.png"
    if out.exists() and not force:
        print(f"  KEEP {name}: would write {crop.size}, existing asset preserved (use --force)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out)
    print(f"  WROTE {name}.png {crop.size}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite existing committed crops")
    args = parser.parse_args()

    print(f"source: {args.source_dir}")
    print(f"output: {args.output_dir}")
    for name, spec in CROPS.items():
        extract_one(args.source_dir, name, spec, args.output_dir, args.force)


if __name__ == "__main__":
    main()
