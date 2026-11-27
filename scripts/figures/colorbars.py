"""Stand-alone colorbars for the figures, one file per colorbar and orientation, with the tick labels
as text in the SVG (svg.fonttype none) and PDF (Type 42), so they can be edited and restyled.

The colorbars (name: colormap, range, label; the scripts that use them), from the shared style (_style.py):
    probability     LABEL_CMAP 0 - 1     Probability: the subgraph and graph predictions (overview, 1_7 maps)
    idws            LABEL_CMAP -1 - 1    IDWS score (3_1 idws_umap_sweep, 3_2 --value score; both centre it on the anchors' base rate)
    idws_z          LABEL_CMAP -3 - 3    IDWS z, the score against its null (3_1 idws_z_umap_*, 3_2 default, 4_4 exemplars; clipped at +-3)
    label_delta     LABEL_CMAP -1 - 1    Cliff's delta, label 1 vs label 0 (4_2)
    moderated_t     LABEL_CMAP -4 - 4    Moderated t, label 1 vs label 0 (4_3 niche marker heatmap; its range is the data's max |t|:
                                         CosMx 7.21, IMC 3.80, CODEX 7.08, so to match a figure use --spec with that limit)
    nes_label       LABEL_CMAP -2.5 - 2.5   NES of a ranking by a label statistic (4_3 niche gene-set dot plots; clipped at +-2.5)
    readout_weight  SIGNED_CMAP -1.2 - 1.2   log2 weight / uniform (1_7 maps; their limit is the data's 99th percentile)
    nes             SIGNED_CMAP -2.5 - 2.5  NES of an sCCA component's ranking (5_4 dot plots; clipped at +-2.5)
    signed          SIGNED_CMAP -1 - 1   Signed value without a label direction (sCCA variates, loadings, 5_7 carried-by);
                                         the 3_1 relative IDWS heatmap uses label_delta
    sequential      SEQ_CMAP 0 - 1       Fraction (4_1 state fractions, Jaccard)
The label-tied ones (LABEL_CMAP) carry the label names at their ends (label 1 at the high end in red, label 0 at the low end
in blue; --no_ends to leave them out). More with --spec, the others with --only. Ranges that depend on the data (moderated t at
a figure's own limit, enrichment scores, the readout weight limit) go in by --spec with the figure's limits.

Outputs (--out_dir, default outputs/report/colorbars/): <name>_vertical.{svg,pdf,png} and <name>_horizontal.{svg,pdf,png}.

Usage (from the repository root):
    python3 scripts/figures/colorbars.py [--only probability idws] [--label_names Non-responder Responder]
        [--spec "moderated_t|label|-4|4|Moderated t|-4,0,4"] [--length 1.6] [--thickness 0.12] [--fontsize 7]
    --spec  name|colormap (label, signed, sequential or a matplotlib name)|vmin|vmax|label[|ticks, comma-separated][|ends]
"""
import os, sys, argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # scripts/ (this file is in scripts/figures/)
sys.path.insert(0, HERE)
from _style import LABEL_CMAP, SIGNED_CMAP, SEQ_CMAP, COLOR, label_names

plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})
CMAPS = {"label": LABEL_CMAP, "signed": SIGNED_CMAP, "sequential": SEQ_CMAP}
# name: (colormap, vmin, vmax, label, ticks, label names at the ends)
DEFAULT = {
    "probability": ("label", 0, 1, "Probability", [0, 0.5, 1], True),
    "idws": ("label", -1, 1, "CPS", [-1, 0, 1], True),
    "idws_z": ("label", -3, 3, "CPS z", [-3, 0, 3], True),
    "label_delta": ("label", -1, 1, "Cliff's delta", [-1, 0, 1], True),
    "moderated_t": ("label", -4, 4, "Moderated t", [-4, 0, 4], True),
    "nes_label": ("label", -2.5, 2.5, "NES", [-2.5, 0, 2.5], True),
    "nes": ("signed", -2.5, 2.5, "NES", [-2.5, 0, 2.5], False),
    "readout_weight": ("signed", -1.2, 1.2, "log2 weight / uniform", [-1, 0, 1], False),
    "signed": ("signed", -1, 1, "Signed value", [-1, 0, 1], False),
    "sequential": ("sequential", 0, 1, "Fraction", [0, 0.5, 1], False),
}

def parse_spec(s: str):
    """name|colormap|vmin|vmax|label[|ticks][|ends] -> (name, entry as DEFAULT's)
    """
    f = s.split('|')
    assert len(f) >= 5, f'--spec {s}: name|colormap|vmin|vmax|label[|ticks][|ends]'
    lo, hi = float(f[2]), float(f[3])
    ticks = [float(t) for t in f[5].split(',')] if len(f) > 5 and f[5] else [lo, (lo + hi) / 2, hi]
    ends = len(f) > 6 and f[6].lower() in ('1', 'true', 'ends', 'yes')
    return f[0], (f[1], lo, hi, f[4], ticks, ends)

def tick_text(t: float) -> str:
    return f'{t:g}'.replace('-', '−') # a true minus sign

def colorbar(entry, orientation: str, names: dict, length: float, thickness: float, fontsize: float, ends: bool):
    """One colorbar figure: the bar (length x thickness inches), ticks and label as text
    """
    cmap, lo, hi, label, ticks, label_tied = entry
    cmap = CMAPS.get(cmap, cmap)
    vertical = orientation == 'vertical'
    w, h = (thickness, length) if vertical else (length, thickness)
    fig = plt.figure(figsize=(w + 1.2, h + 0.6) if vertical else (w + 0.8, h + 0.9))
    W, H = fig.get_size_inches()
    cax = fig.add_axes([0.25 / W if vertical else 0.4 / W, 0.3 / H if vertical else 0.55 / H, w / W, h / H])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(lo, hi))
    cb = fig.colorbar(sm, cax=cax, orientation=orientation, ticks=ticks)
    cb.solids.set_edgecolor('face') # no seams between the colour steps
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=fontsize, width=0.5, length=2.5)
    labels = [tick_text(t) for t in ticks]
    (cb.ax.set_yticklabels if vertical else cb.ax.set_xticklabels)(labels)
    cb.set_label(label, fontsize=fontsize)
    if ends and label_tied:
        kw = dict(transform=cb.ax.transAxes, fontsize=fontsize)
        if vertical:
            cb.ax.text(0.5, 1.03, names[1], ha='center', va='bottom', color=COLOR[1], **kw)
            cb.ax.text(0.5, -0.03, names[0], ha='center', va='top', color=COLOR[0], **kw)
        else:
            cb.ax.text(1.03, 0.5, names[1], ha='left', va='center', color=COLOR[1], **kw)
            cb.ax.text(-0.03, 0.5, names[0], ha='right', va='center', color=COLOR[0], **kw)
    return fig

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs='+', default=None, help=f"Colorbars to write (default all: {' '.join(DEFAULT)} and --spec)")
    p.add_argument("--spec", action='append', default=[], help="An extra colorbar: name|colormap|vmin|vmax|label[|ticks][|ends]")
    p.add_argument("--orientation", choices=["vertical", "horizontal", "both"], default="both")
    p.add_argument("--label_names", nargs=2, default=["Non-responder", "Responder"], metavar=("LABEL0", "LABEL1"))
    p.add_argument("--no_ends", action="store_true", help="No label names at the ends of the label colorbars")
    p.add_argument("--length", type=float, default=1.6, help="Bar length, inches")
    p.add_argument("--thickness", type=float, default=0.12, help="Bar thickness, inches")
    p.add_argument("--fontsize", type=float, default=7)
    p.add_argument("--out_dir", default="outputs/report/colorbars/")
    a = p.parse_args()
    specs = dict(DEFAULT); specs.update(dict(parse_spec(s) for s in a.spec))
    todo = a.only or list(specs)
    missing = [n for n in todo if n not in specs]
    assert not missing, f'--only: unknown {missing} (known: {list(specs)})'
    names = label_names(a.label_names)
    os.makedirs(a.out_dir, exist_ok=True)
    orients = ['vertical', 'horizontal'] if a.orientation == 'both' else [a.orientation]
    for n in todo:
        for o in orients:
            fig = colorbar(specs[n], o, names, a.length, a.thickness, a.fontsize, not a.no_ends)
            for ext in ('svg', 'pdf', 'png'): fig.savefig(os.path.join(a.out_dir, f'{n}_{o}.{ext}'), bbox_inches='tight', dpi=300, transparent=True)
            plt.close(fig)
    print(f'{len(todo)} colorbars x {len(orients)} orientations -> {a.out_dir}')
