"""The figures' shared style (stage 1 report, 1_7, and the interpretability scripts 2_3 - 5_4).

Colours (GeoDataViz qualitative palette):
    red / blue       only for what is tied to the labels: label 1 red, label 0 blue (groups, label means, quantities whose
                     sign points to a label: head weights and contributions, logits, IDWS scores, label deltas / t)
    purple / green   any other two-way split: positive purple, negative green (loadings, canonical variates,
                     enrichment scores, signed quantities without a label direction, two non-label groups)
    greys            neutral elements; reference lines black dashed
    RAG              GeoDataViz red / amber / green palette (earlier method curves of 1_6 / 1_9)
    EGYPT            MetBrewer "Egypt" (colour-blind safe; https://github.com/BlakeRMills/MetBrewer), the method curves
                     of 1_6 and 1_9: SORBET red, spatial published methods for proteomics gold, spatial
                     ones for transcriptomics (HEIST, NePSTA) blue, non-spatial green. Method identities, not labels or
                     signs: the red / blue label rule above does not apply to them
Colormaps: LABEL_CMAP (blue - grey - red) for label-associated values, SIGNED_CMAP (green - grey - purple) for other signed
values, SEQ_CMAP (light - dark grey-blue) for sequential values; qualitative(n) for categories (unassigned: grey).
Hatching: hatch_cells() draws hatched grid cells (e.g., untested heatmap cells) as plain filled squares and line segments,
not matplotlib's hatch: the SVG writes that as a <pattern> fill, which Adobe Illustrator drops on import (the cell and its
fill vanish). Axes: frame() (boxed, grey grid); tissue maps without axes (tissue_map: equal aspect, y down, cell outlines when the
locations hold them, else points sized by the number of cells).
Text: importing this module sets svg.fonttype 'none' (SVG text stays text) and TrueType fonts in PDF / PS.
Labels: label_names() (Responder / Non-responder, DCB / NDB, CLR / DII from the dataset in a path, or --label_names);
marker_name() strips IMC channel prefixes (Cell_159Tb_CD68 -> CD68); block_name() (own -> Own, hop1 -> 1 hop).
"""
import os, re, csv, pickle

import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

# SVG text as text (editable in Illustrator), not glyph outlines; PDF / PS fonts embedded as TrueType. The font family is
# left at matplotlib's default, so the PNGs are unchanged
matplotlib.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                            # math in labels (the superscript plus of CD8$^{+}$, $I$, $\rho$) in the label font (Arial has no U+207A)
                            'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold'})

GDV = {"red": "#FF1F5B", "green": "#00CD6C", "blue": "#009ADE", "purple": "#AF58BA", "yellow": "#FFC61E", "orange": "#F28522",
       "grey": "#A0B1BA", "brown": "#A6761D"}
RAG = {"red": "#E9002D", "amber": "#FFAA00", "green": "#00B000"} # GeoDataViz RAG palette (default)
EGYPT = {"red": "#dd5129", "blue": "#0f7ba2", "green": "#43b284", "gold": "#fab255"} # MetBrewer Egypt
DARK_GREY = '#5F6B73'
LIGHT_GREY = '#E6E6E6'
COLOR = {1: GDV["red"], 0: GDV["blue"]} # label 1, label 0
POS, NEG = GDV["purple"], GDV["green"] # non-label signs / splits
LABEL_CMAP = LinearSegmentedColormap.from_list('gdv_label', [GDV["blue"], LIGHT_GREY, GDV["red"]])
SIGNED_CMAP = LinearSegmentedColormap.from_list('gdv_signed', [GDV["green"], LIGHT_GREY, GDV["purple"]])
SEQ_CMAP = LinearSegmentedColormap.from_list('gdv_seq', ['#F4F6F7', '#8C9BA5', '#26323A'])
_QUAL = [GDV[k] for k in ("green", "purple", "yellow", "orange", "brown")] + \
        ['#2E6F95', '#7FE6B5', '#D7A9DD', '#FFE08A', '#F8C08F', '#D2B48C', '#6FCDF2', '#007A40', '#6B2C75', '#B38600', '#A0521A',
         '#5C4A1E', '#3B4A54', '#9AD1D4', '#C9B3E6', '#B5D99C', '#8E8E8E', '#A3123A', '#FF8FAB', '#4E79A7', '#1B9E77', '#E7298A',
         '#66A61E', '#7570B3', '#E6AB02', '#17BECF', '#BCBD22', '#8C564B'] # 33; label red / blue left out

def qualitative(n: int) -> list:
    """n distinct category colours (the palette, then lighter / darker variants and distinct extras; cycles beyond 33)
    """
    return [_QUAL[i % len(_QUAL)] for i in range(n)]

def category_colors(names) -> dict:
    """name -> colour; unassigned / unknown / other categories grey
    """
    names = list(names)
    grey = {n for n in names if str(n).lower() in ("unassigned", "unknown", "other", "none", "nan", "-1")}
    cols = iter(qualitative(len(names) - len(grey)))
    return {n: (GDV["grey"] if n in grey else next(cols)) for n in names}

def hatch_cells(ax, cells, facecolor='0.93', linecolor='0.7', spacing: float = 0.2, lw: float = 0.5, zorder: float = 2):
    """Hatch unit grid cells centred on (column, row) data coordinates (imshow / heatmap cells) with '/' lines, drawn as
    plain shapes: one filled square per cell and the hatch lines as segments inside it (computed, not clipped), so the SVG /
    PDF holds only simple paths (an SVG <pattern> fill does not survive Illustrator's import). spacing: distance between
    lines along a cell side (fraction of a cell); the lines rise to the right on a y-down (imshow) axis
    """
    from matplotlib.collections import PatchCollection, LineCollection
    from matplotlib.patches import Rectangle
    cells = [(float(x), float(y)) for x, y in cells]
    if not cells: return
    ax.add_collection(PatchCollection([Rectangle((x - 0.5, y - 0.5), 1, 1) for x, y in cells], facecolor=facecolor,
                                      edgecolor='none', linewidth=0, zorder=zorder))
    segs, offs = [], np.arange(spacing, 2.0, spacing) # lines x + y = x0 + y0 + c across the cell, 0 < c < 2
    for x, y in cells:
        x0, y0 = x - 0.5, y - 0.5
        for c in offs:
            a, b = max(0.0, c - 1.0), min(1.0, c) # x - x0 range inside the cell
            if b - a > 1e-9: segs.append([(x0 + a, y0 + c - a), (x0 + b, y0 + c - b)])
    ax.add_collection(LineCollection(segs, colors=linecolor, linewidths=lw, zorder=zorder + 0.01, capstyle='butt'))

def frame(ax):
    """Boxed axes with a grey background grid
    """
    ax.grid(True, color='0.88', lw=0.6); ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color('0.3'); sp.set_linewidth(0.8)

def refline(ax, x=None, y=None, **kw):
    """Black dashed reference line(s)
    """
    st = dict(color='k', ls='--', lw=0.8, zorder=1); st.update(kw)
    if x is not None: ax.axvline(x, **st)
    if y is not None: ax.axhline(y, **st)

# labels
DATASET_LABELS = {"cosmx": ("Non-responder", "Responder"), "imc": ("NDB", "DCB"), "codex": ("DII", "CLR")}

def dataset_of(path: str):
    """cosmx / imc / codex from a path (outputs/CosMx/...), else None
    """
    parts = [p.lower() for p in os.path.normpath(os.path.abspath(path)).split(os.sep)]
    return next((d for d in DATASET_LABELS if d in parts), None)

def add_label_args(parser):
    parser.add_argument("--label_names", nargs=2, default=None, metavar=("LABEL0", "LABEL1"),
                        help="Names of labels 0 and 1 (default: from the dataset in the path: Non-responder Responder (CosMx), NDB DCB "
                             "(IMC), DII CLR (CODEX); else label 0 / label 1)")

def label_names(label_names_opt=None, path: str = None) -> dict:
    """{0: name, 1: name}: --label_names, else the dataset's (from path), else label 0 / label 1
    """
    if label_names_opt: return {0: label_names_opt[0], 1: label_names_opt[1]}
    d = dataset_of(path) if path else None
    return {0: DATASET_LABELS[d][0], 1: DATASET_LABELS[d][1]} if d else {0: "label 0", 1: "label 1"}

def safe(text: str) -> str:
    """A file-name form of a label (Non-responder -> non_responder)
    """
    return ''.join(ch if ch.isalnum() else '_' for ch in str(text)).strip('_').lower()

def marker_name(m: str, plain: bool = False) -> str:
    """Display name of a marker: MARKER_NAMES, else IMC channel prefixes removed (Cell_159Tb_CD68 -> CD68); a column
    "<marker>|<block>" as "<marker> (<block>)". plain: no math markup (for data files)
    """
    m = str(m)
    if '|' in m:
        a, b = m.split('|', 1)
        return f'{marker_name(a, plain)} ({block_name(b).lower()})'
    n = MARKER_NAMES.get(m, re.sub(r'^Cell_\d+[A-Z][a-z]?_', '', m))
    return n if plain else typeset(n)

# Display names of cell types and protein markers, shared by the figures and the SI tables (docs/revision/si_build.py
# reads these two dicts; 2026-12-20). Cell types: singular, sentence case, the qualifying marker first, '+' typeset as a
# superscript (typeset()). Proteins: one spelling across IMC and CODEX. IMC keys are the full channel names, because the
# bare names (B2M, VIM, LAG3) are also CosMx gene symbols, which are never renamed. The raw names stay in the data files.
CELL_TYPE_NAMES = {
    # CosMx (4_0 label transfer)
    "Mal": "Malignant cell", "Endo.": "Endothelial cell", "T.CD4": "CD4+ T cell", "T.CD8": "CD8+ T cell", "T.cell": "Other T cell",
    "B.cell": "B cell", "NK": "NK cell",
    # IMC (marker gates)
    "Tumour": "Tumor cell", "CD4 T cell": "CD4+ T cell", "CD8 T cell": "CD8+ T cell", "T cell": "Other T cell",
    # CODEX (published annotation)
    "tumor cells": "Tumor cell", "CD68+CD163+ macrophages": "CD68+CD163+ macrophage", "smooth muscle": "Smooth muscle",
    "granulocytes": "Granulocyte", "stroma": "Stroma", "CD8+ T cells": "CD8+ T cell", "CD4+ T cells CD45RO+": "CD45RO+ CD4+ T cell",
    "B cells": "B cell", "vasculature": "Vasculature", "plasma cells": "Plasma cell", "immune cells": "Immune cell", "Tregs": "Treg",
    "CD4+ T cells": "CD4+ T cell", "immune cells / vasculature": "Immune cell / vasculature", "CD68+ macrophages": "CD68+ macrophage",
    "tumor cells / immune cells": "Tumor cell / immune cell", "adipocytes": "Adipocyte", "CD11b+CD68+ macrophages": "CD11b+CD68+ macrophage",
    "CD11b+ monocytes": "CD11b+ monocyte", "nerves": "Nerve", "CD11c+ DCs": "CD11c+ DC", "lymphatics": "Lymphatic", "NK cells": "NK cell",
    "CD3+ T cells": "CD3+ T cell", "CD68+ macrophages GzmB+": "Granzyme B+ CD68+ macrophage", "CD4+ T cells GATA3+": "GATA3+ CD4+ T cell",
    "CD163+ macrophages": "CD163+ macrophage",
    "unassigned": "Unassigned",
}
MARKER_NAMES = {
    # IMC channels
    "Cell_148Nd_PANCK": "PanCK", "Cell_168Er_KI67": "Ki-67", "Cell_169Tm_B2M": "β2M", "Cell_143Nd_VIM": "Vimentin",
    "Cell_145Nd_TBET": "T-bet", "Cell_150Nd_PDL1": "PD-L1", "Cell_152Sm_B7H3": "B7-H3", "Cell_153Eu_LAG3": "LAG-3",
    "Cell_154Sm_TIM3": "TIM-3", "Cell_158Gd_B7H4": "B7-H4", "Cell_160Gd_PD1": "PD-1", "Cell_172Yb_PDL2": "PD-L2",
    "Cell_173Yb_GZB": "Granzyme B", "Cell_176Yb_HIST3": "Histone H3",
    # CODEX markers
    "Ki67": "Ki-67", "aSMA": "αSMA", "beta-catenin": "β-catenin", "Granzyme": "Granzyme B", "IDO-1": "IDO1", "MUC-1": "MUC1",
    "Na-K-ATPase": "Na+/K+-ATPase",
}
_PLUS = re.compile(r"(?<=[A-Za-z0-9])\+(?=[\s/A-Z-]|$)")
def typeset(name: str) -> str:
    """A display name with each marker's '+' as a superscript (CD8+ T cell -> CD8$^{+}$ T cell; mathtext and LaTeX)."""
    return _PLUS.sub("$^{+}$", str(name))

def state_name(s: str, plain: bool = False) -> str:
    """Display name of a cell type (CELL_TYPE_NAMES; others as they are). plain: no math markup (for data files)."""
    n = CELL_TYPE_NAMES.get(str(s), str(s))
    return n if plain else typeset(n)

def tissue_name(stem: str) -> str:
    """A tissue's display name from its graph file stem: CosMx run_<slide>_fov_<fov> as 'slide <slide>, FOV <fov>',
    CODEX patient_<id>_label_<k> as 'patient <id>' (the label left out); other stems (IMC ROIs) as they are
    """
    stem = re.sub(r'\.pt$', '', str(stem))
    m = re.match(r'run_(\d+)_fov_(\d+)$', stem)
    if m: return f'slide {m.group(1)}, FOV {m.group(2)}'
    m = re.match(r'patient_(\d+)_label_\d+$', stem)
    if m: return f'patient {m.group(1)}'
    return stem

def block_name(b: str) -> str:
    """own -> Own, hop1 -> 1 hop, hop2 -> 2 hops (others unchanged)
    """
    b = str(b)
    if b == "own": return "Own"
    m = re.fullmatch(r'hop(\d+)', b)
    if m: return f'{m.group(1)} hop' + ('s' if int(m.group(1)) > 1 else '')
    return b

def fmt_p(p, floor: float = None, digits: int = 2) -> str:
    """A p / q value for figures: '< floor' at the permutation floor, '< 1e-10' below it, else 2 significant digits
    """
    if p is None or not np.isfinite(p): return 'n/a'
    if floor is not None and p <= floor * (1 + 1e-9): return f'< {floor:.2g}' if floor < 0.001 else f'≤ {floor:.2g}'
    if p < 1e-10: return '< 1e-10'
    return f'{p:.{digits}g}'

# tissue maps
def point_size(n: int) -> float:
    return float(np.clip(6000 / max(n, 1), 0.3, 6))

def add_tissue_args(parser):
    parser.add_argument("--polygons", default="auto", choices=["auto", "on", "off"], help="Tissue maps with the cells' outlines when "
                        "the locations file holds them (CosMx; auto), always (on: fails without them), or as points (off)")
    parser.add_argument("--locations_file", default=None, help="Locations pickle (graph id -> {vertex id: point or outline}; default: "
                        "the combined model's --locations)")
    parser.add_argument("--px_size", type=float, default=None, help="um per locations unit (default: the combined model's --px_size)")

def combined_data_options(reasoning_dir: str) -> dict:
    """The data options the combined model was fitted with (locations, px_size, ...), {} without the model file
    """
    fp = os.path.join(reasoning_dir, 'models', 'combined_model.pt')
    if not os.path.exists(fp): return {}
    import torch
    d = torch.load(fp, map_location='cpu', weights_only=False)
    return dict(d.get("data_opts") or {})

class Outlines:
    """The cells' outlines (um) from a locations pickle of polygons (CosMx), looked up by graph id and vertex id; None
    for a points file or with mode off (the maps then draw points)
    """
    def __init__(self, locations_file: str, px_size: float, mode: str = "auto"):
        self.ok = False
        if mode == "off" or not locations_file:
            assert mode != "on", '--polygons on: needs a locations file of outlines'
            return
        if not os.path.exists(locations_file):
            assert mode != "on", f'--polygons on: {locations_file} not found'
            print(f'(outlines: {locations_file} not found; points)'); return
        with open(locations_file, 'rb') as f: self.loc = pickle.load(f)
        self.px = float(px_size or 1.0)
        first = next(iter(next(iter(self.loc.values())).values()))
        self.ok = np.asarray(first, dtype=float).reshape(-1, 2).shape[0] >= 3
        assert self.ok or mode != "on", f'--polygons on: {locations_file} holds points, not outlines'

    def get(self, graph_id: str, vertices):
        """The outlines of the cells (vertices x 2 arrays, um) in the given order, or None (no outlines, a missing cell)
        """
        if not self.ok: return None
        g = self.loc.get(str(graph_id)[:-3] if str(graph_id).endswith('.pt') else str(graph_id))
        if g is None: return None
        out = []
        for v in vertices:
            pv = g.get(v, g.get(int(v), None) if not isinstance(v, str) else None)
            if pv is None: return None
            a = np.asarray(pv, dtype=float).reshape(-1, 2)
            if len(a) < 3: return None
            out.append(a * self.px)
        return out

def outlines_for(reasoning_dir: str, opts) -> Outlines:
    """Outlines from --locations_file / --px_size / --polygons (add_tissue_args), defaulting to the combined model's options
    """
    do = combined_data_options(reasoning_dir) if (opts.locations_file is None or opts.px_size is None) else {}
    return Outlines(opts.locations_file or do.get("locations"), opts.px_size if opts.px_size is not None else do.get("px_size", 1.0), opts.polygons)

def _pieces(x: np.ndarray, w: float, h: float):
    """Piece index of each x (cells) when the tissue is a row of separate pieces (CODEX: a patient's cores laid side by
    side), else None. Split points: the empty x gaps wider than 5% of the width and at least 0.6 x the largest such gap;
    the split is made only with at least 2 such gaps (3 pieces), every one of them at least a quarter of the median
    piece width, and the whole at least 2.5 times wider than tall (single sections, IMC ROIs and CosMx FOVs, are never
    split). Depends on the cells passed: a subset of a tissue may not split the same way
    """
    if len(x) < 3 or h <= 0 or w / h < 2.5: return None
    order = np.argsort(x); xs = x[order]
    gaps = np.diff(xs)
    cand = np.flatnonzero(gaps > 0.05 * w)
    if len(cand): cand = cand[gaps[cand] >= 0.6 * gaps[cand].max()] # the layout's gaps, not a gap inside a fragmented piece
    if len(cand) < 2: return None
    bounds = np.r_[0, cand + 1, len(xs)]
    widths = np.array([xs[b - 1] - xs[a] for a, b in zip(bounds[:-1], bounds[1:])])
    if np.min(gaps[cand]) < 0.25 * np.median(widths): return None
    piece = np.empty(len(x), dtype=int)
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])): piece[order[a:b]] = k
    return piece

def tile_pieces(xy=None, polys=None):
    """(xy, polys) with a row of separate tissue pieces (_pieces) re-arranged into a near-square grid for display (row
    major, in their left-to-right order, each piece shifted as a whole: distances within a piece are kept); unchanged
    for a single piece. xy: cell positions (n x 2) or None; polys: per-cell outlines or None
    """
    ref = np.array([np.asarray(p, dtype=float).reshape(-1, 2).mean(0) for p in polys]) if polys is not None else np.asarray(xy, dtype=float)
    ext = np.vstack([np.asarray(p, dtype=float).reshape(-1, 2) for p in polys]) if polys is not None else ref
    w, h = np.ptp(ext[:, 0]), np.ptp(ext[:, 1])
    piece = _pieces(ref[:, 0], w, h)
    if piece is None: return xy, polys
    k = int(piece.max()) + 1; nc = int(np.ceil(np.sqrt(k)))
    lo = np.array([ref[piece == i].min(0) for i in range(k)]); hi = np.array([ref[piece == i].max(0) for i in range(k)])
    cw, ch = (hi - lo).max(0); gap = 0.08 * max(cw, ch)
    shift = np.array([[(i % nc) * (cw + gap), (i // nc) * (ch + gap)] for i in range(k)]) - lo # piece i -> its grid cell
    d = shift[piece]
    xy2 = None if xy is None else np.asarray(xy, dtype=float) + d
    polys2 = None if polys is None else [np.asarray(p, dtype=float).reshape(-1, 2) + d[i] for i, p in enumerate(polys)]
    return xy2, polys2

def display_extent(xy=None, polys=None):
    """(width, height) of a tissue as tissue_map draws it (after tile_pieces), for sizing panels
    """
    xy, polys = tile_pieces(xy, polys)
    ext = np.vstack([np.asarray(p, dtype=float).reshape(-1, 2) for p in polys]) if polys is not None else np.asarray(xy, dtype=float)
    return float(np.ptp(ext[:, 0]) or 1.0), float(np.ptp(ext[:, 1]) or 1.0)

def tissue_map(ax, values, cmap, vmin, vmax, xy=None, polys=None, title=None, s=None):
    """Cells coloured by values: as outlines (polys) or points (xy, size from the number of cells); equal aspect, y
    down, no axes; a row of separate pieces (CODEX cores side by side) tiled into a grid (tile_pieces). Returns the
    mappable (for a colorbar)
    """
    xy, polys = tile_pieces(xy, polys)
    if polys is not None:
        from matplotlib.collections import PolyCollection
        m = PolyCollection(polys, array=np.asarray(values, dtype=float), cmap=cmap, linewidths=0, rasterized=True)
        m.set_clim(vmin, vmax); ax.add_collection(m); ax.autoscale_view()
    else:
        xy = np.asarray(xy)
        m = ax.scatter(xy[:, 0], xy[:, 1], c=values, s=point_size(len(xy)) if s is None else s, cmap=cmap, vmin=vmin, vmax=vmax,
                       linewidths=0, rasterized=True)
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    if title: ax.set_title(title, fontsize=6.5)
    return m

def write_csv(fpath: str, rows, digits: int = 4):
    """rows (dicts or a DataFrame) as a CSV: the union of the keys in first-seen order, floats to digits significant
    digits; no file without rows
    """
    rows = rows.to_dict('records') if hasattr(rows, 'to_dict') else rows
    if not len(rows): return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(fpath, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows([{k: (f'{v:.{digits}g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])

def natural_key(s: str):
    """Sort key with numbers compared as numbers (fov_2 before fov_18)
    """
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]

def savefig(fig, fpath: str, exts=('png', 'svg'), dpi: int = 200):
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(fpath) or '.', exist_ok=True)
    for ext in exts: fig.savefig(f'{fpath}.{ext}', bbox_inches='tight', dpi=dpi)
    plt.close(fig)
