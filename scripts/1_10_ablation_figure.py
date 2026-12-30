"""Forest plots of the ablation and sensitivity ladder (supplementary): every ladder row's AUROC change against the
reference, per dataset, with the corrected resampled t interval. Reads the runs only (no fitting).

Per dataset and row (runs abl_<dataset>_<row>_f_s{seed}_C<C> of 1_3_ablation_study.sh), against the reference
(abl_<dataset>_ref_f_s{seed}_C0.1), paired as in the ladder summary (1_3_summarize_ablation.py summarize: the split
differences averaged over the seeds both have):
    dAUROC        the mean of the J paired split differences (row - reference; the ladder table's dAUROC when every
                  repeat has every split, d_auroc_split in its CSV)
    95% interval  dAUROC +- t(0.975, J - 1) x SEc, SEc the corrected resampled SE (Nadeau & Bengio 2003; the second ladder
                  table's SEc), so the interval excludes 0 exactly when the table's p < 0.05
Rows without runs are left out of that dataset's column. Not plotted: the null rows (null_labels, null_shuffle,
null_rewire; SORBET's controls, 1_6_report_performance.py table_controls.tex) and base (no graph columns; the main
comparison of what the neighbourhood adds, 1_6 table_graph_contribution.tex).

Figures (each opens with ref_seeds: the reference's settings refitted with 3 new seeds, 5-7, against the reference's
seeds 0-4: the change with nothing changed, i.e. the seed noise):
    model         learned convolutions, receptive field and operator (hops, normalization, PageRank, neighbour
                  aggregators, Gaussian kernels kern / kern_sm)
    graph         cell graph (kNN, Delaunay, radius), anchoring (marker_none, then the anchor rows: CD3, shared, then the
                  CosMx, IMC and CODEX anchors; a row is empty where the dataset has none)
    patches       patch statistics, readout and calibration, patch scale and resampling
    training      regularization (C, SE clip, std_all), optimization (epochs, BatchNorm momentum)
    data          training data (fractions, label noise), input features and preprocessing
Columns: the datasets (CosMx, IMC, CODEX); the reference's AUROC in each title. Points purple (above the reference) or
green (below; grey: no change), filled where p < 0.05, open otherwise; dashed: 0; grey band: +- --tie (default 0.03, the differences
read as ties; 0: none). One x scale for every panel of every figure (--xlim, default: the largest |change| or interval end
over all of them), so widths compare across datasets and figures; an interval beyond --xlim ends in an arrow, and a point beyond it sits
on the edge with its value written next to it.

Outputs (--out_dir, default outputs/report/):
    ablation_forest.csv                         per figure, group, dataset and row: AUROC, dAUROC, SEc, the interval,
                                                p, J, seeds, wins / ties / losses
    ablation_forest_<figure>.{pdf,svg,png}      the five figures

Usage (from the repository root):
    python3 scripts/1_10_ablation_figure.py [--datasets cosmx imc codex] [--learning_dir cosmx=PATH] [--tie 0.03]
"""
import os, csv, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("report_performance", os.path.join(HERE, "1_6_report_performance.py"))
R = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(R) # DATASETS, PLOT_ORDER
S = R.S # 1_3_summarize_ablation.py: collect, pair, summarize
from _style import GDV, DARK_GREY, LIGHT_GREY, frame, refline

NOISE = [("ref_seeds", "Reference refit, new seeds")]
ANCHORS = [("marker_none", "No anchor"), ("anchor_cd3", "Anchor: CD3"), # shared, then CosMx, IMC, CODEX (the columns' order)
           ("anchor_cd45", "Anchor: CD45"), ("anchor_dapi", "Anchor: DAPI"), ("anchor_axl", "Anchor: AXL"), ("anchor_cxcl9", "Anchor: CXCL9"),
           ("anchor_malat1", "Anchor: MALAT1 (raw)"), ("anchor_hbb", "Anchor: HBB"),
           ("anchor_cd8", "Anchor: CD8"), ("anchor_dna", "Anchor: DNA (Ir193)"), ("anchor_hist3", "Anchor: histone H3"),
           ("anchor_ck", "Anchor: Cytokeratin"), ("anchor_nak", "Anchor: Na/K-ATPase"), ("anchor_chga", "Anchor: Chromogranin A"),
           ("anchor_cd68", "Anchor: CD68")]
FIGURES = [
    ("model", "Model", [
        ("Learned convolutions", [("sage", "GraphSAGE"), ("gcn", "GCN"), ("gin", "GIN"), ("gat", "GAT"), ("gatv2", "GATv2"),
                                  ("sgcproj", "Learned per-hop projections")]),
        ("Receptive field and operator", [("hops1", "1 hop"), ("hops3", "3 hops"), ("hops4", "4 hops"), ("sgconv", "GCN normalization"),
                                          ("ppr", "+ personalized PageRank"), ("ppr_only", "PageRank only"), ("agg_max", "+ neighbor max"),
                                          ("agg_maxstd", "+ neighbor max, s.d."), ("kern", "Gaussian kernels 10/25/60 µm"),
                                          ("kern_sm", "Gaussian kernels 10/25 µm")])]),
    ("graph", "Graph", [
        ("Cell graph", [("knn4", "kNN-4"), ("knn10", "kNN-10"), ("knn15", "kNN-15"), ("delaunay", "Delaunay"),
                        ("radius15", "Radius 15 µm"), ("radius25", "Radius 25 µm")]),
        ("Anchoring", ANCHORS)]),
    ("patches", "Subgraphs", [
        ("Subgraph statistics", [("stat_mean", "Mean only"), ("stat_max", "Max only"), ("stat_q90", "q90 only"), ("stat_q75", "q75 only"),
                              ("stat_meanmax", "Mean and max"), ("mix_fixed", "Equal (fixed) mixture")]),
        ("Tissue score and calibration", [("pool_mix", "Subgraph mixture (mean/q75/q90/max)"), ("pool_softmax", "Softmax subgraph attention"), ("pool_attn", "Gated subgraph attention"),
                                     ("readout_uniform", "Uniform subgraph weights"),
                                     ("calib_none", "No calibration")]),
        ("Subgraph scale and resampling", [("patch40", "Subgraphs 40 µm"), ("patch120", "Subgraphs 120 µm"), ("patch160", "Subgraphs 160 µm"),
                                        ("patch320", "Subgraphs 320 µm"), ("patch_whole", "One subgraph per tissue"),
                                        ("bank1", "One fixed partition"), ("bank5", "5 partitions")])]),
    ("training", "Training", [
        ("Regularization", [("C0.001", "C 0.001"), ("C0.003", "C 0.003"), ("C0.01", "C 0.01"), ("C0.03", "C 0.03"), ("C0.3", "C 0.3"),
                            ("C1", "C 1"), ("clip0", "No SE clip"), ("clip3", "SE clip 3"), ("clip10", "SE clip 10"),
                            ("std_all", "Standardized on all cells")]),
        ("Optimization", [("ep100", "100 epochs"), ("ep1000", "1000 epochs"), ("bn1", "BatchNorm momentum 1")])]),
    ("data", "Data", [
        ("Training data", [("frac25", "25% of training graphs"), ("frac50", "50% of training graphs"), ("frac75", "75% of training graphs"),
                           ("noise10", "10% labels flipped"), ("noise20", "20% labels flipped"), ("noise30", "30% labels flipped")]),
        ("Input features and preprocessing", [("feat_types", "Cell types only"), ("feat_geometry", "Geometry only (no omics)"),
                                              ("correct", "With intensity correction (IMC)"), ("drop_slide", "Without slide genes (CosMx)"),
                                              ("drop_sex", "Without sex genes (CosMx)")])]),
]

def row_stats(rdata: dict, ref: dict, threshold: float) -> dict:
    """The row's paired AUROC change against the reference, with the corrected t interval (None: nothing paired)
    """
    a, b, note = S.pair(rdata, ref, threshold)
    if not a: return None
    res = S.summarize(a, b, ["auroc"])
    J, d, se = int(res["n_split_diffs"]), float(res["d_auroc_split"]), float(res["sec_auroc"]) # the corrected t's own mean
    h = stats.t.ppf(0.975, J - 1) * se if J > 1 and np.isfinite(se) else np.nan
    return dict(auroc=float(res["auroc"]), d_auroc=d, sec_auroc=se, lo=d - h, hi=d + h, p=float(res["p_auroc"]), J=J,
                seeds=res["seeds"], wtl=res.get("wtl", ""), pairing_note=note)

def draw_figure(key: str, title: str, groups: list, results: dict, ref_auroc: dict, datasets: list, tie: float, lim: float, out_dir: str):
    """One forest figure: rows top to bottom (NOISE first, then each group with a header), one column per dataset
    """
    layout, y = [], 0.0 # (y, kind, row, label)
    for grp, rows in [(None, NOISE)] + groups:
        present = [(r, l) for r, l in rows if any((ds, r) in results for ds in datasets)]
        if not present: continue
        if grp is not None: y += 0.6; layout.append((y, "group", None, grp)); y += 0.9
        for r, l in present: layout.append((y, "row", r, l)); y += 1.0
    if not any(k == "row" for _, k, _, _ in layout): print(f'  {key}: no rows; not drawn'); return
    height = 0.19 * y + 1.3
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.6 * len(datasets) + 2.4, height), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, datasets):
        if tie > 0: ax.axvspan(-tie, tie, color=LIGHT_GREY, zorder=0, lw=0)
        refline(ax, x=0)
        for yy, kind, r, _ in layout:
            if kind == "group": ax.axhline(yy - 0.75, color=DARK_GREY, lw=0.4, alpha=0.5); continue
            v = results.get((ds, r))
            if v is None: continue
            col = GDV["purple"] if v["d_auroc"] > 0 else GDV["green"] if v["d_auroc"] < 0 else DARK_GREY
            if np.isfinite(v["lo"]):
                lo, hi = max(v["lo"], -lim), min(v["hi"], lim)
                ax.plot([lo, hi], [yy, yy], color=col, lw=1.1, solid_capstyle='butt')
                if v["lo"] < -lim: ax.plot(-0.985 * lim, yy, marker='<', ms=4, color=col)
                if v["hi"] > lim: ax.plot(0.985 * lim, yy, marker='>', ms=4, color=col)
            sig = np.isfinite(v["p"]) and v["p"] < 0.05
            ax.plot(np.clip(v["d_auroc"], -lim, lim), yy, 'o', ms=4.2, mec=col, mfc=col if sig else 'white', mew=1.0, zorder=3)
            if abs(v["d_auroc"]) > lim: # clipped point: its value, inside the panel next to the edge
                side = np.sign(v["d_auroc"])
                ax.annotate(f'{v["d_auroc"]:+.2f}', xy=(side * lim, yy), xytext=(-side * 6, 0), textcoords='offset points',
                        ha='right' if side > 0 else 'left', va='center', fontsize=6, color=col, zorder=4,
                        bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
        ax.set_xlim(-lim, lim); ax.set_ylim(y + 0.2, -0.8)
        name = R.DATASETS[ds][0]
        ax.set_title(f'{name}\nreference AUROC {ref_auroc[ds]:.3f}' if ds in ref_auroc else name, fontsize=8.5)
        ax.set_xlabel('AUROC change vs reference', fontsize=8); ax.tick_params(axis='x', labelsize=7)
        frame(ax); ax.grid(axis='y', visible=False)
    axes[0].set_yticks([yy for yy, k, _, _ in layout if k == "row"])
    axes[0].set_yticklabels([l for _, k, _, l in layout if k == "row"], fontsize=7)
    axes[0].tick_params(axis='y', length=0)
    for yy, kind, _, l in layout:
        if kind == "group": axes[0].annotate(l, xy=(0, yy), xycoords=('axes fraction', 'data'), xytext=(-4, 0), textcoords='offset points',
                                             ha='right', va='center', fontsize=7.5, fontweight='bold')
    handles = [plt.Line2D([], [], marker='o', ls='', mfc=GDV["purple"], mec=GDV["purple"], label='Above the reference'),
               plt.Line2D([], [], marker='o', ls='', mfc=GDV["green"], mec=GDV["green"], label='Below the reference'),
               plt.Line2D([], [], marker='o', ls='', mfc='white', mec=DARK_GREY, label='$p \\geq 0.05$ (open)')]
    if tie > 0: handles.append(plt.Rectangle((0, 0), 1, 1, color=LIGHT_GREY, label=f'$\\pm${tie:g} (ties)'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f'Ablation and sensitivity: {title.lower()} (95% corrected resampled t intervals)', fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(out_dir, f'ablation_forest_{key}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=list(R.PLOT_ORDER), choices=list(R.DATASETS))
    p.add_argument("--learning_dir", nargs='*', default=[], help="DATASET=PATH overrides of the learning directories")
    p.add_argument("--prefix", default="abl_{dataset}", help="Ladder run prefix")
    p.add_argument("--tie", type=float, default=0.03, help="Half-width of the grey band of differences read as ties (0: none)")
    p.add_argument("--xlim", type=float, default=None, help="Half-width of the shared x scale (default: the largest |change| or interval end)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    over = dict(x.split('=', 1) for x in a.learning_dir)
    all_rows = [r for _, _, groups in FIGURES for _, rows in groups for r, _ in rows] + [r for r, _ in NOISE]
    results, ref_auroc, datasets = {}, {}, []
    for ds in a.datasets:
        name, L, _ = R.DATASETS[ds]; L = over.get(ds, L)
        pre = a.prefix.format(dataset=ds)
        ref = S.collect(L, f'{pre}_ref_f_s{{seed}}_C*', None, a.threshold) if os.path.isdir(L) else {}
        if not ref: print(f'== {name}: no reference runs ({pre}_ref) in {L}; skipped'); continue
        S.check_guarded_settings('ref', ref, ref) # its runs agree in the guarded settings (1_3_summarize_ablation.py)
        datasets.append(ds)
        ref_auroc[ds] = float(np.mean(list(S.per_repeat(ref, "auroc").values())))
        found = []
        for r in dict.fromkeys(all_rows):
            data = S.collect(L, f'{pre}_{r}_f_s{{seed}}_C*', None, a.threshold)
            if not data: continue
            S.check_guarded_settings(r, data, ref) # stops on a row fitted under other defaults (std_all, correct: defined to differ)
            v = row_stats(data, ref, a.threshold)
            if v is not None: results[(ds, r)] = v; found.append(r)
        print(f'== {name}: reference AUROC {ref_auroc[ds]:.3f}; {len(found)} rows' +
              (f' (missing: {", ".join(r for r in dict.fromkeys(all_rows) if r not in found and not r.startswith("anchor_"))})'
               if len(found) < len(all_rows) else ''))
    if not datasets: raise SystemExit('no dataset with reference runs')
    with open(os.path.join(a.out_dir, 'ablation_forest.csv'), 'w', newline='', encoding='utf-8') as f: # labels hold µ
        w = csv.writer(f)
        w.writerow(["figure", "group", "dataset", "row", "label", "auroc", "d_auroc", "sec_auroc", "ci_lo", "ci_hi", "p", "J", "seeds", "wtl", "pairing_note"])
        for key, _, groups in FIGURES:
            for grp, rows in [("Noise floor", NOISE)] + groups:
                for r, l in rows:
                    for ds in datasets:
                        v = results.get((ds, r))
                        if v is None: continue
                        w.writerow([key, grp, ds, r, l] + [f'{v[k]:.4g}' for k in ("auroc", "d_auroc", "sec_auroc", "lo", "hi", "p")] +
                                   [v["J"], v["seeds"], v["wtl"], v["pairing_note"]])
    lim = a.xlim or max([0.05] + [abs(v[k]) for v in results.values() for k in ("lo", "hi", "d_auroc") if np.isfinite(v[k])]) * 1.05
    print(f'x scale: +-{lim:.3f} in every panel' + ('' if a.xlim else ' (the largest |change| or interval end; --xlim to set it)'))
    for key, title, groups in FIGURES:
        draw_figure(key, title, groups, results, ref_auroc, datasets, a.tie, lim, a.out_dir)
    print(f'-> {a.out_dir}: ablation_forest.csv, ablation_forest_{{{",".join(k for k, _, _ in FIGURES)}}}.{{pdf,svg,png}}')
