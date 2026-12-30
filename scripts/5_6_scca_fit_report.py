"""The sparse CCA fits of all datasets in one grid (supplementary): the sparsity cross-validation (5_1), and the loss and
in-sample correlation per epoch of the all-graph fit (5_2). Reads the saved outputs only (no fitting).

Grid: one column per dataset (CosMx, IMC, CODEX; a dataset without the files is left out), three rows:
    1  cross-validation   held-out correlation of the first component (mean +- SD over the folds, black) and the mean
                          number of nonzero X loadings (green, right axis; left out for 5_1 files without it) per lambda
                          x; the chosen lambda x dashed
                          (statistics/scca_cv.csv, models/scca_cv.json; 5_1's plots/scca_cv)
    2  loss               the all-graph fit's loss per epoch, per component (mean over the epoch's steps, band +- SD)
    3  correlation        its in-sample canonical correlation per epoch, per component (models/scca_model.p; 5_2's
                          plots/scca_model_fit)
Column titles: the dataset and the number of components 5_2 kept (models/scca_selection.json) of those fitted.

Output (--out_dir, default outputs/report/): scca_fit_grid.{pdf,svg,png}

Usage (from the repository root):
    python3 scripts/5_6_scca_fit_report.py [--datasets cosmx imc codex] [--reasoning_dir cosmx=PATH]
"""
import os, sys, csv, json, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42}) # SVG text as text (as _style.py)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import SORBET.reasoning as reasoning
_spec = importlib.util.spec_from_file_location("scca_cv", os.path.join(HERE, "5_1_fit_sparse_cca_cv.py"))
CV = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(CV) # draw_cv

DATASETS = {"cosmx": ("CosMx (melanoma)", "outputs/CosMx/reasoning/"), "imc": ("IMC (NSCLC)", "outputs/IMC/reasoning/"),
            "codex": ("CODEX (CRC)", "outputs/CODEX/reasoning/")}

def r_has(row: dict, key: str) -> bool:
    return bool(row.get(key, ''))

def read_cv(R: str):
    """(lambdas, mean, sd, nonzero X, chosen, number of X markers) of 5_1's outputs, or None
    """
    fp, js = os.path.join(R, 'statistics', 'scca_cv.csv'), os.path.join(R, 'models', 'scca_cv.json')
    if not (os.path.exists(fp) and os.path.exists(js)): return None
    rows = [r for r in csv.DictReader(open(fp)) if float(r["lambday"]) == 0.0]
    rows = sorted(rows, key=lambda r: float(r["lambdax"]))
    nnz = [float(r["mean_nnz_x"]) for r in rows] if rows and r_has(rows[0], "mean_nnz_x") else None # older 5_1 files: X and Y together
    if nnz is None: print(f'{fp}: no mean_nnz_x column (an older 5_1): the nonzero X loadings are left out')
    st = os.path.join(R, 'models', 'scca_stats.npz')
    n_x = len(np.load(st, allow_pickle=True)["markers"]) if os.path.exists(st) else None
    return ([float(r["lambdax"]) for r in rows], [float(r["mean_corr"]) for r in rows], [float(r["sd_corr"]) for r in rows], nnz,
            float(json.load(open(js))["lambdax"]), n_x)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--reasoning_dir", nargs='*', default=[], help="DATASET=PATH overrides of the reasoning directories")
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    over = dict(x.split('=', 1) for x in a.reasoning_dir)
    cols = []
    for ds in a.datasets:
        name, R = DATASETS[ds]; R = over.get(ds, R)
        cv, mp = read_cv(R), os.path.join(R, 'models', 'scca_model.p')
        if cv is None or not os.path.exists(mp): print(f'{name}: no 5_1 / 5_2 outputs in {R}; left out'); continue
        sel = os.path.join(R, 'models', 'scca_selection.json')
        kept = json.load(open(sel)) if os.path.exists(sel) else None
        cols.append((name, cv, reasoning.load_cca_model(mp), kept))
    if not cols: raise SystemExit('no dataset with sCCA outputs')
    os.makedirs(a.out_dir, exist_ok=True)
    fig, axes = plt.subplots(3, len(cols), figsize=(4.4 * len(cols) + 0.6, 10.2), squeeze=False)
    for j, (name, cv, cca, kept) in enumerate(cols):
        lx, mean, sd, nnz, chosen, n_x = cv
        CV.draw_cv(axes[0, j], lx, mean, sd, nnz, chosen, n_x, legend=False, fontsize=8); axes[0, j].tick_params(axis='y', labelsize=7)
        axes[0, j].set_title(f'{name}\n' + (f'{kept["n_kept"]} of {kept["n_fitted"]} components kept; ' if kept else '') +
                             f'chosen lambda x = {chosen:g}', fontsize=9)
        cca.plot_fit(axes=[axes[1, j], axes[2, j]])
        axes[2, j].get_legend().remove()
        axes[1, j].legend(frameon=False, fontsize=6.5, ncol=2, loc='upper right', title='Component', title_fontsize=6.5)
        for ax in (axes[1, j], axes[2, j]): ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        if j: # one y label per row
            for i in (0, 1, 2): axes[i, j].set_ylabel('')
    for i, row in enumerate(('Cross-validation', 'Loss (all graphs)', 'Correlation (all graphs)')):
        axes[i, 0].annotate(row, xy=(-0.32, 0.5), xycoords='axes fraction', rotation=90, ha='center', va='center', fontsize=10, fontweight='bold')
    fig.tight_layout()
    for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(a.out_dir, f'scca_fit_grid.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'-> {os.path.join(a.out_dir, "scca_fit_grid")}.{{pdf,svg,png}} ({", ".join(c[0] for c in cols)})')
