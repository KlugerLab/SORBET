"""Source Data of the paper: the numbers behind every main figure, Table 1 and the Supplementary figures and tables, as
one folder of CSV files with an index (no fitting).

Layout of <out_dir>/Source Data/ (also written as <out_dir>/Source_Data.zip):
    README.csv            one row per file or panel: display item, panel, file, rows, columns, description, the stage
                          output it comes from, the script that wrote that output, and status (written / not written,
                          with the reason)
    README.txt            the conventions (identifiers, labels, what is left to the data deposit, whether and where the clinical covariates are included)
    Fig1/ ... Fig5/       one CSV per panel (Fig<n><panel>_<content>.csv)
    Table1/               the classification numbers of the summary table
    SuppFigs/<label>/     one folder per Supplementary figure (its short label; the per-cohort figures end in
                          _cosmx / _imc / _codex)
    SuppTables/           the table behind each Supplementary table (the CSV the typeset table is built from)
    SuppMethods/          the data behind statements of the Methods and Supplementary Methods with no table of their own (per cohort)

What is included: every plotted or tabulated summary (curves, points, effect sizes, heat-map matrices) and, for the
tissue maps, the per-cell values of the tissues drawn in the main figures (--exemplars_*). The UMAPs and the atlases of
all tissues are left to the data deposit (listed in README.csv as "deposit").

Three groups of files need more than the synced stage outputs:
    curves        ROC, precision-recall and reliability curves and the per-split AUROC / average precision (Figs 1d, e,
                  5a, b; Supplementary Figs rocpr, calibration): recomputed here with the functions of
                  1_6_report_performance.py from the runs' stored predictions, so they need the learning directories
                  (outputs/<D>/learning/; on the server). Fig 4g likewise (5_9_scca_directions.py, its runs).
    CPS contrasts the per-tissue values behind the Cliff's deltas of Figs 2d and 5c (3_1 writes the tests only):
                  recomputed here from embeddings/idw_scores.npz as 3_1 does ((M_type - M_rest) . u, tissues with at
                  least --min_cells cells of the type and of the rest); the AUROC of the recomputed values is checked
                  against statistics/idws_cell_types.csv (rel_auroc, to its four digits) and a mismatch is reported in README.csv.
    not written   the PCA explained variance of 2_3 (it saves the coordinates only).
An item whose inputs are missing is listed in README.csv with its reason and the script goes on; --strict makes any
such item an error (for the final build). The new directory and ZIP are staged and checked before publication.
With --no_zip only the directory is published.

Columns are published by allowlist: scripts/R_source_data_schema.json lists, per file, the columns it may hold. A table
with a column that is not listed, or a file that is not listed, is an error and stops the build before publication, so
a column an analysis script gains later is not released until it has been reviewed. --write_schema drafts the schema
from a build (it prints every added or removed column and publishes nothing). Patient-level clinical covariates (sex,
age, race, stage, mutation, treatment, prior therapy, specimen, patient) are never in the schema: they are dropped from
every file unless --clinical_covariates is given, which allows them and nothing else beyond the schema.
A build with items not written does not replace a release that holds files it lacks unless --allow_partial is given.

Usage (from the repository root; after the stage 1-5 reports):
    python3 scripts/R_source_data.py [--outputs outputs] [--out_dir outputs/source_data] [--strict]
"""
import os, sys, glob, json, shutil, argparse, importlib.util, traceback
import fcntl
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COHORTS = [("CosMx", "cosmx", "melanoma (CosMx)"), ("IMC", "imc", "NSCLC (IMC)"), ("CODEX", "codex", "CRC (CODEX)")]
LABELS = {"cosmx": {0: "non-responder", 1: "responder"}, "imc": {0: "NDB", 1: "DCB"}, "codex": {0: "DII", 1: "CLR"}}
ALPHA_MAIN = {"cosmx": 10, "imc": 5, "codex": 5} # the distance exponent of the main-figure CPS maps
CLINICAL = ["sex", "age", "race", "stage", "mutation", "treatment", "prior_icb", "specimen", "patient"]
HOTSPOT = ["none", "positive-pole hotspot", "negative-pole hotspot", "spatial outlier"] # 5_8's CATEGORIES
PRIMARY_PAIRS = [("T.CD4", "T.CD8"), ("T.CD4", "Mal"), ("T.CD4", "B.cell"), ("T.CD8", "B.cell")]

SCHEMA_FILE = os.path.join(HERE, "R_source_data_schema.json") # the columns each file may hold (--schema)

# Supplementary numbering. The index names each Supplementary item by its label in the supplement's source (e.g.
# "Supplementary Table cps_sample_cosmx"); si_display() replaces the labels with the numbers of the current build, read
# from SI_NUMBERS_FILE (written by docs/revision/build_si.sh from the supplement's .aux). Without that file the labels stay.
SI_NUMBERS_FILE = os.path.join(HERE, "R_si_numbers.json")
# labels of the index that are not a label of the supplement -> where their data is shown ({label}: that item's number)
SI_EXTRA = {
    # further files of one typeset table (per cohort, per tissue, all columns)
    **{f"stab:heterogeneity_{k}": "Supplementary Table {stab:heterogeneity}" for k in ("cosmx", "imc", "codex")},
    **{f"stab:partition_variance_{k}": "Supplementary Table {stab:partition_variance}" for k in ("cosmx", "imc", "codex")},
    **{f"stab:scca_spatial_{k}_moran": "Supplementary Table {stab:scca_spatial_%s}" % k for k in ("cosmx", "imc", "codex")},
    **{f"stab:tcn_markers_{k}": "Supplementary Table {stab:tcn_marker_groups_%s}" % k for k in ("cosmx", "imc", "codex")},
    "stab:holdout_cosmx": "Supplementary Table {stab:holdout}", "stab:holdout_cosmx_per_slide": "Supplementary Table {stab:holdout}",
    "stab:performance_all_rows": "Supplementary Tables {stab:performance_all}, {stab:roc_comparison} and {stab:operating}",
    "stab:mixed_evidence_cosmx_states": "Supplementary Table {stab:mixed_evidence_cosmx}",
    "stab:mixed_evidence_cosmx_graphs": "Supplementary Table {stab:mixed_evidence_cosmx}",
    "stab:continuum_cosmx_graphs": "Supplementary Table {stab:continuum_cosmx}",
    "stab:scca_directions_cosmx_comparison": "Supplementary Table {stab:scca_directions_cosmx}",
    "stab:core_scores_codex": "Supplementary Table {stab:core_tests_codex}", "stab:r_packages": "Supplementary Table {stab:software}",
    # shown in the Supplementary Data
    **{f"stab:panel_{k}": "Supplementary Data 1" for k in ("cosmx", "imc", "codex")},
    **{f"stab:marker_concordance_{k}": "Supplementary Data 3" for k in ("cosmx", "imc", "codex")},
    "stab:overfitting": "Supplementary Fig. {sfig:overfitting}; Supplementary Data 2",
    # no display item of their own in the supplement: the item that shows or states them
    "stab:signal_location": "Supplementary Fig. {sfig:signal_location}b", "stab:clinical_batch": "Supplementary Note (CosMx cohort)",
    "stab:prediction_classes_cosmx": "Results 2.2", "sfig:regions_cosmx": "Fig. 2g,h",
    "sfig:tcn_types_cosmx": "Fig. 3b", "sfig:tcn_composition_cosmx": "Fig. 3c,d", "sfig:tcn_types_codex": "Fig. 5f,g",
}

def load_si_numbers(path: str = SI_NUMBERS_FILE) -> dict:
    """The supplement's label -> number map (stab:<label>, sfig:<label>), or {} if the file is absent."""
    if not os.path.exists(path): return {}
    with open(path) as f: return {k: str(v) for k, v in json.load(f).items()}

def si_display(text: str, numbers: dict, unresolved: set = None) -> str:
    """text with every "Supplementary Table <labels>" / "Supplementary Fig. <labels>" given by number.

    Labels are lower-case names separated by ", " or " and ". A label of the supplement becomes its number; a label of
    SI_EXTRA becomes the item named there; any other label is kept and added to unresolved. numbers empty: text unchanged.
    """
    import re
    if not numbers or not isinstance(text, str): return text
    def fill(t, missing):
        def one(m):
            if m.group(1) in numbers: return numbers[m.group(1)]
            missing.append(m.group(1)); return m.group(0)
        return re.sub(r"\{((?:stab|sfig):[^}]+)\}", one, t)
    def item(m):
        fig = m.group(1).startswith("Fig"); pre = "sfig:" if fig else "stab:"
        nums, others, kept = [], [], []
        for key in re.split(r", | and ", m.group(2)):
            if pre + key in numbers: nums.append(int(numbers[pre + key]))
            elif pre + key in SI_EXTRA:
                miss = []; t = fill(SI_EXTRA[pre + key], miss)
                if miss: kept.append(key); (unresolved is not None) and unresolved.update(miss)
                elif t not in others: others.append(t)
            else:
                kept.append(key); (unresolved is not None) and unresolved.add(pre + key)
        nums = sorted(set(nums)); parts = []
        if nums: parts.append(("Supplementary Fig" + ("s. " if len(nums) > 1 else ". ") if fig else "Supplementary Table" + ("s " if len(nums) > 1 else " ")) + ", ".join(map(str, nums)))
        parts += others
        if kept: parts.append(("Supplementary Fig. " if fig else "Supplementary Table ") + ", ".join(kept))
        return "; ".join(parts)
    out = re.sub(r"Supplementary (Figs?\.|Tables?) ([a-z][a-z0-9_]*(?:(?:, | and )[a-z][a-z0-9_]*)*)(?![a-z0-9_<])", item, text)
    # notes that named other labels of the same table
    out = out.replace(" (performance, roc_comparison, uncertainty_calibration, operating_points, graph_contribution)", " (all rows and columns)")
    return out.replace(" (holdout_cosmx: the test 5612 / 5619 columns)", " (the test 5612 / 5619 columns)")

class Missing(Exception):
    """An item that cannot be written from what is on disk (the reason is its message)
    """

class NotApproved(Exception):
    """A file or column that the approved schema does not list (an error: the build stops before publication)
    """

def load_schema(fpath: str) -> dict:
    """{file: the columns it may hold} of the schema file"""
    with open(fpath) as f: return {k: list(v) for k, v in json.load(f)["files"].items()}

class Book:
    """Writes the files and keeps the index
    """
    def __init__(self, root: str, outputs: str, clinical: bool, schema: dict = None):
        """schema: {file: allowed columns} (load_schema); None writes every column (only to draft a schema: --write_schema)"""
        self.root, self.o, self.clinical, self.rows, self.schema = root, outputs, clinical, [], schema

    def path(self, *parts) -> str:
        """A stage output's path; Missing if it is not there
        """
        f = os.path.join(self.o, *parts)
        if not os.path.exists(f): raise Missing(f'{f} not found')
        return f

    def csv(self, *parts) -> pd.DataFrame:
        return pd.read_csv(self.path(*parts))

    def npz(self, *parts):
        return np.load(self.path(*parts), allow_pickle=False)

    def add(self, display: str, panel: str, rel: str, df: pd.DataFrame, description: str, source: str, script: str, note: str = ""):
        """One file of the Source Data. Its columns must be listed for the file in the approved schema (an allowlist: a
        column the analysis scripts gain later is not published until it has been reviewed and added). The clinical
        covariates (CLINICAL) are dropped unless asked for, and are then the only columns allowed beyond the schema
        """
        if not self.clinical: df = df.drop(columns=[c for c in CLINICAL if c in df.columns])
        if self.schema is not None:
            if rel not in self.schema:
                raise NotApproved(f'{rel} is not in the approved schema ({SCHEMA_FILE}): review its columns ({", ".join(map(str, df.columns))}) and add the file')
            extra = [str(c) for c in df.columns if str(c) not in self.schema[rel] and not (self.clinical and c in CLINICAL)]
            if extra:
                raise NotApproved(f'{rel}: column(s) {", ".join(extra)} are not in the approved schema ({SCHEMA_FILE}): review them '
                                  f'(no patient-level clinical value) and add them, or drop them where the table is built')
        f = os.path.join(self.root, rel); os.makedirs(os.path.dirname(f), exist_ok=True)
        df.to_csv(f, index=False)
        self.rows.append({"display_item": display, "panel": panel, "file": rel, "rows": len(df), "columns": "; ".join(map(str, df.columns)),
                          "description": description, "source": source, "script": script, "status": "written" + (f' ({note})' if note else "")})

    def same(self, display: str, panel: str, rel: str, description: str):
        """A panel drawn from a file already written for another display item
        """
        r = next((r for r in self.rows if r["file"] == rel and r["status"].startswith("written")), None)
        if r is None: raise Missing(f'{rel} was not written')
        self.rows.append({**r, "display_item": display, "panel": panel, "description": description, "status": "written (same file as " + r["display_item"] + ")"})

    def skip(self, display: str, panel: str, status: str, description: str, source: str = "", script: str = ""):
        self.rows.append({"display_item": display, "panel": panel, "file": "", "rows": "", "columns": "", "description": description,
                          "source": source, "script": script, "status": status})

def named(label: str, fn):
    """fn with the label its index row gets if it cannot be written
    """
    fn.label = label; return fn

def module(name: str):
    """A numbered script of this directory as a module (their names are not importable)
    """
    if HERE not in sys.path: sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location(name.split('.')[0].replace('-', '_'), os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

# ---------------------------------------------------------------------------------------------------------------------
# per-cell tables
def cells(b: Book, D: str, graphs=None) -> pd.DataFrame:
    """Per cell: graph, cell, x, y, the mean out-of-fold probability of the subgraphs containing it and its subgraph weight
    (1_7); log2_weight_vs_uniform as the weight maps draw it (log2 of weight x cells of the tissue, floored at 1e-3)
    """
    z = b.npz(D, "heterogeneity", "heterogeneity_cells.npz")
    d = pd.DataFrame({"graph": z["graph"].astype(str), "cell": z["vertex"].astype(str), "x": z["xy"][:, 0], "y": z["xy"][:, 1],
                      "oof_logit": z["logit"], "oof_probability": z["prob"], "subgraph_weight": z["weight"]})
    d["log2_weight_vs_uniform"] = np.log2(np.maximum(d.subgraph_weight * d.groupby("graph").subgraph_weight.transform("size"), 1e-3))
    return pick(d, graphs)

def pick(d: pd.DataFrame, graphs) -> pd.DataFrame:
    if graphs is None: return d
    absent = [g for g in graphs if g not in set(d.graph)]
    if absent: raise Missing(f'graphs not in the outputs: {", ".join(absent)}')
    return d[d.graph.isin(graphs)].reset_index(drop=True)

def with_xy(b: Book, D: str, d: pd.DataFrame) -> pd.DataFrame:
    """d (graph, cell, ...) with the cells' coordinates
    """
    xy = cells(b, D, sorted(set(d.graph)))[["graph", "cell", "x", "y"]]
    out = xy.merge(d, on=["graph", "cell"], how="inner")
    if len(out) != len(d): raise Missing(f'{D}: {len(d) - len(out)} of {len(d)} cells without coordinates in heterogeneity_cells.npz')
    return out

def cps_cells(b: Book, D: str, graphs=None, alphas=None) -> pd.DataFrame:
    """Per cell: the CPS score and its z (3_1) at each distance exponent, and the cell type (4_0)
    """
    z = b.npz(D, "reasoning", "embeddings", "idw_scores.npz")
    d = pd.DataFrame({"graph": z["graphs"].astype(str), "cell": z["vertices"].astype(str)})
    for p in (alphas or z["p"]):
        d[f'cps_alpha{p:g}'] = z[f'p_{p:g}']; d[f'cps_z_alpha{p:g}'] = z[f'z_p_{p:g}']
    return pick(d, graphs).merge(cell_types(b, D), on=["graph", "cell"], how="left").fillna({"cell_type": "unassigned"})

def cell_types(b: Book, D: str) -> pd.DataFrame:
    d = b.csv(D, "reasoning", "statistics", "cell_states_types.csv").rename(columns={"vertex": "cell", "state": "cell_type"})
    return d.astype({"graph": str, "cell": str})

def niche_cells(b: Book, D: str, graphs=None) -> pd.DataFrame:
    """Per cell: the center cell type and the niche type (4_1)
    """
    z = b.npz(D, "reasoning", "embeddings", "niches_types.npz")
    names = np.append(z["state_names"].astype(str), "unassigned")
    st = z["states"]; st = st.astype(str) if st.dtype.kind in "US" else names[np.where((st >= 0) & (st < len(names) - 1), st, len(names) - 1)]
    return pick(pd.DataFrame({"graph": z["graphs"].astype(str), "cell": z["vertices"].astype(str), "center_cell_type": st,
                              "niche_type": [f'N{n}' for n in z["niche"]]}), graphs)

def hotspot_cells(b: Book, D: str, graphs, components) -> pd.DataFrame:
    """Per cell and component: the local Moran class (5_8)
    """
    z = b.npz(D, "reasoning", "statistics", "scca_lisa.npz")
    d = pd.DataFrame({"graph": z["graphs"].astype(str), "cell": z["vertices"].astype(str)})
    for c in components:
        i = int(c[1:]) - 1
        d[f'{c}_class'] = np.array(HOTSPOT)[z["category"][:, i]]; d[f'{c}_local_I'] = z["local_I"][:, i]; d[f'{c}_q'] = z["q"][:, i]
    return pick(d, graphs)

def kept_components(b: Book, D: str, technical: bool = False) -> list:
    s = b.csv(D, "reasoning", "statistics", "scca_component_summary.csv")
    return list(dict.fromkeys(s.component if technical else s[s.technical == 0].component))

def tissues(b: Book, D: str) -> pd.DataFrame:
    """Per tissue: label, class (CosMx: best response), out-of-fold probability and the heterogeneity summaries (1_7)
    """
    d = b.csv(D, "heterogeneity", "heterogeneity_graphs.csv")
    return d.rename(columns={"prob": "oof_probability", "moran_i": "moran_I_subgraph_logits", "gini_cells": "gini_cell_weights", "mixing": "mixing_index"})

# ---------------------------------------------------------------------------------------------------------------------
# recomputed: the per-tissue CPS contrasts of 3_1's relative test
def cps_contrasts(b: Book, D: str, min_cells: int):
    """Per distance exponent, cell type and tissue: (M_type - M_rest) . u, with M the mean share rows of the type's cells
    and of the tissue's other typed cells, and u = +1 / -1 the tissues' labels (3_1's group_tests, relative test;
    SORBET.reasoning.cell_niche_significance.sample_shares / sample_level_test with a reference). included: the tissue
    has at least min_cells cells of the type and of the rest. Returns the table and a note comparing the AUROC of the
    included values with 3_1's rel_auroc ('' if they agree)
    """
    from scipy.stats import rankdata
    z = b.npz(D, "reasoning", "embeddings", "idw_scores.npz")
    ag = z["anchor_graphs"].astype(str); u = 2 * z["anchor_values"].astype(np.float64) - 1
    index = {g: i for i, g in enumerate(ag)}
    cg = np.array([index.get(g, -1) for g in z["graphs"].astype(str)])
    key = pd.DataFrame({"graph": z["graphs"].astype(str), "cell": z["vertices"].astype(str)})
    types = key.merge(cell_types(b, D), on=["graph", "cell"], how="left").cell_type.fillna("unassigned").values
    def shares(share, mask):
        keep = (cg >= 0) & mask
        M = np.zeros((len(ag), share.shape[1])); n = np.bincount(cg[keep], minlength=len(ag))
        np.add.at(M, cg[keep], share[keep].astype(np.float64))
        return M / np.maximum(n, 1)[:, None], n
    ref = b.csv(D, "reasoning", "statistics", "idws_cell_types.csv").set_index(["p", "type"])
    out, off = [], []
    for p in z["p"]:
        share = z[f'share_p_{p:g}']
        for t in [t for t in sorted(set(types)) if t != "unassigned"]:
            Mt, nt = shares(share, types == t); Mr, nr = shares(share, (types != t) & (types != "unassigned"))
            e = np.round((Mt - Mr) @ u, 12); inc = (nt >= min_cells) & (nr >= min_cells)
            out.append(pd.DataFrame({"alpha": p, "cell_type": t, "graph": ag, "label": (u > 0).astype(int), "cells_of_type": nt,
                                     "other_typed_cells": nr, "cps_contrast": e, "included": inc.astype(int)}))
            y = u[inc] > 0
            if (p, t) in ref.index and np.isfinite(ref.loc[(p, t), "rel_auroc"]) and y.any() and (~y).any():
                au = (rankdata(e[inc])[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
                if abs(au - ref.loc[(p, t), "rel_auroc"]) > 5e-4: off.append(f'{t} alpha {p:g}: {au:.4f} vs {ref.loc[(p, t), "rel_auroc"]:.4f}')
    note = f'AUROC differs from idws_cell_types.csv for {"; ".join(off)}' if off else ""
    return pd.concat(out, ignore_index=True), note

# ---------------------------------------------------------------------------------------------------------------------
# recomputed from the runs: curves and per-split metrics (1_6's functions)
def performance_curves(b: Book, learning: dict, bins: int) -> dict:
    """Per dataset key: {"curves", "splits", "legend", "calibration"} tables of SORBET, the published methods and the
    permuted-label null, as 1_6 draws them (curve_stats: vertical average of the test folds' curves on 101-point grids,
    folds, seeds, then repeats; s.d. across repeats). Missing if no learning directory is there
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    R = module("1_6_report_performance.py"); S = R.S
    grid = rgrid = np.linspace(0, 1, 101)
    out = {}
    for ds, (name, L, key) in R.DATASETS.items():
        L = learning.get(ds, L)
        if not os.path.isdir(L): continue
        ref = S.collect(L, f'abl_{ds}_ref_f_s{{seed}}_C0.1', None, 0.5)
        if not ref: continue
        null = R.current_null_runs(S.collect(L, f'abl_{ds}_null_labels_f_s{{seed}}_C0.1', None, 0.5), "labels")
        todo = [("SORBET", "reference", ref)] + [(n, role, S.collect(L, pat, None, 0.5)) for n, role, pat in R.candidates(L, key, "", [], ds) if role == "published"]
        if null: todo.append(("Permuted labels", "null", null))
        cu, sp, lg, cal = [], [], [], []
        for m, role, data in todo:
            rdata, rref, note = S.pair(data, ref, 0.5)
            if not rdata: continue
            repeats = {r for _, r in rdata}
            graphs = sorted(set.intersection(*[set(v["oof"]) for v in rdata.values()]))
            st = R.curve_stats(rdata, repeats, graphs, grid, rgrid)
            for kind, x, xn, yn in (("roc", grid, "false_positive_rate", "true_positive_rate"), ("pr", rgrid, "recall", "precision")):
                cu.append(pd.DataFrame({"cohort": name, "method": m, "curve": kind, "x": x, "x_name": xn, "y_name": yn,
                                        "mean": st[kind], "sd_over_repeats": st[f'{kind}_sd']}))
            for (seed, rep), v in sorted(rdata.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
                for fold, (_, y, p) in v["raw"].items():
                    y, p = np.asarray(y), np.asarray(p)
                    two = len(set(y.tolist())) > 1
                    sp.append({"cohort": name, "method": m, "seed": seed, "repeat": rep, "fold": fold, "test_graphs": len(y), "positives": int(y.sum()),
                               "auroc": roc_auc_score(y, p) if two else np.nan, "average_precision": average_precision_score(y, p) if two else np.nan})
            pr = list(S.per_repeat(rdata, "auroc").values())
            lg.append({"cohort": name, "method": m, "role": role, "repeats": len(pr), "auroc_split_mean": float(np.mean(pr)),
                       "auroc_sd_over_repeats": float(np.std(pr, ddof=1)) if len(pr) > 1 else np.nan,
                       "average_precision_split_mean": float(st["ap"]), "average_precision_sd_over_repeats": float(st["ap_sd"]),
                       "prevalence": st["prevalence"], "pairing_note": note})
            if role != "null":
                rel = R.reliability(rdata, repeats, graphs, bins)
                cal.append(pd.DataFrame({"cohort": name, "method": m, "bins": bins, "mean_predicted": rel[:, 0], "observed_fraction": rel[:, 1],
                                         "wilson_lo": rel[:, 2], "wilson_hi": rel[:, 3], "graphs_in_bin": rel[:, 4]}))
        out[ds] = {"curves": pd.concat(cu, ignore_index=True), "splits": pd.DataFrame(sp), "legend": pd.DataFrame(lg), "calibration": pd.concat(cal, ignore_index=True)}
    if not out: raise Missing("no learning directory with reference runs (outputs/<D>/learning/; --learning_dir): run on the server")
    return out

def directions_curves(b: Book, learning_dir: str) -> pd.DataFrame:
    """Fig 4g: the split-mean ROC curve of each refit (5_9's split_mean_roc; every marker, sCCA, PCA, each random draw)
    """
    if not os.path.isdir(learning_dir): raise Missing(f'{learning_dir} not found: run on the server')
    N = module("5_9_scca_directions.py"); S = N.summarizer(); grid = np.linspace(0, 1, 101)
    models = b.csv("CosMx", "reasoning", "scca_directions", "directions.csv").model.tolist()
    out = []
    for row in ["ref"] + [f'proj_{m}' for m in models]:
        data = S.collect(learning_dir, f'scca_directions_cosmx_{row}_f_s{{seed}}_C*', None, 0.5)
        if not data: continue
        st = N.split_mean_roc(data, grid)
        out.append(pd.DataFrame({"model": "every marker" if row == "ref" else row.replace("proj_", ""), "false_positive_rate": grid,
                                 "true_positive_rate_mean": st["tpr"], "sd_over_repeats": st["tpr_sd"], "repeats": st["repeats"], "runs": st["runs"]}))
    if not out: raise Missing(f'no scca_directions_cosmx_* runs in {learning_dir}')
    return pd.concat(out, ignore_index=True)

# ---------------------------------------------------------------------------------------------------------------------
# main figures
def figure1(b, a, perf):
    S1 = "1_6_report_performance.py (curve_stats), from the runs' out-of-fold predictions"
    yield "d", lambda: b.add("Fig. 1", "d", "Fig1/Fig1d_roc_curves.csv", curve(perf, "cosmx", "roc"), "Mean ROC curve per method (101-point grid) and its s.d. across repeats", "outputs/CosMx/learning/", S1)
    yield "e", lambda: b.add("Fig. 1", "e", "Fig1/Fig1e_pr_curves.csv", curve(perf, "cosmx", "pr"), "Mean precision-recall curve per method and its s.d. across repeats", "outputs/CosMx/learning/", S1)
    yield "d, e", lambda: b.add("Fig. 1", "d, e", "Fig1/Fig1de_split_metrics.csv", need(perf, "cosmx")["splits"], "AUROC and average precision of every test fold (method, seed, repeat, fold)", "outputs/CosMx/learning/", S1)
    yield "d, e", lambda: b.add("Fig. 1", "d, e (legends)", "Fig1/Fig1de_legend_values.csv", need(perf, "cosmx")["legend"], "Split-mean AUROC and average precision with their s.d. across repeats; prevalence", "outputs/CosMx/learning/", S1)
    yield "f", lambda: b.add("Fig. 1", "f", "Fig1/Fig1f_cells.csv", cells(b, "CosMx", a.exemplars_cosmx), "Per cell of the four exemplar tissues: position, mean out-of-fold probability, subgraph weight",
                             "outputs/CosMx/heterogeneity/heterogeneity_cells.npz", "1_7_tissue_heterogeneity.py")
    yield "f", lambda: b.add("Fig. 1", "f (I, Gini, Mix.)", "Fig1/Fig1f_tissue_summaries.csv", tissues(b, "CosMx"), "Per tissue (all 47): label, best response, out-of-fold probability, Moran's I, Gini, mixing index",
                             "outputs/CosMx/heterogeneity/heterogeneity_graphs.csv", "1_7_tissue_heterogeneity.py")

def figure2(b, a, perf):
    St = "outputs/CosMx/reasoning/statistics/"
    yield "b", lambda: b.skip("Fig. 2", "b", "deposit", "UMAP of all cell niches colored by CPS z", "embeddings/cell_niche_embedding_dimred_coords.npz, idw_scores.npz", "2_3, 3_1")
    yield "c", lambda: b.add("Fig. 2", "c", "Fig2/Fig2c_cells.csv", with_xy(b, "CosMx", cps_cells(b, "CosMx", a.exemplars_cosmx, [ALPHA_MAIN["cosmx"]])),
                             "Per cell of the four exemplar tissues: position, CPS and CPS z (alpha 10), cell type", "embeddings/idw_scores.npz", "3_1_plot_idws_embeddings.py")
    yield "d", lambda: b.add("Fig. 2", "d", "Fig2/Fig2d_cps_by_cell_type.csv", b.csv("CosMx", "reasoning", "statistics", "idws_cell_types.csv").rename(columns={"p": "alpha"}),
                             "Per cell type and alpha: the within-tissue contrast (rel_*: Cliff's delta, permutation p, q) and the absolute test", St + "idws_cell_types.csv", "3_1_plot_idws_embeddings.py")
    def contrasts():
        d, note = cps_contrasts(b, "CosMx", a.min_cells)
        b.add("Fig. 2", "d (per tissue)", "Fig2/Fig2d_tissue_values.csv", d, "Per tissue, cell type and alpha: mean CPS contrast of the type's cells against the tissue's other cells",
              "embeddings/idw_scores.npz, statistics/cell_states_types.csv", "R_source_data.py (as 3_1's relative test)", note)
    yield "d", contrasts
    def pairs():
        d = b.csv("CosMx", "reasoning", "statistics", "neighbours_oe.csv")
        keep = d.hop.eq(1) & pd.Series(list(zip(d.center, d.neighbour)), index=d.index).isin(PRIMARY_PAIRS)
        b.add("Fig. 2", "e", "Fig2/Fig2e_neighbors_points.csv", d[keep], "Per tissue and follow-up pair (one hop): observed and expected neighbors, log2 ratio", St + "neighbours_oe.csv", "4_4_regions_and_neighbours.py")
        t = b.csv("CosMx", "reasoning", "statistics", "neighbours_tests.csv")
        b.add("Fig. 2", "e (tests)", "Fig2/Fig2e_neighbors_tests.csv", t[t.hop.eq(1) & t.primary.eq(1)], "The four pairs: enrichment (Wilcoxon) and label (Mann-Whitney) tests", St + "neighbours_tests.csv", "4_4_regions_and_neighbours.py")
        b.add("Fig. 2", "f", "Fig2/Fig2f_all_pairs.csv", t[t.hop.eq(1)], "Every center-neighbor pair at one hop: Cliff's delta with its interval, p and q", St + "neighbours_tests.csv", "4_4_regions_and_neighbours.py")
    yield "e, f", pairs
    def burden():
        s = b.csv("CosMx", "reasoning", "statistics", "idws_samples.csv").rename(columns={"p": "alpha", "sample": "graph"})
        s = s.merge(tissues(b, "CosMx")[["graph", "category", "oof_probability"]], on="graph", how="left").rename(columns={"category": "best_response", "frac_z_above_2": "responder_like_share"})
        b.add("Fig. 2", "g", "Fig2/Fig2g_responder_like_share.csv", s, "Per tissue and alpha: proportion of cells with CPS z > 2 (the panel uses alpha 10), best response", St + "idws_samples.csv", "3_1_plot_idws_embeddings.py")
        b.add("Fig. 2", "g (tests)", "Fig2/Fig2g_tests.csv", b.csv("CosMx", "reasoning", "statistics", "regions_tests.csv"), "Tests of the responder-like proportion (main test: SD against PD)", St + "regions_tests.csv", "4_4_regions_and_neighbours.py")
    yield "g", burden
    def regions():
        g = b.csv("CosMx", "reasoning", "statistics", "regions_graphs.csv"); col = f'region_cells_p{ALPHA_MAIN["cosmx"]}'
        shown = g[(g.label == 0) & (g[col] >= a.min_region_cells)]
        d = with_xy(b, "CosMx", cps_cells(b, "CosMx", shown.graph.tolist(), [ALPHA_MAIN["cosmx"]]))
        d["responder_like"] = (d[f'cps_z_alpha{ALPHA_MAIN["cosmx"]}'] > 2).astype(int)
        d = d.merge(shown[["graph", "category", "prob", col]].rename(columns={"category": "best_response", "prob": "oof_probability", col: "responder_like_cells"}), on="graph")
        n = d.groupby("graph").responder_like.sum(); bad = [g_ for g_, v in shown.set_index("graph")[col].items() if n[g_] != v]
        b.add("Fig. 2", "h", "Fig2/Fig2h_cells.csv", d, f'Per cell of the non-responder tissues with at least {a.min_region_cells} responder-like cells: position, CPS z, responder-like flag',
              "embeddings/idw_scores.npz, " + St + "regions_graphs.csv", "3_1, 4_4", f'cell counts differ from regions_graphs.csv for {", ".join(bad)}' if bad else "")
    yield "h", regions

def niche_tables(b, D, k, fig, folder, panels, letters={}):
    """The niche-type files shared by Fig 3 (CosMx), Fig 5f (CODEX) and the Supplementary TCN figures: yields the writers
    """
    St = f'outputs/{D}/reasoning/statistics/'
    def centroids():
        z = b.npz(D, "reasoning", "embeddings", "niches_types.npz")
        d = pd.DataFrame(z["centroids"], columns=z["features"].astype(str)); d.insert(0, "niche_type", [f'N{i}' for i in range(len(d))])
        b.add(fig, panels["centroids"], f'{folder}{letters.get("centroids", "")}_niche_centroids.csv', d, "Per niche type: the centroid, as the fraction of each cell type at each hop", "embeddings/niches_types.npz", "4_1_niches.py")
        c = niche_cells(b, D).groupby(["niche_type", "center_cell_type"]).size().rename("cells").reset_index()
        c["share_of_niche"] = c.cells / c.groupby("niche_type").cells.transform("sum")
        b.add(fig, panels["centers"], f'{folder}{letters.get("centers", "")}_center_types.csv', c, "Per niche type: the center cell types of its cells", "embeddings/niches_types.npz", "4_1_niches.py")
    yield named(f'{fig} {panels["centroids"]}', centroids)
    def abundance():
        r = b.csv(D, "reasoning", "statistics", "niche_response_types.csv")
        b.add(fig, panels["abundance"], f'{folder}{letters.get("abundance", "")}_niche_abundance.csv', r[r.family.isin(["abundance", "oe"])], "Per niche type and family (abundance; oe, observed / expected): Cliff's delta, interval, p, q", St + "niche_response_types.csv", "4_2_niche_response.py")
        z = b.npz(D, "reasoning", "embeddings", "niches_types.npz")
        n = niche_cells(b, D); K = z["centroids"].shape[0]; cols = [f'N{i}' for i in range(K)]
        obs = n.groupby(["graph", "niche_type"]).size().unstack(fill_value=0).reindex(index=z["graph_ids"].astype(str), columns=cols, fill_value=0)
        exp = pd.DataFrame(z["expected"], index=z["graph_ids"].astype(str), columns=cols)
        t = pd.DataFrame({"graph": np.repeat(obs.index.values, K), "label": np.repeat(z["labels"], K), "niche_type": np.tile(cols, len(obs)),
                          "cells": np.repeat(obs.sum(1).values, K), "observed_cells": obs.values.ravel(), "expected_cells": exp.values.ravel()})
        t["share_of_cells"] = t.observed_cells / t.cells
        b.add(fig, panels["abundance"] + " (per tissue)", f'{folder}{letters.get("abundance", "")}_tissue_values.csv', t, "Per tissue and niche type: cells, proportion of the tissue's cells, and the count expected from its cell types placed at random",
              "embeddings/niches_types.npz (niche, expected)", "4_1_niches.py")
    yield named(f'{fig} {panels["abundance"]}', abundance)
    if "composition" in panels:
        def composition():
            r = b.csv(D, "reasoning", "statistics", "niche_response_types.csv")
            b.add(fig, panels["composition"], f'{folder}{letters.get("composition", "")}_composition.csv', r[r.family == "composition"], "Per niche type and center cell type: Cliff's delta of the type's proportion among the niche's center cells, p, q", St + "niche_response_types.csv", "4_2_niche_response.py")
            b.add(fig, panels["composition"] + " (omnibus)", f'{folder}{letters.get("composition", "")}_composition_omnibus.csv', b.csv(D, "reasoning", "statistics", "niche_composition_types.csv"), "Per niche type: PERMANOVA pseudo-F, p, q, selection", St + "niche_composition_types.csv", "4_2_niche_response.py")
        yield named(f'{fig} {panels["composition"]}', composition)
    if "markers" in panels:
        def markers():
            b.add(fig, panels["markers"], f'{folder}{letters.get("markers", "")}_niche_markers.csv', b.csv(D, "reasoning", "statistics", "niche_markers_types.csv"), "Per group (niche type: center cell type) and marker: moderated t, p, q, q_bb", St + "niche_markers_types.csv", "4_3_niche_markers.py")
            b.add(fig, panels["markers"] + " (omnibus)", f'{folder}{letters.get("markers", "")}_niche_marker_groups.csv', b.csv(D, "reasoning", "statistics", "niche_markers_types_groups.csv"), "Per group: tissues, markers, permutation omnibus, selection", St + "niche_markers_types_groups.csv", "4_3_niche_markers.py")
        yield named(f'{fig} {panels["markers"]}', markers)
    if "enrichment" in panels:
        def enrichment():
            d = b.csv(D, "reasoning", "statistics", "niche_enrichment_types.csv")
            if not len(d): raise Missing(f'{St}niche_enrichment_types.csv has no rows')
            b.add(fig, panels["enrichment"], f'{folder}{letters.get("enrichment", "")}_enrichment.csv', d, "Per group and gene set: collection, size, NES, p, FDR, leading edge", St + "niche_enrichment_types.csv", "4_3_niche_markers.py")
        yield named(f'{fig} {panels["enrichment"]}', enrichment)

def figure3(b, a, perf):
    for fn in niche_tables(b, "CosMx", "cosmx", "Fig. 3", "Fig3/Fig3", {"centroids": "b (left)", "centers": "b (right)", "abundance": "c", "composition": "d", "markers": "e", "enrichment": "f"},
                           {"centroids": "b", "centers": "b", "abundance": "c", "composition": "d", "markers": "e", "enrichment": "f"}):
        yield "b-f", fn
    yield "g", lambda: b.add("Fig. 3", "g", "Fig3/Fig3g_cells.csv", with_xy(b, "CosMx", niche_cells(b, "CosMx", a.exemplars_cosmx)),
                             "Per cell of the four exemplar tissues: position, center cell type, niche type (CPS z: Fig2c_cells.csv; probability: Fig1f_cells.csv)", "embeddings/niches_types.npz", "4_1_niches.py")

def scca_tables(b, D, fig, folder, panels, letters={}):
    """The sCCA spatial files shared by Fig 4 and the Supplementary scca_spatial figures: yields the writers
    """
    St = f'outputs/{D}/reasoning/statistics/'
    yield named(f'{fig} {panels["moran"]}', lambda: b.add(fig, panels["moran"], f'{folder}{letters.get("moran", "")}_moran.csv', b.csv(D, "reasoning", "statistics", "scca_moran.csv"), "Per component and tissue (scope graph) and pooled (scope overall): Moran's I of the cell-side variate, and I expected from the cell-type layout", St + "scca_moran.csv", "5_8_scca_spatial_character.py"))
    yield named(f'{fig} {panels["correlogram"]}', lambda: b.add(fig, panels["correlogram"], f'{folder}{letters.get("correlogram", "")}_correlogram.csv', b.csv(D, "reasoning", "statistics", "scca_correlogram.csv"), "Per component, tissue and lag: graph distance, Moran's I, domain size", St + "scca_correlogram.csv", "5_8_scca_spatial_character.py"))
    yield named(f'{fig} {panels["hotspots"]}', lambda: b.add(fig, panels["hotspots"], f'{folder}{letters.get("hotspots", "")}_hotspot_shares.csv', b.csv(D, "reasoning", "statistics", "scca_lisa.csv"), "Per component and tissue: proportion of cells in positive-pole hotspots, negative-pole hotspots and spatial outliers", St + "scca_lisa.csv", "5_8_scca_spatial_character.py"))
    yield named(f'{fig} {panels["hotspots"]} (tests)', lambda: b.add(fig, panels["hotspots"] + " (tests)", f'{folder}{letters.get("hotspots", "")}_spatial_tests.csv', b.csv(D, "reasoning", "statistics", "scca_spatial_tests.csv"), "Label tests of the hotspot proportions, outliers, Moran's I and domain sizes", St + "scca_spatial_tests.csv", "5_8_scca_spatial_character.py"))

def figure4(b, a, perf):
    St = "outputs/CosMx/reasoning/statistics/"
    yield "b", lambda: b.add("Fig. 4", "b (gene sets)", "Fig4/Fig4b_gene_sets.csv", b.csv("CosMx", "reasoning", "statistics", "scca_component_sets.csv"), "Per pole and gene set: NES, q against the gene null (q) and the spatial null (q_scca)", St + "scca_component_sets.csv", "5_7_scca_component_summary.py")
    yield "b", lambda: b.add("Fig. 4", "b (categories)", "Fig4/Fig4b_categories.csv", b.csv("CosMx", "reasoning", "statistics", "scca_component_categories.csv"), "Per pole and gene category: genes in the pole and the panel, observed / expected ratio, p, q", St + "scca_component_categories.csv", "5_7_scca_component_summary.py")
    yield "b", lambda: b.add("Fig. 4", "b (carried by)", "Fig4/Fig4b_cell_types.csv", b.csv("CosMx", "reasoning", "statistics", "scca_component_cells.csv"), "Per component and cell type (or niche type): mean within-tissue score in s.d.", St + "scca_component_cells.csv", "5_7_scca_component_summary.py")
    yield "b", lambda: b.add("Fig. 4", "b (names)", "Fig4/Fig4b_poles.csv", b.csv("CosMx", "reasoning", "statistics", "scca_component_summary.csv"), "Per pole: assigned name and rule, technical flag, top genes", St + "scca_component_summary.csv", "5_7_scca_component_summary.py")
    for fn in scca_tables(b, "CosMx", "Fig. 4", "Fig4/Fig4", {"moran": "c", "correlogram": "e", "hotspots": "f"}, {"moran": "c", "correlogram": "e", "hotspots": "f"}): yield "c, e, f", fn
    yield "d", lambda: b.add("Fig. 4", "d", "Fig4/Fig4d_cells.csv", with_xy(b, "CosMx", hotspot_cells(b, "CosMx", [a.hotspot_tissue], kept_components(b, "CosMx"))),
                             "Per cell of the partial-response exemplar: position and local Moran class per component", St + "scca_lisa.npz", "5_8_scca_spatial_character.py")
    yield "g", lambda: b.add("Fig. 4", "g", "Fig4/Fig4g_roc_curves.csv", directions_curves(b, a.learning.get("cosmx", os.path.join(a.outputs, "CosMx", "learning"))),
                             "Mean ROC curve of each refit (every marker, sCCA, PCA, each random draw) and its s.d. across repeats", "outputs/CosMx/learning/ (scca_directions_cosmx_*)", "5_9_scca_directions.py (split_mean_roc)")
    yield "g", lambda: b.add("Fig. 4", "g (legend)", "Fig4/Fig4g_auroc.csv", b.csv("CosMx", "reasoning", "scca_directions", "scca_directions.csv"), "Per input set: split-mean AUROC, s.d., pooled AUROC with its interval", "outputs/CosMx/reasoning/scca_directions/scca_directions.csv", "5_9_scca_directions.py")

def figure5(b, a, perf):
    S1 = "1_6_report_performance.py (curve_stats), from the runs' out-of-fold predictions"
    for ds, D, pn in (("imc", "IMC", "a"), ("codex", "CODEX", "b")):
        yield pn, (lambda ds=ds, D=D, pn=pn: b.add("Fig. 5", pn, f'Fig5/Fig5{pn}_roc_pr_curves.csv', need(perf, ds)["curves"], "Mean ROC and precision-recall curves per method and their s.d. across repeats", f'outputs/{D}/learning/', S1))
        yield pn, (lambda ds=ds, D=D, pn=pn: b.add("Fig. 5", pn, f'Fig5/Fig5{pn}_split_metrics.csv', need(perf, ds)["splits"], "AUROC and average precision of every test fold", f'outputs/{D}/learning/', S1))
        yield pn, (lambda ds=ds, D=D, pn=pn: b.add("Fig. 5", pn + " (legends)", f'Fig5/Fig5{pn}_legend_values.csv', need(perf, ds)["legend"], "Split-mean AUROC and average precision with their s.d. across repeats", f'outputs/{D}/learning/', S1))
    yield "c", lambda: b.add("Fig. 5", "c", "Fig5/Fig5c_ladder.csv", b.csv("report", "figure5", "ladder_imc.csv"),
                             "NSCLC, per model: what it keeps of the tissue, split-mean AUROC, s.e. over repeats (sensitivity rows: recomputed from the runs; se_source) and p with its test (sensitivity and control rows)",
                             "outputs/report/performance.csv, ablation_forest.csv, controls.csv", "figures/fig5c_hypothesis_ladder.py")
    yield "d", lambda: b.add("Fig. 5", "d (niche types)", "Fig5/Fig5d_niche_cells.csv", with_xy(b, "IMC", niche_cells(b, "IMC", a.exemplars_imc)),
                             "NSCLC, per cell of the two exemplar ROIs: position, center cell type, niche type", "embeddings/niches_types.npz", "4_1_niches.py (maps: 4_5_niche_maps.py)")
    yield "d", lambda: b.add("Fig. 5", "d (out of fold)", "Fig5/Fig5d_cells.csv", cells(b, "IMC", a.exemplars_imc),
                             "NSCLC, per cell of the two exemplar ROIs: position, mean out-of-fold probability, subgraph weight", "outputs/IMC/heterogeneity/heterogeneity_cells.npz", "1_7_tissue_heterogeneity.py")
    yield "e", lambda: b.add("Fig. 5", "e", "Fig5/Fig5e_scca_cell_types.csv", b.csv("IMC", "reasoning", "statistics", "scca_component_cells.csv"), "NSCLC, per component and cell type: mean within-tissue score in s.d.", "outputs/IMC/reasoning/statistics/scca_component_cells.csv", "5_7_scca_component_summary.py")
    yield "e", lambda: b.add("Fig. 5", "e (names)", "Fig5/Fig5e_poles.csv", b.csv("IMC", "reasoning", "statistics", "scca_component_summary.csv"), "NSCLC, per pole: assigned name, top markers", "outputs/IMC/reasoning/statistics/scca_component_summary.csv", "5_7_scca_component_summary.py")
    for fn in niche_tables(b, "CODEX", "codex", "Fig. 5", "Fig5/Fig5f", {"centroids": "f (niche types)", "centers": "f (right)", "abundance": "f (left)"}): yield "f", fn
    yield "g", lambda: b.add("Fig. 5", "g", "Fig5/Fig5g_cells.csv", with_xy(b, "CODEX", niche_cells(b, "CODEX", a.exemplars_codex)), "CRC, per cell of the three patients: position, center cell type, niche type", "embeddings/niches_types.npz", "4_1_niches.py")
    yield "h", lambda: b.add("Fig. 5", "h", "Fig5/Fig5h_cells.csv", cells(b, "CODEX", a.exemplars_codex), "CRC, per cell of the three patients: position, mean out-of-fold probability, subgraph weight", "outputs/CODEX/heterogeneity/heterogeneity_cells.npz", "1_7_tissue_heterogeneity.py")

def table1(b, a, perf):
    def classification():
        d = b.csv("report", "performance.csv"); d = d[d.role.isin(["reference", "published"])].copy()
        best = d[d.role == "published"].groupby("dataset").auroc.transform("max")
        d["best_published"] = 0; d.loc[best.index, "best_published"] = (d.loc[best.index, "auroc"] == best).astype(int)
        b.add("Table 1", "classification rows", "Table1/Table1_classification.csv", d, "SORBET and the published methods per cohort: every reported metric with its s.e. or interval; best_published marks the method named in the table",
              "outputs/report/performance.csv", "1_6_report_performance.py")
    yield "classification", classification
    yield "reasoning", lambda: b.skip("Table 1", "reasoning rows", "see Fig2d, Fig3c, Fig3d, Fig4b, Fig5e, Fig5f files, SuppMethods/cps_diagnostic_<cohort> and Supplementary Tables cps_sample_cosmx, cps_sample_imc, cps_sample_codex, evidence_niche_cosmx, evidence_niche_imc and evidence_niche_codex", "The leading pattern of each reasoning analysis is read from the panel files of Figs 2-5 and the per-cohort Supplementary tables")

# ---------------------------------------------------------------------------------------------------------------------
# Supplementary figures and tables
def copy(b, display, panel, rel, parts, description, script, keep=None):
    def fn():
        d = b.csv(*parts)
        b.add(display, panel, rel, d if keep is None else keep(d), description, os.path.join("outputs", *parts), script)
    return named(f'{display} {panel}'.strip(), fn)

def supp_figures(b, a, perf):
    F = "SuppFigs/"; R = ("report",)
    yield lambda: b.skip("Supplementary Fig. design", "", "no data", "Schematic of the study design")
    # CosMx cohort and QC (0_preprocess_cosmx_summary.py): the cell accounting (panel g) and the survival summary (panel d);
    # panels a-c are patient-level clinical values (left out, as the covariates elsewhere unless --clinical_covariates);
    # e, f and h-j are distributions and images of the raw cells
    Q = ("CosMx", "qc")
    yield copy(b, "Supplementary Note (CosMx cohort); Supplementary Fig. qc", "cell accounting; c", F + "qc/cohort_accounting.csv", Q + ("cohort_accounting.csv",),
               "Per run and in total, over the analysed and all FOVs: segmented cells, cells removed by the crop and by the minimum counts (in either order), kept, in the graphs, isolated", "0_preprocess_cosmx_summary.py")
    yield copy(b, "Supplementary Fig. cohort", "d", F + "qc/pfs_km.csv", Q + ("pfs_km.csv",),
               "Progression-free survival by response group: patients, progressions, censored, Kaplan-Meier median (days) with its Brookmeyer-Crowley 95% CI, and the log-rank p", "0_preprocess_cosmx_summary.py")
    yield copy(b, "Supplementary Fig. clinical", "", F + "clinical/clinical_cosmx.csv", R + ("clinical_cosmx.csv",), "Per patient: label, out-of-fold probability, slide, best response (the clinical covariates only with --clinical_covariates)", "1_8_clinical_confounding.py")
    S1 = "1_6_report_performance.py (curve_stats / reliability), from the runs' out-of-fold predictions"
    for D, k, _ in COHORTS:
        yield named(f'Supplementary Fig. rocpr {k}', lambda D=D, k=k: b.add("Supplementary Fig. rocpr", k, f'{F}rocpr/roc_pr_curves_{k}.csv', need(perf, k)["curves"], "Mean ROC and precision-recall curves per method and their s.d. across repeats", f'outputs/{D}/learning/', S1))
        yield named(f'Supplementary Fig. rocpr {k} (legends)', lambda D=D, k=k: b.add("Supplementary Fig. rocpr", k + " (legends)", f'{F}rocpr/legend_values_{k}.csv', need(perf, k)["legend"], "Split-mean AUROC and average precision with their s.d. across repeats", f'outputs/{D}/learning/', S1))
        yield named(f'Supplementary Fig. calibration {k}', lambda D=D, k=k: b.add("Supplementary Fig. calibration", k, f'{F}calibration/calibration_bins_{k}.csv', need(perf, k)["calibration"], f'Per method and bin ({a.cal_bins} equal-width bins of the pooled out-of-fold probabilities): mean predicted, observed fraction, Wilson 95% interval', f'outputs/{D}/learning/', S1))
    yield copy(b, "Supplementary Figs. forest1, forest2", "", F + "forest/ablation_forest.csv", R + ("ablation_forest.csv",), "Per variant and cohort: AUROC, difference from the reference with its interval, p, wins / ties / losses", "1_10_ablation_figure.py")
    yield copy(b, "Supplementary Fig. overfitting", "", F + "overfitting/overfitting.csv", R + ("overfitting.csv",), "Per variant: training and test AUROC and log loss, their gap, parameters", "1_9_overfitting.py")
    yield copy(b, "Supplementary Fig. signal_location", "", F + "signal_location/signal_location.csv", R + ("signal_location.csv",), "Per cohort and label: median Moran's I of the subgraph logits, Cliff's delta, q (per tissue: the heterogeneity files)", "1_11_signal_location.py")
    def scca_fit():
        b.add("Supplementary Fig. scca_fit", "", F + "scca_fit/scca_fit.csv", pd.concat([b.csv(D, "reasoning", "statistics", "scca_null.csv").assign(cohort=n) for D, _, n in COHORTS], ignore_index=True),
              "Per cohort and component: held-out and in-sample canonical correlation, spatial permutation null, fold stability, kept", "outputs/<D>/reasoning/statistics/scca_null.csv", "5_2_fit_sparse_cca_combined.py, 5_6_scca_fit_report.py")
        b.add("Supplementary Fig. scca_fit", "sparsity", F + "scca_fit/scca_cv.csv", pd.concat([b.csv(D, "reasoning", "statistics", "scca_cv.csv").assign(cohort=n) for D, _, n in COHORTS], ignore_index=True),
              "Per cohort and penalty pair: cross-validated canonical correlation and non-zero weights", "outputs/<D>/reasoning/statistics/scca_cv.csv", "5_1_fit_sparse_cca_cv.py")
    yield named("Supplementary Fig. scca_fit", scca_fit)
    for D, k, name in COHORTS:
        H, St, tag = (D, "heterogeneity"), (D, "reasoning", "statistics"), f'_{k}'
        yield copy(b, f'Supplementary Fig. heterogeneity{tag}', "per tissue", f'{F}heterogeneity{tag}/heterogeneity_graphs.csv', H + ("heterogeneity_graphs.csv",), "Per tissue: out-of-fold probability, logit spread, mixing, Moran's I, effective subgraphs and cells, Gini", "1_7_tissue_heterogeneity.py")
        yield copy(b, f'Supplementary Fig. heterogeneity{tag}', "per unit", f'{F}heterogeneity{tag}/heterogeneity_units.csv', H + ("heterogeneity_units.csv",), "Per patient unit: the same summaries", "1_7_tissue_heterogeneity.py")
        yield copy(b, f'Supplementary Fig. heterogeneity{tag}', "tests", f'{F}heterogeneity{tag}/heterogeneity_tests.csv', H + ("heterogeneity_tests.csv",), "Label and class tests of the summaries", "1_7_tissue_heterogeneity.py")
        yield (lambda k=k: b.skip(f'Supplementary Fig. atlas_oof_{k}', "", "deposit", "Out-of-fold subgraph probabilities of every tissue, per cell", "heterogeneity/heterogeneity_cells.npz", "1_7"))
        yield copy(b, f'Supplementary Fig. representation{tag}', "a (explained variance)", f'{F}representation{tag}/explained_variance.csv', St + ("subgraph_pca_explained_variance.csv",),
                   "Per principal component of the map's patches: eigenvalue, explained variance ratio, cumulative, the 95th percentile of the parallel-analysis null (eigenvalue and ratio), kept", "2_3_plot_cell_subgraph_embeddings.py")
        yield (lambda k=k: b.skip(f'Supplementary Fig. representation_{k}', "UMAPs", "deposit", "UMAPs of the subgraph embeddings and the cell niches", "embeddings/*_dimred_coords.npz", "2_3"))
        yield (lambda k=k: b.skip(f'Supplementary Figs. cps_sweep_{k}, cps_atlas_{k}', "", "deposit", "CPS z of every cell on the UMAP and on every tissue, per alpha", "embeddings/idw_scores.npz", "3_1, 3_2"))
        for f, desc in (("idws_cell_types", "Per cell type and alpha: absolute and within-tissue (rel_*) tests"), ("idws_niche_types", "Per niche type and alpha: the same tests"),
                        ("idws_samples", "Per tissue and alpha: mean CPS, mean z, proportions with |z| > 2, excess"), ("idws_sample_level", "Per alpha: AUROC of the tissues' excess, permutation p")):
            yield copy(b, f'Supplementary Fig. cps_types{tag}', f, f'{F}cps_types{tag}/{f.replace("idws", "cps")}.csv', St + (f + ".csv",), desc, "3_1_plot_idws_embeddings.py")
        # the CPS without the linear-layer weights and the TCN gene-set enrichment are melanoma-only SI items (si_dataset_block.tex
        # \ifcosmx): the sensitivity run is CosMx's (REPRODUCE stage 3), and 4_3 runs GSEA for gene panels only
        for f in (("idws_cell_types_standardized", "idws_niche_types_standardized") if k == "cosmx" else ()):
            yield copy(b, f'Supplementary Fig. cps_sensitivity{tag}', f, f'{F}cps_sensitivity{tag}/{f.replace("idws", "cps").replace("standardized", "no_head_weights")}.csv', St + (f + ".csv",),
                       "The same tests on the representation without the classification layer's weights", "3_1_plot_idws_embeddings.py --tag _standardized")
        tcn_panels = {"centroids": "niche types", "centers": "center types", "abundance": "abundance", "composition": "composition", "markers": "markers",
                      **({"enrichment": "enrichment"} if k == "cosmx" else {})}
        for fn in niche_tables(b, D, k, f'Supplementary Figs. tcn_types{tag}, tcn_composition{tag}' + (f', tcn_enrichment{tag}' if k == "cosmx" else ''), f'{F}tcn{tag}/tcn',
                               tcn_panels): yield fn
        yield copy(b, f'Supplementary Fig. scca_null{tag}', "", f'{F}scca_null{tag}/scca_null.csv', St + ("scca_null.csv",), "Per component: held-out canonical correlation against the spatial permutation null, stability, kept", "5_2_fit_sparse_cca_combined.py")
        yield (lambda k=k: b.skip(f'Supplementary Fig. scca_maps_{k}', "", "deposit", "Cell-side variate of every component on the tissues, per cell", "statistics/scca_variates.npz", "5_3"))
        for fn in scca_tables(b, D, f'Supplementary Fig. scca_spatial{tag}', f'{F}scca_spatial{tag}/scca', {"moran": "Moran's I", "correlogram": "correlograms", "hotspots": "hotspots"}): yield fn
        for f, desc in (("attribution_markers", "Per marker: linear-layer weight and mean contribution per hop block"), ("attribution_graph_blocks", "Per tissue: contribution of each hop block"),
                        ("attribution_stability", "Stability of the attributions over the cross-validation fits"), ("attribution_stability_markers", "Per marker: stability over the fits"),
                        ("marker_concordance", "Per pair of marker readouts: Spearman correlation, top-k overlap, sign agreement")):
            yield copy(b, f'Supplementary Fig. attributions{tag}', f, f'{F}attributions{tag}/{f}.csv', St + (f + ".csv",), desc, "3_4, 3_5, 5_5")
    St = ("CosMx", "reasoning", "statistics")
    yield copy(b, "Supplementary Fig. neighbours_cosmx", "per tissue", F + "neighbours_cosmx/neighbours_oe.csv", St + ("neighbours_oe.csv",), "Per tissue, hop and center-neighbor pair: observed and expected neighbors, log2 ratio", "4_4_regions_and_neighbours.py")
    yield copy(b, "Supplementary Fig. neighbours_cosmx", "tests", F + "neighbours_cosmx/neighbours_tests.csv", St + ("neighbours_tests.csv",), "Per hop and pair: enrichment and label tests", "4_4_regions_and_neighbours.py")
    yield copy(b, "Supplementary Fig. regions_cosmx", "per tissue", F + "regions_cosmx/regions_graphs.csv", St + ("regions_graphs.csv",), "Per tissue: responder-like cells and their proportion per alpha, their weight proportion and contribution, the prediction with and without them", "4_4_regions_and_neighbours.py")
    yield copy(b, "Supplementary Fig. regions_cosmx", "tests", F + "regions_cosmx/regions_tests.csv", St + ("regions_tests.csv",), "Tests of the responder-like proportion and its effect on the predictions", "4_4_regions_and_neighbours.py")
    yield copy(b, "Supplementary Fig. scca_enrichment_cosmx", "", F + "scca_enrichment_cosmx/scca_enrichment.csv", St + ("scca_enrichment.csv",), "Per component and gene set: enrichment on the cell-side loadings", "5_4_scca_gene_set_enrichment.py")
    def other_hotspots():
        gs = [g for g in a.exemplars_cosmx if g != a.hotspot_tissue]
        b.add("Supplementary Fig. scca_spatial_cosmx", "hotspot maps", F + "scca_spatial_cosmx/scca_hotspot_cells.csv", with_xy(b, "CosMx", hotspot_cells(b, "CosMx", gs, kept_components(b, "CosMx"))),
              "Per cell of the other three exemplar tissues: position and local Moran class per component", "outputs/CosMx/reasoning/statistics/scca_lisa.npz", "5_8_scca_spatial_character.py")
    yield named("Supplementary Fig. scca_spatial_cosmx hotspot maps", other_hotspots)

# Supplementary table label -> (stage output, script); <D> / <k>: one file per cohort
SUPP_TABLES = [
    ("datasets", "report/datasets.csv", "R_reproducibility_tables"), ("settings", "report/settings.csv", "R_reproducibility_tables"), ("software", "report/software.csv", "R_reproducibility_tables"), ("r_packages", "report/r_packages.csv", "R_reproducibility_tables"),
    ("statistics", "report/statistics_registry.csv", "R_reproducibility_tables"), ("panel_<k>", "report/panel_<k>.csv", "R_reproducibility_tables"),
    ("clinical", "report/clinical_table1_cosmx.csv", "1_8"), ("clinical_adjusted", "report/clinical_adjusted_cosmx.csv", "1_8"), ("clinical_batch", "report/clinical_batch_cosmx.csv", "1_8"),
    ("performance_all_rows (performance, roc_comparison, uncertainty_calibration, operating_points, graph_contribution)", "report/performance.csv", "1_6"),
    ("controls", "report/controls.csv", "1_6"), ("ablation_ladder", "report/ablation_forest.csv", "1_3, 1_10"), ("holdout_cosmx", "report/holdout_cosmx_summary.csv", "1_4_cosmx_slide_holdout.sh"),
    ("holdout_cosmx_per_slide (holdout_cosmx: the test 5612 / 5619 columns)", "report/holdout_cosmx_per_slide.csv", "1_4_cosmx_slide_holdout.sh"),
    ("overfitting", "report/overfitting.csv", "1_9"), ("signal_location", "report/signal_location.csv", "1_11"),
    ("heterogeneity_<k>", "<D>/heterogeneity/heterogeneity_tests.csv", "1_7"), ("partition_variance_<k>", "<D>/heterogeneity/variance/variance_summary.csv", "1_13"),
    ("power_summary", "report/power_summary.csv", "1_12"), ("power_comparisons", "report/power_comparisons.csv", "1_12"),
    ("cell_states_<k>", "<D>/reasoning/statistics/cell_states_types_summary.csv", "4_0"), ("cps_sample_<k>", "<D>/reasoning/statistics/idws_sample_level.csv", "3_1"),
    ("cps_cell_types_<k>", "<D>/reasoning/statistics/idws_cell_types.csv", "3_1"), ("cps_niche_types_<k>", "<D>/reasoning/statistics/idws_niche_types.csv", "3_1"),
    ("cps_oof_<k>", "<D>/reasoning/statistics/cps_out_of_fold.csv", "3_7"),
    ("cps_sensitivity_cosmx", "CosMx/reasoning/statistics/idws_cell_types_standardized.csv", "3_1"), ("exemplars_cosmx", "CosMx/reasoning/statistics/idws_exemplars.csv", "4_4"),
    ("neighbours_cosmx", "CosMx/reasoning/statistics/neighbours_tests.csv", "4_4"), ("regions_cosmx", "CosMx/reasoning/statistics/regions_tests.csv", "4_4"),
    ("robustness_cosmx", "CosMx/reasoning/statistics/robustness.csv", "4_4"), ("mixed_evidence_cosmx", "CosMx/reasoning/statistics/mixed_evidence_tests.csv", "4_6"),
    ("mixed_evidence_cosmx_states", "CosMx/reasoning/statistics/mixed_evidence_states.csv", "4_6"), ("mixed_evidence_cosmx_graphs", "CosMx/reasoning/statistics/mixed_evidence_graphs.csv", "4_6"),
    ("islands_cosmx", "CosMx/reasoning/statistics/islands_tests.csv", "4_6"), ("continuum_cosmx", "CosMx/reasoning/statistics/continuum_tests.csv", "4_6"),
    ("continuum_cosmx_graphs", "CosMx/reasoning/statistics/continuum_graphs.csv", "4_6"), ("prediction_classes_cosmx", "CosMx/reasoning/statistics/prediction_classes_tests.csv", "4_6"),
    ("tcn_abundance_<k>", "<D>/reasoning/statistics/niche_response_types.csv", "4_2"), ("tcn_composition_<k>", "<D>/reasoning/statistics/niche_composition_types.csv", "4_2"),
    ("tcn_marker_groups_<k>", "<D>/reasoning/statistics/niche_markers_types_groups.csv", "4_3"),
    ("scca_selection_<k>", "<D>/reasoning/statistics/scca_null.csv", "5_2"), ("scca_loadings_<k>", "<D>/reasoning/statistics/scca_loadings_x.csv", "5_3"),
    ("scca_response_<k>", "<D>/reasoning/statistics/scca_response.csv", "5_3"), ("scca_components_<k>", "<D>/reasoning/statistics/scca_component_summary.csv", "5_7"),
    ("scca_spatial_<k>", "<D>/reasoning/statistics/scca_spatial_tests.csv", "5_8"), ("scca_spatial_<k>_moran", "<D>/reasoning/statistics/scca_moran.csv", "5_8"),
    ("scca_directions_cosmx", "CosMx/reasoning/scca_directions/scca_directions.csv", "5_9"), ("scca_directions_cosmx_comparison", "CosMx/reasoning/scca_directions/scca_directions_comparison.csv", "5_9"),
    ("marker_concordance_<k>", "<D>/reasoning/statistics/marker_concordance.csv", "5_5"),
    ("evidence_niche_<k>", "<D>/reasoning/statistics/evidence_by_niche_types.csv", "4_8"),
    ("tcn_markers_<k>", "<D>/reasoning/statistics/niche_markers_types.csv", "4_3"),  # every cohort (2026-12-20): the marker tests behind tcn_marker_groups_<k>
    ("core_scores_codex", "CODEX/reasoning/statistics/core_scores.csv", "4_10"), ("core_tests_codex", "CODEX/reasoning/statistics/core_tests.csv", "4_10"),
]

# the data behind statements of the Methods and Supplementary Methods that have no table of their own (2026-12-20: the
# CPS diagnostic, formerly an IMC-only Supplementary Table, now per cohort; the TCN families and the K stability, formerly
# Supplementary Tables, dissolved into the Methods and the TCN tables)
_CPS = "The data behind a statement of the Supplementary Methods (secondary analyses: does the CPS map keep the model's score?)"
SUPP_METHODS = [
    ("cps_diagnostic_<k>", "<D>/reasoning/statistics/cps_diagnostic_summary.csv", "3_6", _CPS, "Supplementary Methods (CPS analysis)", "<k>"),
    ("cps_diagnostic_<k>_tissues", "<D>/reasoning/statistics/cps_diagnostic_tissues.csv", "3_6", _CPS, "Supplementary Methods (CPS analysis)", "<k>, per tissue"),
    ("tcn_families_<k>", "<D>/reasoning/statistics/niche_response_types_families.csv", "4_2",
     "The TCN test families: discoveries per family against the permuted-label null and across the k-means seeds (summarized in the TCN Supplementary Tables)",
     "Methods 4.6.3; Supplementary Tables tcn_abundance_<k>, tcn_composition_<k> and tcn_marker_groups_<k>", "<k>, test families"),
    ("tcn_stability_<k>", "<D>/reasoning/statistics/niche_stability_types.csv", "4_1",
     "The stability of the TCN clustering per number of niche types K (adjusted Rand index across seeds; the choice of K in Methods 4.6.3)", "Methods 4.6.3", "<k>, number of niche types"),
    ("evidence_scca_<k>", "<D>/reasoning/statistics/evidence_scca_alignment.csv", "4_8",
     "The within-tissue correlation of each sCCA component score with the out-of-fold score, by label and in the core niche type (formerly an IMC-only Supplementary Table)",
     "Supplementary Methods (out-of-fold evidence by niche type)", "<k>, sCCA components"),
]

def supp_methods(b, a, perf):
    # display, panel: where the statement is made (Supplementary labels become numbers in the index, see si_display)
    for label, src, script, desc, display, panel in SUPP_METHODS:
        for D, k, _ in COHORTS:
            lab, s = label.replace("<k>", k), src.replace("<D>", D)
            yield copy(b, display.replace("<k>", k), panel.replace("<k>", k), f'SuppMethods/{lab}.csv', tuple(s.split("/")), desc, script)

def supp_tables(b, a, perf):
    for label, src, script in SUPP_TABLES:
        for D, k, _ in (COHORTS if "<k>" in label else COHORTS[:1]):
            lab, s = label.replace("<k>", k), src.replace("<D>", D).replace("<k>", k)
            name = lab.split(" ")[0]
            yield copy(b, f'Supplementary Table {lab}', "", f'SuppTables/{name}.csv', tuple(s.split("/")), "The table the typeset table is built from (every column; the typeset table shows a selection)", script)

# ---------------------------------------------------------------------------------------------------------------------
def need(perf, ds):
    if isinstance(perf, Missing): raise perf
    if ds not in perf: raise Missing(f'no reference runs of {ds} in its learning directory')
    return perf[ds]

def curve(perf, ds, kind):
    d = need(perf, ds)["curves"]; d = d[d.curve == kind]
    return d.rename(columns={"x": d.x_name.iloc[0], "mean": d.y_name.iloc[0] + "_mean"}).drop(columns=["curve", "x_name", "y_name"])

README = """Source Data.

README.csv lists every display item and panel with its file, columns, the analysis output it comes from and the script
that produced that output. Rows with status "deposit" are per-cell quantities of every tissue (UMAPs, tissue atlases):
they are in the data deposit named in the Data availability statement, not here. Rows with status "no data" are
schematics or images. Supplementary figures and tables are given by their numbers in the Supplementary Information;
a file that holds further rows or columns of a table, or data shown elsewhere, names the item that shows it.

Identifiers. graph: the tissue (melanoma: slide and field of view, one per patient; NSCLC: region of interest, one per
patient; CRC: patient, four cores). cell: the cell identifier within the tissue, as in Supplementary Data 4.
label: 1 = responder (melanoma), durable clinical benefit (NSCLC), Crohn's-like reaction (CRC); 0 = non-responder, no
durable benefit, diffuse inflammatory infiltrate. alpha (p in some column names): the distance exponent of the Cell
Phenotypes Similarity (CPS) score. q: Benjamini-Hochberg unless the column says otherwise (q_bb: Benjamini-Bogomolov).
Positions (x, y) are in micrometers.
"""

def clinical_note(index, included):
    """The README paragraph on the patient-level clinical covariates: which files hold them, or that none does."""
    names = ", ".join(c for c in CLINICAL if c != "patient")
    if not included:
        return f"\nClinical covariates. The patient-level clinical covariates of the melanoma cohort ({names}) are not included.\n"
    files = [r["file"] for _, r in index.iterrows() if r.get("file") and any(c in str(r["columns"]).split("; ") for c in CLINICAL)]
    files = sorted(set(files))
    return ("\nClinical covariates. The de-identified clinical covariates of the melanoma patients (" + names + ") are included, "
            "in " + (", ".join(files) if files else "no file") + ". patient is the row number of the de-identified patient table. "
            "They are the covariates of Supplementary Table 3 and of the clinical-subgroup analyses.\n")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out_dir", default="outputs/source_data")
    p.add_argument("--learning_dir", nargs='*', default=[], help="DATASET=PATH overrides of the learning directories (imc, cosmx, codex; default outputs/<D>/learning/)")
    p.add_argument("--exemplars_cosmx", nargs='+', default=["run_5612_fov_25", "run_5612_fov_6", "run_5612_fov_26", "run_5612_fov_23"], help="The tissues of Figs 1f, 2c, 3g (PD, SD, PR, CR)")
    p.add_argument("--hotspot_tissue", default="run_5612_fov_26", help="The tissue of Fig 4d")
    p.add_argument("--exemplars_imc", nargs='+', default=["ROI009_S08_8134", "ROI002_S10_16106"], help="The ROIs of Fig 5d (DCB, NDB): the correctly classified tissues nearest their label's median tumor-core proportion")
    p.add_argument("--exemplars_codex", nargs='+', default=["patient_7_label_0", "patient_13_label_1", "patient_17_label_1"], help="The patients of Figs 5g, h")
    p.add_argument("--min_cells", type=int, default=20, help="3_1's --min_cells (cells of a type and of the rest for a tissue to enter the CPS contrast)")
    p.add_argument("--min_region_cells", type=int, default=20, help="Responder-like cells for a non-responder tissue to be drawn in Fig 2h")
    p.add_argument("--cal_bins", type=int, default=5, help="Bins of the reliability diagram in the supplement")
    p.add_argument("--clinical_covariates", action="store_true", help="Keep the patient-level clinical covariates (" + ", ".join(CLINICAL) + ")")
    p.add_argument("--schema", default=SCHEMA_FILE, help="The approved columns per file (an allowlist; a table with another column stops the build)")
    p.add_argument("--write_schema", action="store_true", help="Draft mode: write this build's files and columns (without the clinical covariates) "
                   "to --schema, merged over the entries already there, and print what changed. Nothing is published; review the "
                   "printed changes, then build again")
    p.add_argument("--strict", action="store_true", help="Fail if any item could not be written from the outputs")
    p.add_argument("--no_zip", action="store_true")
    p.add_argument("--allow_partial", action="store_true", help="Let a build with items not written (inputs missing on this machine) replace "
                   "a release that holds files the build lacks (default: stop and keep that release)")
    a = p.parse_args(argv)
    a.learning = dict(x.split('=', 1) for x in a.learning_dir)
    publish(a)


def build_tree(a, root):
    b = Book(str(root), a.outputs, a.clinical_covariates, None if a.write_schema else load_schema(a.schema))
    try: perf = performance_curves(b, {k: v for k, v in a.learning.items()} | {k: os.path.join(a.outputs, D, "learning") for D, k, _ in COHORTS if k not in a.learning}, a.cal_bins)
    except Missing as e: perf = e; print(f'curves: {e}')
    failed = []
    def run(name, fn):
        name = getattr(fn, "label", name)
        try: fn()
        except Missing as e: # inputs not on this machine (or an analysis not run for the cohort): listed, not an error
            b.skip(name, "", f'not written: {e}', ""); failed.append((f'{name}: {e}', False))
        except Exception as e: # an unexpected error in one item must not hide the others; it is reported and fails the run
            b.skip(name, "", f'error: {type(e).__name__}: {e}', ""); failed.append((f'{name}: {type(e).__name__}: {e}', True)); traceback.print_exc()
    for name, items in (("Fig. 1", figure1), ("Fig. 2", figure2), ("Fig. 3", figure3), ("Fig. 4", figure4), ("Fig. 5", figure5), ("Table 1", table1)):
        for panel, fn in items(b, a, perf): run(f'{name} {panel}', fn)
    for fn in supp_figures(b, a, perf): run("Supplementary figure", fn)
    for fn in supp_tables(b, a, perf): run("Supplementary table", fn)
    for fn in supp_methods(b, a, perf): run("Supplementary Methods", fn)
    index = pd.DataFrame(b.rows)
    si_numbers, si_unresolved = load_si_numbers(), set()
    if si_numbers:
        for c in ("display_item", "status"): index[c] = [si_display(v, si_numbers, si_unresolved) for v in index[c]]
        if si_unresolved: print("WARN: Supplementary labels without a number in " + SI_NUMBERS_FILE + " (kept as labels): " + ", ".join(sorted(si_unresolved)))
    else: print("WARN: " + SI_NUMBERS_FILE + " not found: the index names the Supplementary items by label, not by number")
    index.to_csv(os.path.join(root, "README.csv"), index=False)
    with open(os.path.join(root, "README.txt"), "w") as f: f.write(README + clinical_note(index, a.clinical_covariates))
    written = index[index.status.str.startswith("written")]
    print(f'Staged Source Data: {written.file.nunique()} files ({int(pd.to_numeric(written.drop_duplicates("file").rows).sum()):,} rows), '
          f'{(index.status == "deposit").sum()} items left to the deposit, {(index.status == "no data").sum()} without data, {len(failed)} not written')
    for f, err in failed: print('  error -' if err else '  not written -', f)
    if a.write_schema: # draft the allowlist from this build and stop before anything is published
        old = load_schema(a.schema) if os.path.exists(a.schema) else {}
        new = dict(old)
        for row in b.rows:
            if row["file"] and str(row["status"]).startswith("written"):
                new[row["file"]] = [c for c in row["columns"].split("; ") if c not in CLINICAL]
        for f in sorted(new):
            gained, lost = [c for c in new[f] if c not in old.get(f, [])], [c for c in old.get(f, []) if c not in new[f]]
            if f not in old: print(f'  schema: new file {f}: {", ".join(new[f])}')
            elif gained or lost: print(f'  schema: {f}: ' + '; '.join(x for x in (gained and "added " + ", ".join(gained), lost and "removed " + ", ".join(lost)) if x))
        note = json.load(open(a.schema)).get("_comment", []) if os.path.exists(a.schema) else []
        with open(a.schema, "w") as f: json.dump({"_comment": note, "files": dict(sorted(new.items()))}, f, indent=1)
        sys.exit(f'wrote the schema {a.schema} ({len(new)} files); nothing published. Review the changes printed above, then build again')
    errors = [f for f, err in failed if err or a.strict]
    if errors: sys.exit(f'{len(errors)} item(s) failed' + (" (--strict)" if a.strict else ""))
    a.not_written = len(failed) # for publish: a partial build must not silently replace a fuller release

    expected = set(written.file) | {"README.csv", "README.txt"}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError(f"Source Data index mismatch (missing {sorted(expected - actual)}, extra {sorted(actual - expected)})")
    return expected


def build_archive(stage, files):
    archive = shutil.make_archive(str(stage / "Source_Data"), "zip", stage, "Source Data")
    with ZipFile(archive) as bundle:
        members = [entry for entry in bundle.infolist() if not entry.is_dir()]
        expected = {f"Source Data/{name}" for name in files}
        if len(members) != len(expected) or {entry.filename for entry in members} != expected:
            raise ValueError("Source Data ZIP does not contain the indexed files")
        for entry in members:
            with bundle.open(entry) as archived, (stage / entry.filename).open("rb") as original:
                # Reading to EOF also verifies the ZIP member's CRC.
                while True:
                    chunk = archived.read(1024 * 1024)
                    if chunk != original.read(1024 * 1024):
                        raise ValueError(f"Source Data ZIP differs from the staged file {entry.filename}")
                    if not chunk:
                        break


def finish_publication(destination, pending, stage):
    """Restore the old tree if interrupted before commit, then retire the transaction."""
    live = destination / "Source Data"
    incoming = pending / "Source Data"
    previous = pending / "previous-tree"
    # The last rename commits the release. A ZIP still here means its live predecessor is intact.
    # Move the incoming tree back first so recovery can itself be interrupted and retried.
    if not incoming.exists() and (pending / "Source_Data.zip").exists():
        os.replace(live, incoming)
    if incoming.exists() and previous.exists():
        os.replace(previous, live)
    os.replace(pending, stage)


def publish(a):
    destination = Path(a.out_dir).resolve()
    work = destination / ".source-data-build"
    work.mkdir(parents=True, exist_ok=True)
    stage = work / "staging"
    pending = work / "publishing"
    live = destination / "Source Data"
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # All renames stay on the destination filesystem. Only the publishing directory
        # can contain the previous release after an interrupted swap.
        if pending.exists():
            finish_publication(destination, pending, stage)
        if stage.exists():
            shutil.rmtree(stage)
        if live.is_symlink() or (live.exists() and not live.is_dir()):
            raise ValueError(f"Expected a release directory at {live}")
        (stage / "Source Data").mkdir(parents=True)
        try:
            files = build_tree(a, stage / "Source Data")
            if getattr(a, "not_written", 0) and live.is_dir() and not a.allow_partial:
                # e.g. a build on a machine without the learning directories over the bundle built on the server
                lost = sorted({q.relative_to(live).as_posix() for q in live.rglob("*") if q.is_file()} - set(files))
                if lost:
                    sys.exit(f'{a.not_written} item(s) not written, and the release at {live} holds {len(lost)} file(s) this build lacks '
                             f'(e.g. {lost[0]}): the release is kept. Build where the inputs are, or pass --allow_partial to replace it')
            if not a.no_zip:
                build_archive(stage, files)
            os.replace(stage, pending)
            try:
                if live.exists():
                    os.replace(live, pending / "previous-tree")
                os.replace(pending / "Source Data", live)
                if not a.no_zip:
                    os.replace(pending / "Source_Data.zip", destination / "Source_Data.zip")
            finally:
                finish_publication(destination, pending, stage)
        finally:
            if stage.exists():
                try:
                    shutil.rmtree(stage)
                except OSError as e:
                    print(f"Could not clean {stage} ({e}). Cleanup will be retried on the next run.", file=sys.stderr)
    print("wrote", live)
    if not a.no_zip:
        print("wrote", destination / "Source_Data.zip")
    elif (destination / "Source_Data.zip").exists():
        print(f'note: --no_zip left the earlier {destination / "Source_Data.zip"} beside the new directory; it is not this build')


if __name__ == "__main__":
    main()
