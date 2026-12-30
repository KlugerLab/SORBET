"""Final check of outputs/: every expected file of the full pipeline run is there, reads, and agrees with the
other outputs. Read-only: nothing is fitted, moved or written except the check table (--csv).

Run it last, after R_supplementary_data.py and R_source_data.py. It works on a copy of outputs/ without the learning
directories (those are checked only when present; 1_5_check_runs.py checks the jobs themselves).

Checks, per section (stage):
    files        each expected file exists and is not empty; figures as .png and .svg (and .pdf where the script writes
                 one) with valid headers; .csv, .json and .npz files parse; per-graph figure directories hold one
                 figure per graph (named by graph id) or at least the documented number
    values       in every CSV: p / q / FDR columns within [0, 1] and AUROC columns within [0, 1]; no table without rows
    consistency  per cohort, the same graphs (and count) in every per-graph table and figure directory, as many as
                 report/datasets.csv lists; labels and cell counts as in datasets.csv; the cohort definition (graphs,
                 labels, cells) as in the paper; the sCCA kept components the same in the selection, null, summary,
                 loadings plots and graph table; 5_7's fingerprint matches the sCCA model and summary (as 5_8 requires); panels as long as datasets.csv's markers; the hold-out tables aligned
    bundles      Supplementary Data 1-5 (their CSVs and row counts) and Source Data (README.csv statuses, each written
                 file present with its row count, no file outside the index, the ZIP identical to the tree), and each
                 bundle newer than the outputs it reads
    privacy      no identifier column (CPID, MRN, names, birth dates) and no CPID value in any CSV; Source Data holds
                 no patient-level clinical column unless --clinical_covariates
    learning     (only where outputs/<DS>/learning/ exists) the reference runs: 5 seeds x 10 repeats, 5 folds each
    unexpected   files that no step of the run book writes (left from an earlier or removed analysis), OS junk and
                 gpu_pool.sh job claims (WARN; listed in full in <csv>_unexpected.csv). The learning directories
                 (learning/, learning_slides/) are not scanned

Statuses: FAIL (missing, unreadable, out of range or inconsistent), WARN (unexpected or stale files), SKIP (not
checkable here, e.g. no learning directory), PASS. The key values (reference AUROC, kept sCCA components, map PCs, ...)
are printed for comparison with the text. Exit status 1 on any FAIL (--strict: also on WARN).

Usage (from the repository root):
    python3 scripts/R_check_outputs.py [--outputs outputs] [--datasets imc cosmx codex] [--csv logs/check_outputs.csv]
                                       [--strict] [--clinical_covariates] [--verbose]
"""
import argparse, glob, io, json, os, re, sys, time, zipfile, zlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# --- the cohorts
COHORTS = {  # key: (directory, datasets.csv name, label names 0 / 1, IDWS power of the maps)
    "imc": ("IMC", "IMC (NSCLC)", ("NDB", "DCB"), 5),
    "cosmx": ("CosMx", "CosMx (melanoma)", ("Non-responder", "Responder"), 10),
    "codex": ("CODEX", "CODEX (CRC)", ("DII", "CLR"), 10),
}
PAPER = {  # the cohort definitions reported in the paper (graphs, label 1, label 0, cells)
    "imc": (29, 11, 18, 36081), "cosmx": (47, 20, 27, 75160), "codex": (35, 17, 18, 256926)}
SEEDS, REPEATS, FOLDS = 5, 10, 5  # the reference runs
NICHE_SEEDS = (1, 2, 3, 4)  # 4_1 / 4_2 / 4_3 --tag _seed<s>
CLINICAL_FALLBACK = ["sex", "age", "race", "stage", "mutation", "treatment", "prior_icb", "specimen", "patient"]
ID_COLUMNS = re.compile(r"(^|_)(cpid|mrn|dob|date_of_birth|birth_date|patient_name|first_name|last_name|accession|"
                        r"surgical_path|medical_record)(_|$)", re.I)
CPID_VALUE = re.compile(r"\bCPID", re.I)
P_COLUMN = re.compile(r"(^|_)(p|q|pvalue|fdr)(_|$)")
P_POWER_FILES = re.compile(r"^(idws_|mixed_evidence_|cps_out_of_fold)")  # their column p is the CPS exponent (IDWS power), not a p-value
P_COUNT = re.compile(r"^(discoveries|n_|count)|_with_(p|q)$")  # counts of q < threshold, not q-values
AUROC_COLUMN = re.compile(r"auroc")
AUROC_NOT_A_VALUE = re.compile(r"((^|_)d_|delta|minus|gap|(^|_)s[de](_|$)|rank|step|diff|below|above|in_random|^p_|_p$|_q$|"
                               r"vs_every|splits|draws|_n$)")
EMPTY_OK = [re.compile(r"reasoning/statistics/niche_stability_types_seed\d+\.csv$")]  # no rows by design: the seed runs of 4_1 pass --stability_ks without values

def fig(name, pdf=False):
    return [f"{name}.png", f"{name}.svg"] + ([f"{name}.pdf"] if pdf else [])

def slug(label):
    return label.lower().replace("-", "_").replace(" ", "_")


# --- the expected files
def report_files():
    """outputs/report/ (stage 1 reports, R_reproducibility_tables, 1_8, 1_12, 1_4 hold-out, 5_6, figure helpers), relative to outputs/"""
    f = []
    f3 = ["ablation_forest_data", "ablation_forest_graph", "ablation_forest_model", "ablation_forest_patches",
          "ablation_forest_training", "overfitting", "overfitting_codex", "overfitting_cosmx", "overfitting_imc",
          "pr_codex", "pr_cosmx", "pr_curves", "pr_imc", "roc_codex", "roc_cosmx", "roc_curves", "roc_imc", "roc_pr_codex",
          "roc_pr_cosmx", "roc_pr_grid", "roc_pr_imc", "scca_fit_grid", "signal_location"]
    f3 += [f"calibration_curves_bins{b}{s}" for b in (5, 10, 20) for s in ("", "_sorbet")]
    for n in f3: f += fig(n, pdf=True)
    f += fig("clinical_cosmx")
    f += ["ablation_forest.csv", "batch_labels_cosmx.csv", "cell_accounting.csv", "clinical_adjusted_cosmx.csv",
          "clinical_batch_cosmx.csv", "clinical_cosmx.csv", "clinical_table1_cosmx.csv", "controls.csv", "datasets.csv",
          "diagnostics_citrus_cosmx.csv", "diagnostics_citrus_imc.csv", "diagnostics_heist.csv", "diagnostics_runs.csv", "diagnostics_splits.csv", "holdout_cosmx_per_slide.csv",
          "holdout_cosmx_summary.csv", "overfitting.csv", "panel_codex.csv", "panel_cosmx.csv", "panel_imc.csv",
          "performance.csv", "pip_freeze.txt", "power_comparisons.csv", "power_summary.csv", "r_packages.csv",
          "settings.csv", "signal_location.csv", "software.csv", "statistics_registry.csv", "training_records_index.csv",
          "training_records_summary.csv"]
    f += [f"table_{t}.tex" for t in ("clinical_cosmx", "controls", "datasets", "graph_contribution", "operating_points",
                                     "overfitting", "performance", "roc_comparison", "settings", "statistics",
                                     "supplementary", "uncertainty_calibration")]
    bars = ["idws", "idws_z", "label_delta", "moderated_t", "nes", "nes_label", "probability", "readout_weight",
            "sequential", "signed"]
    for b in bars:
        for o in ("vertical", "horizontal"): f += fig(f"colorbars/{b}_{o}", pdf=True)
    for o in ("vertical", "horizontal"): f += fig(f"colorbars/codex/probability_{o}", pdf=True)
    f += fig("figure1/heterogeneity_panel", pdf=True)
    for d in ("codex", "cosmx", "imc"): f += [f"figure5/ladder_{d}.csv"] + fig(f"figure5/ladder_{d}")  # figures/fig5c_hypothesis_ladder
    f += fig("idws_null_example/run_5612_fov_23_p10", pdf=True)
    panels = ["1_tissue", "1_tissue_cell_types", "1_tissue_cell_types_legend", "2_knn_graph", "3_partition",
              "4_subgraph_predictions", "4_subgraph_predictions_mean", "5_graph_prediction", "overview"]
    for g in ("run_5619_fov_12", "run_5612_fov_25", "run_5612_fov_6", "run_5612_fov_26", "run_5612_fov_23"):
        for pnl in panels: f += fig(f"overview/{g}/{pnl}", pdf=True)
        f.append(f"overview/{g}/example.json")
    return ["report/" + x for x in f]

def cohort_files(k, n_kept):
    """outputs/<DS>/ (1_7, 1_13, stages 2-5, CosMx QC and 5_9), relative to outputs/; n_kept: kept sCCA components"""
    D, _, labels, P = COHORTS[k]
    f = []
    # 1_7, 1_13
    H = f"{D}/heterogeneity"
    f += [f"{H}/heterogeneity_{x}" for x in ("cells.npz", "graphs.csv", "tests.csv", "units.csv")]
    for n in ["by_label", "maps", "patches", "scatter"] + [f"grid_{slug(l)}" for l in labels]: f += fig(f"{H}/plots/heterogeneity_{n}")
    f += [f"{H}/variance/variance_{x}.csv" for x in ("graphs", "runs", "summary")]
    R = f"{D}/reasoning"
    # stage 2: 2_2, 2_3, 2_1, 3_4, 3_5
    f += [f"{R}/embeddings/{x}.npz" for x in ("cell_embeddings", "cell_niche_embedding_dimred_coords", "idw_scores",
                                              "niches_types", "sg_embeddings", "subgraph_embedding_dimred_coords")]
    f += [f"{R}/embeddings/niches_types_seed{s}.npz" for s in NICHE_SEEDS]
    f += [f"{R}/models/{x}" for x in ("combined_model.pt", "scca_cv.json", "scca_model.p", "scca_selection.json",
                                      "scca_stability.json", "scca_stats.npz")]
    plots = ["attribution_marker_blocks", "attribution_stability", "attribution_top_markers",
             "subgraph_map_umap_parameter_sweep", "subgraph_pca_explained_variance_ratio", "subgraph_pca_top_k_components"]
    plots += [f"{e}_umap_k_{u}" for e in ("cell_niche", "subgraph") for u in (5, 10, 15, 25, 50)]
    # stage 3: 3_1, 3_2
    idws = ["idws_distance_diagnostic", "idws_relative_niches", "idws_relative_types", "idws_sample_auroc", "idws_umap_sweep",
            "idws_z_umap_sweep"] + [f"idws_z_umap_{p}" for p in (1, 2, 5, 10)]
    plots += idws + [f"idw_z_p{P}_{slug(l)}_subset" for l in labels]
    # stage 4: 4_1, 4_2, 4_3 (and the seeds), 5_5
    for tag in [""] + [f"_seed{s}" for s in NICHE_SEEDS]:
        plots += [f"niche_{x}_types{tag}" for x in ("composition", "markers", "response", "types")]
    plots += ["marker_concordance"]
    # stage 5: 5_1 - 5_8
    C = range(1, n_kept + 1)
    plots += ["scca_component_summary", "scca_correlogram", "scca_cv", "scca_hotspots", "scca_model_fit", "scca_moran", "scca_null"]
    plots += [f"scca_loadings_C{c}" for c in C] + [f"scca_categories_{x}_C{c}" for x in ("function", "lineage") for c in C]
    stats = ["attribution_columns.csv", "attribution_graph_blocks.csv", "attribution_graphs.npz", "attribution_markers.csv",
             "attribution_patch_blocks.npz", "attribution_stability.csv", "attribution_stability_markers.csv",
             "cell_states_types.csv", "cell_states_types_summary.csv", "cps_out_of_fold.csv", "idws_cell_types.csv", "idws_niche_types.csv",
             "idws_sample_level.csv", "idws_samples.csv", "marker_concordance.csv", "marker_concordance_scores.csv",
             "marker_overlap_scca.csv", "niche_seeds_matching_types.csv", "niche_seeds_summary_types.csv",
             "niche_seeds_tests_types.csv", "scca_component_categories.csv", "scca_component_cells.csv",
             "scca_component_summary.csv", "scca_correlogram.csv", "scca_cv.csv", "scca_fold_loadings.npz", "scca_graphs.csv",
             "scca_head_alignment.csv", "scca_lisa.csv", "scca_lisa.npz", "scca_loadings_x.csv", "scca_loadings_y.csv",
             "scca_moran.csv", "scca_null.csv", "scca_null.npz", "scca_response.csv", "scca_spatial_tests.csv",
             "scca_structure.npz", "scca_variates.npz", "subgraph_pca_explained_variance.csv", "table_marker_concordance.tex",
             "scca_component_summary_provenance.json", "evidence_by_niche_types.csv", "evidence_scca_alignment.csv"]  # ... 4_8
    for tag in [""] + [f"_seed{s}" for s in NICHE_SEEDS]:
        stats += [f"niche_{x}_types{tag}.csv" for x in ("composition", "readout", "stability", "types")]
        stats += [f"niche_markers_types{tag}{x}.csv" for x in ("", "_groups", "_null")]
        stats += [f"niche_response_types{tag}{x}.csv" for x in ("", "_families")]
    stats += ["cps_diagnostic_summary.csv", "cps_diagnostic_tissues.csv"]  # 3_6, every cohort (2026-12-20)
    plots += ["niche_maps_types"]  # 4_5 (the chosen tissues of Figs. 3g and 5d,g)
    if k == "imc":
        stats += ["cell_states_types_gates.csv"]  # 4_0 --gates
    if k == "codex":
        stats += ["core_scores.csv", "core_tests.csv"]  # 4_10
    if k in ("cosmx", "codex"):  # 5_4 gene sets, 5_7 --drop_technical
        stats += ["scca_component_sets.csv", "scca_enrichment.csv"]
        plots += ["scca_component_summary_main", "scca_enrichment/summary_dotplot"]
        plots += [f"scca_enrichment/{x}_C{c}" for x in ("bars_X", "genes_X", "leading_edge_X", "running_X", "x_vs_y") for c in C]
    if k == "cosmx":  # 3_1 --tag _standardized, 4_3 gene sets, 4_4, 4_6, 5_8 --maps, 5_9
        f.append(f"{R}/embeddings/idw_scores_standardized.npz")
        plots += [f"{x}_standardized" for x in idws] + ["idws_exemplars", "neighbours_primary", "regions_burden",
                                                         "regions_impact", "regions_maps", "scca_directions", "scca_hotspot_maps"]
        plots += [f"neighbours_delta_hop{h}" for h in (1, 2, 3)]
        plots += [f"niche_enrichment_types{t}" for t in [""] + [f"_seed{s}" for s in NICHE_SEEDS]]
        stats += [f"idws_{x}_standardized.csv" for x in ("cell_types", "niche_types", "sample_level", "samples")]
        stats += [f"niche_enrichment_types{t}.csv" for t in [""] + [f"_seed{s}" for s in NICHE_SEEDS]]
        stats += [f"{x}.csv" for x in ("continuum_graphs", "continuum_tests", "idws_exemplars", "islands_graphs",
                                       "islands_reference", "islands_tests", "mixed_evidence_graphs", "mixed_evidence_states",
                                       "mixed_evidence_tests", "neighbours_oe", "neighbours_tests", "prediction_classes_tests",
                                       "regions_graphs", "regions_states", "regions_tests", "robustness",
                                       "state_location_NK", "state_location_NK_tissues")]  # ... 4_9 --state NK
        S = f"{R}/scca_directions"
        f += [f"{S}/{x}.csv" for x in ["directions", "proj_pca", "proj_scca", "scca_directions", "scca_directions_comparison"]
              + [f"proj_random_{i}" for i in range(10)]]
        Q = f"{D}/qc"
        f += [f"{Q}/cohort_accounting.csv", f"{Q}/pfs_km.csv"]
        for n in ("a_age", "b_stage", "c_response", "d_pfs", "e_counts_per_cell", "f_negative_probes_per_cell",
                  "g_filtering_steps", "h_fov18_excluded", "i_fov23_excluded", "j_fov10_fov15_replicates"):
            f += fig(f"{Q}/qc_{n}")
    for n in plots: f += fig(f"{R}/plots/{n}")
    f += [f"{R}/statistics/{x}" for x in stats]
    return f

def graph_dirs(k):
    """Per-graph figure directories: (directory, formats, rule); rule 'all' = one figure per graph of the cohort,
    an int = at least that many graphs (a chosen subset)"""
    D, _, _, P = COHORTS[k]
    out = [(f"{D}/heterogeneity/plots/maps", ("png", "svg"), "all"),
           (f"{D}/heterogeneity/plots/maps_probability", ("png",), "all"),
           (f"{D}/heterogeneity/plots/maps_weight_vs_uniform", ("png",), "all"),
           (f"{D}/reasoning/plots/per_graph_z_p{P}", ("png", "svg"), "all"),
           (f"{D}/reasoning/plots/cell_scores", ("png", "svg"), 1),
           (f"{D}/reasoning/plots/scca_maps", ("png", "svg"), 1)]
    if k == "cosmx": out.append((f"{D}/reasoning/plots/niche_maps_types", ("png", "svg"), 4))
    if k == "codex": out.append((f"{D}/reasoning/plots/niche_maps_types", ("png", "svg"), 3))
    if k == "imc": out.append((f"{D}/reasoning/plots/niche_maps_types", ("png", "svg"), 2))
    return out

# files written next to the expected ones by the drivers (logs of a run), matched on the path relative to outputs/
EXTRA_OK = [re.compile(r"CosMx/reasoning/scca_directions/ablation/(jobs\.txt|scca_directions_cosmx_\w+\.log|scca_directions_cosmx_summary\.csv)$"),
            re.compile(r"source_data/\.source-data-build/lock$"),  # R_source_data.py's build lock (kept by design)
            re.compile(r"(IMC|CosMx|CODEX)/reasoning/statistics/cps_oof_parts/\w+_r\d+_s\d+\.npz$")]  # 3_7 --part, merged by --merge


# --- the checker
class Checker:
    def __init__(self, outputs, datasets, clinical_covariates=False, verbose=False):
        self.o, self.ds, self.clinical_ok, self.verbose = outputs, datasets, clinical_covariates, verbose
        self.rows, self.values, self.cache, self.unexpected = [], [], {}, {}

    def add(self, section, dataset, item, status, detail=""):
        self.rows.append({"section": section, "dataset": dataset, "item": item, "status": status, "detail": detail})

    def path(self, rel):
        return os.path.join(self.o, rel)

    def csv(self, rel, **kw):
        if rel not in self.cache:
            try: self.cache[rel] = pd.read_csv(self.path(rel), low_memory=False, **kw)
            except Exception as e: self.cache[rel] = e
        return self.cache[rel]

    def table(self, section, dataset, rel):
        """The table, or None after a FAIL"""
        d = self.csv(rel) if os.path.isfile(self.path(rel)) else FileNotFoundError("missing")
        if isinstance(d, Exception):
            self.add(section, dataset, rel, "FAIL", f"cannot read: {d}"); return None
        return d

    # files ---------------------------------------------------------------------------------------------------------
    def read_check(self, rel):
        """'' when the file reads as its type, else the problem"""
        fp = self.path(rel)
        if not os.path.isfile(fp): return "missing"
        if os.path.getsize(fp) == 0: return "empty file"
        ext = rel.rsplit(".", 1)[-1]
        try:
            if ext == "png":
                with open(fp, "rb") as h:
                    if h.read(8) != b"\x89PNG\r\n\x1a\n": return "not a PNG"
            elif ext == "pdf":
                with open(fp, "rb") as h:
                    if not h.read(5).startswith(b"%PDF"): return "not a PDF"
            elif ext == "svg":
                with open(fp, "rb") as h:
                    if b"<svg" not in h.read(4096): return "not an SVG"
            elif ext == "csv":
                d = self.csv(rel)
                if isinstance(d, Exception): return f"cannot read: {d}"
                if not len(d) and not any(x.search(rel) for x in EMPTY_OK): return "no rows"
            elif ext == "json":
                with open(fp) as h: json.load(h)
            elif ext == "npz":
                with np.load(fp, allow_pickle=False) as z:
                    if not len(z.files): return "no arrays"
        except Exception as e:
            return f"cannot read: {type(e).__name__}: {e}"
        return ""

    def check_files(self, section, dataset, files):
        bad = [(r, self.read_check(r)) for r in files]
        bad = [(r, m) for r, m in bad if m]
        for r, m in bad: self.add(section, dataset, r, "FAIL", m)
        self.add(section, dataset, f"{len(files)} expected files", "PASS" if not bad else "FAIL",
                 f"{len(files) - len(bad)} / {len(files)} present and readable")
        return {r for r in files}

    def check_graph_dir(self, dataset, d, formats, rule, graphs):
        fp = self.path(d)
        if not os.path.isdir(fp):
            self.add("files", dataset, d + "/", "FAIL", "missing directory"); return
        by = defaultdict(set)
        for f in os.listdir(fp):
            stem, _, ext = f.rpartition(".")
            by[stem].add(ext)
        incomplete = sorted(s for s, e in by.items() if not set(formats) <= e)
        bad = [f"{s}.{e}" for s in by for e in formats if e in by[s] and self.read_check(f"{d}/{s}.{e}")]
        stems = set(by)
        problems = []
        if rule == "all":
            if graphs is not None:
                if stems - graphs: problems.append(f"{len(stems - graphs)} not a graph of the cohort: {sorted(stems - graphs)[:3]}")
                if graphs - stems: problems.append(f"{len(graphs - stems)} graphs without a figure: {sorted(graphs - stems)[:3]}")
        elif len(stems) < rule: problems.append(f"{len(stems)} graphs, expected at least {rule}")
        elif graphs is not None and stems - graphs: problems.append(f"not graphs of the cohort: {sorted(stems - graphs)[:3]}")
        if incomplete: problems.append(f"{len(incomplete)} without every format ({'/'.join(formats)}): {incomplete[:3]}")
        if bad: problems.append(f"unreadable: {bad[:3]}")
        self.add("files", dataset, d + "/", "FAIL" if problems else "PASS", "; ".join(problems) or f"{len(stems)} graphs x {'/'.join(formats)}")

    # values --------------------------------------------------------------------------------------------------------
    def check_values(self, rel):
        d = self.csv(rel)
        if isinstance(d, Exception) or not len(d): return
        name = os.path.basename(rel)
        out = []
        for c in d.columns:
            col = str(c)
            is_p = bool(P_COLUMN.search(col)) and not P_COUNT.search(col) and not (col == "p" and P_POWER_FILES.match(name))
            is_auc = bool(AUROC_COLUMN.search(col)) and not AUROC_NOT_A_VALUE.search(col)
            if not (is_p or is_auc): continue
            v = pd.to_numeric(d[c], errors="coerce")
            if v.notna().sum() == 0: continue
            bad = ((v < -1e-9) | (v > 1 + 1e-9)).sum()
            if bad: out.append(f"{col}: {bad} value(s) outside [0, 1] (range {v.min():.3g} to {v.max():.3g})")
        if out: self.add("values", self.dataset_of(rel), rel, "FAIL", "; ".join(out))
        return not out

    def dataset_of(self, rel):
        top = rel.split("/")[0]
        return next((k for k, v in COHORTS.items() if v[0] == top), "all")

    # privacy -------------------------------------------------------------------------------------------------------
    def check_identifiers(self, rel, d=None):
        d = self.csv(rel) if d is None else d
        if isinstance(d, Exception): return []
        found = [f"column {c}" for c in d.columns if ID_COLUMNS.search(str(c))]
        for c in d.columns:
            if d[c].dtype == object and d[c].astype(str).str.contains(CPID_VALUE).any(): found.append(f"CPID value in {c}")
        return found


def cohort_definition(ch):
    """report/datasets.csv: the graphs, labels and cells of each cohort; {key: row} of the checked cohorts"""
    rel = "report/datasets.csv"
    d = ch.table("consistency", "all", rel)
    out = {}
    if d is None: return out
    for k in ch.ds:
        r = d[d.dataset == COHORTS[k][1]]
        if len(r) != 1:
            ch.add("consistency", k, rel, "FAIL", f"{len(r)} rows for {COHORTS[k][1]}"); continue
        r = r.iloc[0]; out[k] = r
        got = (int(r.graphs), int(r.label_1), int(r.label_0), int(r.cells))
        ok = got == PAPER[k] and r.graphs == r.label_1 + r.label_0
        ch.add("consistency", k, "cohort definition (graphs, label 1, label 0, cells)", "PASS" if ok else "FAIL",
               f"{got}" + ("" if ok else f"; the paper: {PAPER[k]}"))
    return out

def graph_sets(ch, k, ds_row):
    """The graphs of every per-graph table of the cohort agree with each other and datasets.csv"""
    D = COHORTS[k][0]
    S = f"{D}/reasoning/statistics"
    sources = [(f"{D}/heterogeneity/heterogeneity_graphs.csv", "graph"), (f"{D}/heterogeneity/variance/variance_graphs.csv", "graph"),
               (f"{S}/attribution_graph_blocks.csv", "graph"), (f"{S}/scca_graphs.csv", "graph"),
               (f"{S}/niche_readout_types.csv", "unit"), (f"{S}/cell_states_types.csv", "graph"), (f"{S}/idws_samples.csv", "sample")]
    if k == "cosmx":
        sources += [("report/clinical_cosmx.csv", "graph"), ("report/batch_labels_cosmx.csv", "graph"),
                    (f"{S}/regions_graphs.csv", "graph"), (f"{S}/idws_exemplars.csv", "graph"), (f"{S}/continuum_graphs.csv", "graph")]
    sets = {}
    for rel, col in sources:
        d = ch.csv(rel) if os.path.isfile(ch.path(rel)) else None
        if isinstance(d, pd.DataFrame) and col in d.columns: sets[rel] = set(d[col].astype(str).str.replace(r"\.(pt|p)$", "", regex=True))
        elif isinstance(d, pd.DataFrame): ch.add("consistency", k, rel, "FAIL", f"no column {col}")
    if not sets: return None
    ref_rel = f"{D}/heterogeneity/heterogeneity_graphs.csv"
    ref = sets.get(ref_rel) or next(iter(sets.values()))
    n = int(ds_row.graphs) if ds_row is not None else None
    bad = [f"{rel} ({len(s)}; {len(s ^ ref)} differ)" for rel, s in sets.items() if s != ref]
    if n is not None and len(ref) != n: bad.insert(0, f"{len(ref)} graphs, datasets.csv: {n}")
    ch.add("consistency", k, f"graphs in {len(sets)} per-graph tables", "FAIL" if bad else "PASS",
           "; ".join(bad) or f"the same {len(ref)} graphs")
    # labels and cells
    H = ch.csv(ref_rel)
    if isinstance(H, pd.DataFrame) and ds_row is not None and "label" in H.columns:
        lab = Counter(H.label.astype(int))
        ok = (lab[1], lab[0]) == (int(ds_row.label_1), int(ds_row.label_0))
        ch.add("consistency", k, "labels of the graphs", "PASS" if ok else "FAIL", f"label 1 / 0: {lab[1]} / {lab[0]}")
    cs = ch.csv(f"{S}/cell_states_types.csv")
    if isinstance(cs, pd.DataFrame) and ds_row is not None:
        ok = len(cs) == int(ds_row.cells)
        ch.add("consistency", k, "cells with a cell-type label", "PASS" if ok else "FAIL", f"{len(cs)}, datasets.csv: {int(ds_row.cells)}")
    return ref

def scca_components(ch, k):
    """The number of kept sCCA components, and its agreement between the 5_2 selection and the downstream tables"""
    D = COHORTS[k][0]
    fp = ch.path(f"{D}/reasoning/models/scca_selection.json")
    try:
        with open(fp) as h: n = int(json.load(h)["n_kept"])
    except Exception as e:
        ch.add("consistency", k, f"{D}/reasoning/models/scca_selection.json", "FAIL", f"no n_kept: {e}"); return 0
    got = {}
    nl = ch.csv(f"{D}/reasoning/statistics/scca_null.csv")
    if isinstance(nl, pd.DataFrame) and "kept" in nl.columns: got["scca_null.csv kept"] = int(nl.kept.astype(bool).sum())
    sm = ch.csv(f"{D}/reasoning/statistics/scca_component_summary.csv")
    if isinstance(sm, pd.DataFrame) and "component" in sm.columns: got["scca_component_summary.csv components"] = sm.component.nunique()
    sg = ch.csv(f"{D}/reasoning/statistics/scca_graphs.csv")
    if isinstance(sg, pd.DataFrame): got["scca_graphs.csv rho_C columns"] = sum(1 for c in sg.columns if re.fullmatch(r"rho_C\d+", str(c)))
    pl = glob.glob(ch.path(f"{D}/reasoning/plots/scca_loadings_C*.png"))
    got["scca_loadings_C<c> plots"] = len(pl)
    bad = {a: b for a, b in got.items() if b != n}
    ch.add("consistency", k, "kept sCCA components", "FAIL" if bad else "PASS",
           f"selection: {n}" + ("; " + ", ".join(f"{a}: {b}" for a, b in bad.items()) if bad else f", agreed by {len(got)} outputs"))
    ch.values.append((k, "kept sCCA components", n))
    return n

def sha256(fp):
    import hashlib
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def scca_provenance(ch, k):
    """5_7's fingerprint: the component summary was written for the current sCCA model (5_8 requires it)"""
    D = COHORTS[k][0]
    m, s_, pv = (ch.path(f"{D}/reasoning/{x}") for x in ("models/scca_model.p", "statistics/scca_component_summary.csv",
                                                         "statistics/scca_component_summary_provenance.json"))
    item = f"{D}/reasoning/statistics/scca_component_summary_provenance.json"
    if not all(os.path.isfile(x) for x in (m, s_, pv)):
        ch.add("consistency", k, "sCCA summary fingerprint (5_7)", "FAIL", "no provenance file: rerun 5_7, then 5_8"); return
    try:
        with open(pv) as h: P = json.load(h)
    except Exception as e:
        ch.add("consistency", k, item, "FAIL", f"cannot read: {e}"); return
    bad = [n for n, f in (("model_sha256", m), ("summary_sha256", s_)) if P.get(n) != sha256(f)]
    ch.add("consistency", k, "sCCA summary fingerprint (5_7)", "FAIL" if bad else "PASS",
           f"{', '.join(bad)} differ: the summary is not of the current model; rerun 5_7, then 5_8" if bad else "matches the model and the summary")

def report_consistency(ch, ds_rows):
    """Stage 1 tables: the reference rows, the panels, the hold-out tables"""
    p = ch.csv("report/performance.csv")
    if isinstance(p, pd.DataFrame):
        for k in ch.ds:
            r = p[(p.dataset == COHORTS[k][1]) & (p.role == "reference")]
            if len(r) != 1:
                ch.add("consistency", k, "report/performance.csv reference row", "FAIL", f"{len(r)} rows"); continue
            a = float(r.auroc.iloc[0])
            ch.add("consistency", k, "report/performance.csv reference row", "PASS" if 0.5 < a <= 1 else "FAIL", f"AUROC {a:.3f}")
            ch.values.append((k, "reference AUROC (performance.csv)", round(a, 3)))
    for k in ch.ds:
        pn = ch.csv(f"report/panel_{k}.csv")
        if isinstance(pn, pd.DataFrame) and k in ds_rows:
            ok = len(pn) == int(ds_rows[k].markers)
            ch.add("consistency", k, f"report/panel_{k}.csv", "PASS" if ok else "FAIL", f"{len(pn)} markers, datasets.csv: {int(ds_rows[k].markers)}")
    if "cosmx" in ch.ds:
        s, q = ch.csv("report/holdout_cosmx_summary.csv"), ch.csv("report/holdout_cosmx_per_slide.csv")
        if isinstance(s, pd.DataFrame) and isinstance(q, pd.DataFrame):
            ok = list(s["row"]) == list(q["row"]) and any(str(c).startswith("auroc_test_") for c in q.columns)
            ch.add("consistency", "cosmx", "hold-out summary and per-slide tables", "PASS" if ok else "FAIL", f"{len(s)} / {len(q)} rows")
        c = ch.csv("CosMx/reasoning/scca_directions/scca_directions_comparison.csv")
        if isinstance(c, pd.DataFrame) and len(c) == 1:
            ok = int(c.random_draws.iloc[0]) == 10
            ch.add("consistency", "cosmx", "5_9 random directions", "PASS" if ok else "FAIL", f"{int(c.random_draws.iloc[0])} draws (proj_random_0-9)")
            ch.values.append(("cosmx", "5_9 sCCA directions AUROC, empirical p", f"{c.scca_auroc.iloc[0]:.3f}, {c.p_empirical.iloc[0]:.3f}"))
    for k in ch.ds:
        v = ch.csv(f"{COHORTS[k][0]}/reasoning/statistics/subgraph_pca_explained_variance.csv")
        if isinstance(v, pd.DataFrame) and "kept" in v.columns:
            ch.values.append((k, "map PCs (parallel analysis)", int(v.kept.astype(bool).sum())))

def supplementary(ch, ds_rows):
    """Supplementary Data 1-5"""
    expect = {1: ["panel_cosmx.csv", "panel_imc.csv", "panel_codex.csv", "gene_sets_cosmx.csv"],
              2: ["fit_model_size_heldout.csv", "diagnostics_methods.csv", "diagnostics_heist.csv"],
              3: [f"{x}_{k}.csv" for k in ("cosmx", "imc", "codex") for x in ("concordance_pairs", "marker_scores")],
              4: [f"cell_types_{k}.csv" for k in ("cosmx", "imc", "codex")] + ["cell_type_key.csv"],
              5: [f"{x}_{k}.csv" for k in ("cosmx", "imc", "codex") for x in ("scca", "scca_poles")]}
    rows = {(1, f"panel_{k}.csv"): ("markers", k) for k in COHORTS} | {(3, f"marker_scores_{k}.csv"): ("markers", k) for k in COHORTS} \
        | {(4, f"cell_types_{k}.csv"): ("cells", k) for k in COHORTS}
    found = set()
    for i, names in expect.items():
        rel = f"supplementary_data/Supplementary_Data_{i}.zip"
        found.add(rel)
        try:
            with zipfile.ZipFile(ch.path(rel)) as z:
                have = set(z.namelist()); problems = []
                if have != set(names) | {"README.txt"}: problems.append(f"files differ: missing {sorted(set(names) - have)}, extra {sorted(have - set(names) - {'README.txt'})}")
                for n in sorted(set(names) & have):
                    d = pd.read_csv(io.BytesIO(z.read(n)), low_memory=False)
                    if not len(d): problems.append(f"{n}: no rows")
                    if (i, n) in rows and rows[(i, n)][1] in ds_rows:
                        col, k = rows[(i, n)]; want = int(ds_rows[k][col])
                        if len(d) != want: problems.append(f"{n}: {len(d)} rows, datasets.csv {col}: {want}")
                    ids = ch.check_identifiers(rel + ":" + n, d)
                    if ids: ch.add("privacy", "all", f"{rel}:{n}", "FAIL", "; ".join(ids))
        except Exception as e:
            problems = [f"cannot read: {e}"]
        ch.add("bundles", "all", rel, "FAIL" if problems else "PASS", "; ".join(problems) or f"{len(names)} tables")
    return found

def source_data(ch):
    """Source Data: the index, the tree and the ZIP"""
    tree = ch.path("source_data/Source Data")
    rel = "source_data/Source Data/README.csv"
    idx = ch.table("bundles", "all", rel)
    if idx is None: return
    status = idx.status.astype(str).str.split(":").str[0]
    known = status.isin(["written", "deposit", "no data"]) | status.str.startswith("see ")
    problems = []
    if (~known).any(): problems.append(f"{(~known).sum()} item(s) not written: {sorted(set(idx.status[~known].astype(str)))[:3]}")
    written = idx[status == "written"]
    files = set()
    for _, r in written.iterrows():
        f = str(r.file); files.add(f); fp = os.path.join(tree, f)
        if not os.path.isfile(fp): problems.append(f"{f} missing"); continue
        try: d = pd.read_csv(fp, low_memory=False)
        except Exception as e: problems.append(f"{f}: {e}"); continue
        if pd.notna(r.rows) and len(d) != int(r.rows): problems.append(f"{f}: {len(d)} rows, README {int(r.rows)}")
        ids = ch.check_identifiers("", d)
        if ids: ch.add("privacy", "all", f"Source Data/{f}", "FAIL", "; ".join(ids))
        clin = [c for c in d.columns if str(c) in clinical_columns()]
        if clin and not ch.clinical_ok: ch.add("privacy", "all", f"Source Data/{f}", "FAIL", f"clinical columns {clin} (written only with --clinical_covariates)")
    on_disk = {os.path.relpath(os.path.join(r_, f), tree).replace(os.sep, "/") for r_, _, fs in os.walk(tree) for f in fs}
    extra = on_disk - files - {"README.csv", "README.txt"}
    if extra: problems.append(f"{len(extra)} file(s) outside the index: {sorted(extra)[:3]}")
    if "README.txt" not in on_disk: problems.append("README.txt missing")
    ch.add("bundles", "all", "source_data/Source Data/", "FAIL" if problems else "PASS",
           "; ".join(problems) or f"{len(written)} written tables, {len(idx) - len(written)} index rows without a table (deposit, no data, see)")
    # the ZIP holds the same tree
    zp = ch.path("source_data/Source_Data.zip")
    try:
        with zipfile.ZipFile(zp) as z:
            zc = {e.filename[len("Source Data/"):]: e.CRC for e in z.infolist() if not e.is_dir()}
        tc = {}
        for f in on_disk:
            with open(os.path.join(tree, f), "rb") as h: tc[f] = zlib.crc32(h.read()) & 0xFFFFFFFF
        diff = sorted(set(zc) ^ set(tc)) + sorted(f for f in set(zc) & set(tc) if zc[f] != tc[f])
        ch.add("bundles", "all", "source_data/Source_Data.zip", "FAIL" if diff else "PASS",
               f"{len(diff)} file(s) differ from the tree: {diff[:3]}" if diff else f"identical to the tree ({len(tc)} files)")
    except Exception as e:
        ch.add("bundles", "all", "source_data/Source_Data.zip", "FAIL", f"cannot read: {e}")

def clinical_columns():
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_r_source_data", os.path.join(os.path.dirname(os.path.abspath(__file__)), "R_source_data.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return list(m.CLINICAL)
    except Exception:
        return CLINICAL_FALLBACK

SUPP_INPUTS = {  # what R_supplementary_data.py reads, per item (relative to outputs/; <D>: each cohort directory)
    1: ["report/panel_*.csv"], 2: ["report/overfitting.csv", "report/diagnostics_runs.csv", "report/diagnostics_heist.csv"],
    3: ["<D>/reasoning/statistics/marker_concordance*.csv"], 4: ["<D>/reasoning/statistics/cell_states_types*.csv"],
    5: ["<D>/reasoning/statistics/scca_loadings_*.csv", "<D>/reasoning/statistics/scca_structure.npz",
        "<D>/reasoning/statistics/scca_component_summary.csv"]}

def freshness(ch):
    """Each bundle is newer than the outputs it reads (WARN: rebuild it). Source Data: the sources its README.csv lists"""
    def newest(patterns):
        t = [(os.path.getmtime(f), f) for p in patterns for D in ([v[0] for v in COHORTS.values()] if "<D>" in p else [""])
             for f in glob.glob(ch.path(p.replace("<D>", D))) if os.path.isfile(f)]
        return max(t) if t else (0, "")
    bundles = {f"supplementary_data/Supplementary_Data_{i}.zip": v for i, v in SUPP_INPUTS.items()}
    idx = ch.csv("source_data/Source Data/README.csv")
    if isinstance(idx, pd.DataFrame) and "source" in idx.columns:
        src = {x.strip() for v in idx.source.dropna().astype(str) for x in re.split(r"[;,]\s*|\s+", v)}
        bundles["source_data/Source_Data.zip"] = sorted(os.path.relpath(x, "outputs") for x in src
                                                        if x.startswith("outputs/") and not x.endswith("/"))
    for rel, inputs in bundles.items():
        fp = ch.path(rel)
        if not os.path.isfile(fp): continue
        t, t_in = os.path.getmtime(fp), newest(inputs)
        if t + 1 < t_in[0]:
            ch.add("bundles", "all", f"{rel} age", "WARN", f"older than {os.path.relpath(t_in[1], ch.o)} "
                   f"({time.strftime('%m-%d %H:%M', time.localtime(t_in[0]))}): rebuild")
        else:
            ch.add("bundles", "all", f"{rel} age", "PASS", f"newer than its {len(inputs)} input pattern(s)")

def learning(ch, k):
    D = COHORTS[k][0]
    L = ch.path(f"{D}/learning")
    if not os.path.isdir(L):
        ch.add("learning", k, f"{D}/learning/", "SKIP", "not present here (checked on the server; 1_5_check_runs.py checks the jobs)"); return
    miss = []
    for r in range(REPEATS):
        for s in range(SEEDS):
            run = os.path.join(L, f"repeat_{r}", "perf", f"abl_{k}_ref_f_s{s}_C0.1")
            n = len(glob.glob(os.path.join(run, "split_*.json")))
            if n < FOLDS: miss.append(f"repeat_{r}/abl_{k}_ref_f_s{s}_C0.1 ({n} folds)")
    ch.add("learning", k, f"reference runs abl_{k}_ref_f_s<seed>_C0.1", "FAIL" if miss else "PASS",
           f"{len(miss)} incomplete: {miss[:3]}" if miss else f"{SEEDS} seeds x {REPEATS} repeats x {FOLDS} folds")

def unexpected(ch, expected, graph_dir_list):
    """Files under outputs/ that no step writes (outside learning/ and the Source Data tree)"""
    gdirs = {d for d, _, _ in graph_dir_list}
    tops = {"report", "source_data", "supplementary_data"} | {COHORTS[k][0] for k in ch.ds}
    out = defaultdict(list)
    for r, ds, fs in os.walk(ch.o):
        rel = os.path.relpath(r, ch.o).replace(os.sep, "/")
        rel = "" if rel == "." else rel
        top = rel.split("/")[0] if rel else ""
        if rel == "": ds[:] = [d for d in ds if d in tops or d not in {v[0] for v in COHORTS.values()}]
        if top in {v[0] for v in COHORTS.values()} and top not in tops: ds[:] = []; continue
        if any(x.startswith("learning") for x in rel.split("/")[1:2]) or rel.startswith("source_data/Source Data"): ds[:] = []; continue
        for d in list(ds):
            if d == ".claimed": out["gpu_pool.sh job claims (delete)"].append(f"{rel}/{d}/"); ds.remove(d)
        for f in fs:
            p = f"{rel}/{f}" if rel else f
            if f in (".DS_Store", "Thumbs.db") or f.startswith("._"): out["OS junk"].append(p); continue
            if p in expected or rel in gdirs or any(x.search(p) for x in EXTRA_OK): continue
            out["not written by the run book"].append(p)
    for what, ps in sorted(out.items()):
        dirs = Counter(os.path.dirname(x.rstrip("/")) for x in ps)
        ch.add("unexpected", "all", what, "WARN", f"{len(ps)} in " + "; ".join(f"{d or '.'}/ ({n}: {', '.join(sorted(os.path.basename(x.rstrip('/')) for x in ps if os.path.dirname(x.rstrip('/')) == d)[:3])}{' ...' if n > 3 else ''})" for d, n in sorted(dirs.items())))
        ch.unexpected[what] = sorted(ps)
    if not out: ch.add("unexpected", "all", "files outside the run book", "PASS", "none")


def run(outputs, datasets, clinical_covariates=False, verbose=False):
    ch = Checker(outputs, datasets, clinical_covariates, verbose)
    expected = set()
    ds_rows = cohort_definition(ch)
    # files: the report directory (cohort-specific report files only when the cohort is checked)
    rep = [f for f in report_files() if not any(re.search(rf"(^|[_/]){k}([_./]|$)", f) for k in COHORTS if k not in datasets)]
    if "cosmx" not in datasets: rep = [f for f in rep if "overview/" not in f and "idws_null_example" not in f and "figure1/" not in f]
    expected |= ch.check_files("files", "all", rep)
    gdl = []
    for k in datasets:
        n = scca_components(ch, k)
        scca_provenance(ch, k)
        expected |= ch.check_files("files", k, cohort_files(k, n))
        graphs = graph_sets(ch, k, ds_rows.get(k))
        for d, fm, rule in graph_dirs(k):
            ch.check_graph_dir(k, d, fm, rule, graphs); gdl.append((d, fm, rule))
        learning(ch, k)
    report_consistency(ch, ds_rows)
    # bundles
    if set(datasets) == set(COHORTS):
        expected |= supplementary(ch, ds_rows)
        expected |= {"source_data/Source_Data.zip"}
        source_data(ch); freshness(ch)
    else:
        ch.add("bundles", "all", "Supplementary Data, Source Data", "SKIP", "only checked with all three cohorts")
    # values and privacy, every CSV outside the learning directories and Source Data
    n_csv = n_ok = 0; ids = []
    for r, ds, fs in os.walk(outputs):
        rel = os.path.relpath(r, outputs).replace(os.sep, "/")
        if any(x.startswith("learning") for x in rel.split("/")[1:2]) or rel.startswith("source_data"): ds[:] = []; continue
        for f in fs:
            if not f.endswith(".csv"): continue
            p = f"{rel}/{f}" if rel != "." else f
            if p.split("/")[0] in {v[0] for v in COHORTS.values()} and ch.dataset_of(p) not in datasets: continue
            n_csv += 1; n_ok += bool(ch.check_values(p) is not False)
            found = ch.check_identifiers(p)
            if found: ch.add("privacy", ch.dataset_of(p), p, "FAIL", "; ".join(found))
            ids += found
    ch.add("values", "all", f"p / q and AUROC columns of {n_csv} tables", "PASS" if n_ok == n_csv else "FAIL", f"{n_ok} / {n_csv} within [0, 1]")
    ch.add("privacy", "all", f"identifier columns and CPID values in {n_csv} tables", "FAIL" if ids else "PASS", f"{len(ids)} found")
    # the report files and bundles of cohorts not checked here are not unexpected
    bundles = {f"supplementary_data/Supplementary_Data_{i}.zip" for i in range(1, 6)} | {"source_data/Source_Data.zip"}
    unexpected(ch, expected | set(report_files()) | bundles, gdl)
    return ch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--datasets", nargs="+", default=list(COHORTS), choices=list(COHORTS))
    p.add_argument("--csv", default=None, help="Write the check table here (default: logs/check_outputs_<date>.csv, and the unexpected files in _unexpected.csv; '' for none)")
    p.add_argument("--strict", action="store_true", help="Exit 1 on WARN as well")
    p.add_argument("--clinical_covariates", action="store_true", help="Source Data was built with --clinical_covariates")
    p.add_argument("--verbose", action="store_true", help="Print the PASS rows too")
    a = p.parse_args(argv)
    if not os.path.isdir(a.outputs): sys.exit(f"{a.outputs}: no such directory")
    ch = run(a.outputs, a.datasets, a.clinical_covariates, a.verbose)
    R = pd.DataFrame(ch.rows, columns=["section", "dataset", "item", "status", "detail"])
    out = a.csv if a.csv is not None else os.path.join("logs", f"check_outputs_{time.strftime('%Y-%m-%d')}.csv")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True); R.to_csv(out, index=False)
        if ch.unexpected:
            pd.DataFrame([{"kind": w, "path": x} for w, ps in ch.unexpected.items() for x in ps]).to_csv(out.replace(".csv", "_unexpected.csv"), index=False)
    for sec, g in R.groupby("section", sort=False):
        c = Counter(g.status)
        print(f"== {sec}: " + ", ".join(f"{c[s]} {s}" for s in ("FAIL", "WARN", "SKIP", "PASS") if c[s]))
        for _, r in g.iterrows():
            if r.status != "PASS" or a.verbose: print(f"   {r.status:4s} [{r.dataset}] {r['item']}: {r.detail}")
    if ch.values:
        print("== key values (compare with the text)")
        for k, what, v in ch.values: print(f"   [{k}] {what}: {v}")
    c = Counter(R.status)
    print(f"\n{c['FAIL']} FAIL, {c['WARN']} WARN, {c['SKIP']} SKIP, {c['PASS']} PASS" + (f"; table: {out}" if out else ""))
    if c["FAIL"] or (a.strict and c["WARN"]): sys.exit(1)

if __name__ == "__main__":
    main()
