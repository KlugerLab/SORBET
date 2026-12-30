"""Reproducibility tables of the supplement: what was fitted, on what, with what. Reads the reference runs'
recorded settings (args.json and train_<i>.json, 1_1_fit_sgc_model.py), the split records, the graphs and the installed
software; no fitting.

Outputs (--out_dir, default outputs/report/):
    table_settings.tex, settings.csv     per dataset, the reference's settings (graph, partitions, anchor, statistics,
                                         readout, regularization, epochs, calibration, ...; every option of args.json in
                                         the CSV), seeds, repeats x folds, trainable parameters (train_<i>.json; runs
                                         fitted before it was recorded: counted on the model built from args.json)
    table_datasets.tex, datasets.csv     per dataset: graphs, label counts, cells (total, per graph median and range),
                                         markers, features key
    panel_<dataset>.csv                  the marker panel in the model's order, with the marker categories of
                                         resources/marker_categories/<dataset>.csv where there are any (IMC, CODEX)
    software.csv                         python, SORBET and the package versions, CUDA, the platform
    pip_freeze.txt, r_packages.csv       the docker image's full environment record (/opt/sorbet/, written at build time
                                         by the Dockerfile; copied when present)
    statistics_registry.csv, table_statistics.tex   every test family of the paper: its block, script, family, unit,
                                         test, multiple-testing correction, effect size and where it is reported
                                         (LaTeX labels of the Supplementary Information); Supplementary Table 69
    training_records_index.csv           every fitted split of every run in the learning directories (the deposited
                                         training records): dataset, directory, repeat, run, family (SORBET, SORBET
                                         slide hold-out, generic, clinical, published, other), row, seed, split, and
                                         which records exist with their length: train_<i>.json (losses: the training
                                         loss per epoch, SORBET only; the baselines record summaries only),
                                         selection_<i>.json (inner-fold held-out loss curves and the chosen epoch: the
                                         variants with early stopping), heist_selection_<i>.json (HEIST's validation
                                         AUROC per epoch). --no_training_index: skipped
    training_records_summary.csv         the index per dataset, family and row: runs, splits, splits with a training
                                         loss curve, with held-out curves, with a validation curve

Usage (from the repository root):
    python3 scripts/R_reproducibility_tables.py [--datasets imc cosmx codex] [--reference abl_{dataset}_ref_f_s{{seed}}_C0.1]
"""
import os, sys, csv, json, glob, argparse, platform, shutil, importlib.util
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATASETS = {"imc": ("IMC (NSCLC)", "outputs/IMC/learning/", "data/IMC/graphs/", "asinh_c5_rq995", "imc"),
            "cosmx": ("CosMx (melanoma)", "outputs/CosMx/learning/", "data/CosMx/graphs/", "pearson_c5", None),
            "codex": ("CODEX (CRC)", "outputs/CODEX/learning/", "data/CODEX/graphs/", "log_p100_zc4", "codex")}
sys.path.insert(0, HERE)
from _style import DATASET_LABELS # names of labels 0 and 1 per dataset
# the anchor's source where the option name does not show it (Raw anchor: --anchor_raw, the anchor from the raw values
# of the node data; CosMx's S100B is a protein stain of the cell metadata, Mean.S100B, which has no normalized key)
ANCHOR_NOTES = {"cosmx": "protein stain, cell metadata"}
SHOWN = [("Cell graph", "graph"), ("Partitions (um)", "partition"), ("Anchor marker", "marker"), ("Raw anchor", "anchor_raw"),
         ("Model", "model"), ("Hops", "hops"), ("Patch statistics", "stats"), ("Readout", "readout"), ("C", "run_C"),
         ("Epochs", "epochs"), ("Learning rate", "lr"), ("Calibration", "calibration"), ("Partition bank", "partition_bank"),
         ("Test draws", "test_draws"), ("Correction", "correct"), ("Standardization", "standardize")]
PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "torch", "torch_geometric", "torch_scatter", "networkx", "h5py",
            "matplotlib", "statsmodels", "scanpy", "anndata", "umap-learn"]
# Every test family of the paper (Supplementary Table 69, built from this list by docs/revision/si_build.py; 2026-12-20).
# Fields: block, script, family, unit, test, correction, effect size, reported in. Within a field, '; ' separates items
# (one line each in the table). {label} in 'reported in' (and in 'correction') is a LaTeX label of the Supplementary
# Information, resolved to its number by the SI build. Label test, label AUROC and paired tissue test: Methods 4.7.
REGISTRY_FIELDS = ["block", "script", "family", "unit", "test", "correction", "effect_size", "reported_in"]
REGISTRY = [
    ("Classification and its controls", "1_3 / 1_6", "SORBET against each published method, per cohort", "test split; tissue",
     "corrected resampled t-test (split-mean AUROC); DeLong test (pooled AUROC)",
     "Holm over the eight published methods, per cohort and test",
     "dAUROC +/- s.e.; pooled dAUROC with paired bootstrap 95% CI",
     "main text; Supp. Tables {stab:performance_all}, {stab:roc_comparison}"),
    ("Classification and its controls", "1_3 / 1_6", "SORBET against the generic baselines, clinical biomarkers and sensitivity variants, per cohort",
     "test split", "corrected resampled t-test", "none", "dAUROC with 95% CI",
     "main text; Supp. Tables {stab:performance_all}, {stab:ablation_ladder}"),
    ("Classification and its controls", "1_6", "null models (permuted labels, shuffled cells, rewired graphs), per cohort", "refit",
     "add-one permutation p (100 refits, permuted labels; 20, shuffled cells and rewired graphs)", "none (three null models)",
     "null minus SORBET in split-mean AUROC; the null's central 95% interval", "Supp. Table {stab:controls}"),
    ("Classification and its controls", "1_12", "power of the comparisons with the published methods", "test split",
     "none (power of the corrected resampled t-test; 80% power, two-sided alpha = 0.05 and the first Holm step, alpha/8)",
     "not applicable", "minimum detectable difference; projected N",
     "Supp. Note (statistical power); Supp. Tables {stab:power_summary}, {stab:power_comparisons}"),
    ("Classification and its controls", "1_7", "subgraph discordance metrics, per cohort", "tissue",
     "label test; Spearman correlation with the prediction confidence; Mann-Whitney U test, misclassified against correctly classified; "
     "Kruskal-Wallis test across the best-response classes (CosMx)",
     "BH over the metrics (label test); BH over the three metrics shown (Kruskal-Wallis, Supp. Fig. {sfig:signal_location}a); none otherwise",
     "Cliff's delta with bootstrap 95% CI; Spearman rho",
     "Supp. Table {stab:heterogeneity}; Supp. Figs {sfig:heterogeneity_cosmx}--{sfig:signal_location}"),
    ("Classification and its controls", "1_11", "Moran's I of the out-of-fold subgraph logits, across cohorts", "tissue",
     "Kruskal-Wallis test", "none (one test)", "median Moran's I per cohort", "main text; Supp. Fig. {sfig:signal_location}b"),
    ("Classification and its controls", "0 / 1_8", "clinical covariates by label (CosMx)", "patient",
     "Fisher's exact test, permutation chi-square test or Mann-Whitney U test; log-rank test (progression-free survival)",
     "BH over the covariates; none (log-rank)", "Cramer's V, Cliff's delta; median progression-free survival",
     "Supp. Table {stab:clinical}; Supp. Fig. {sfig:cohort}d; Supp. Note (CosMx cohort)"),
    ("Classification and its controls", "1_8", "SORBET's score adjusted for each covariate; its association with each covariate within labels; "
     "the slide (CosMx)", "patient",
     "likelihood-ratio test of the score (logistic regression); Kruskal-Wallis test or Spearman correlation; "
     "label permutation of the score's slide AUROC within labels", "none",
     "odds ratio per s.d. with 95% CI; stratified AUROC within covariate levels",
     "Supp. Table {stab:clinical_adjusted}; Supp. Fig. {sfig:clinical}; Supp. Note (CosMx cohort)"),
    ("Cell Phenotypes Similarity (CPS)", "3_1 / 3_7", "CPS excess, all cells, per exponent alpha (in sample and out of fold)", "tissue",
     "label AUROC, one-sided", "none", "AUROC; Cliff's delta = 2 AUROC - 1",
     "Fig. 2; Supp. Tables {stab:cps_sample_cosmx}, {stab:cps_oof_cosmx}, {stab:cps_sample_imc}, {stab:cps_oof_imc}, "
     "{stab:cps_sample_codex}, {stab:cps_oof_codex}"),
    ("Cell Phenotypes Similarity (CPS)", "3_1 / 3_7", "group excess and within-tissue contrast, per cell type and niche type", "tissue",
     "label AUROC, one-sided", "BH over the cell types or niche types, per alpha", "AUROC",
     "Fig. 2; Supp. Tables {stab:cps_cell_types_cosmx}--{stab:cps_sensitivity_cosmx}, {stab:cps_cell_types_imc}--{stab:cps_oof_imc}, "
     "{stab:cps_cell_types_codex}--{stab:cps_oof_codex}"),
    ("Cell Phenotypes Similarity (CPS)", "4_4", "responder-like cells (CPS z > 2) per non-responder tissue, SD against PD (CosMx)", "tissue",
     "label test; Fisher's exact test (20 or more responder-like cells); Spearman correlation or Kruskal-Wallis test with the clinical covariates",
     "none (SD against PD); BH over the clinical covariates", "Cliff's delta with bootstrap 95% CI; odds ratio; Spearman rho",
     "Supp. Table {stab:regions_cosmx}"),
    ("Cell Phenotypes Similarity (CPS)", "4_4", "neighbor enrichment, log2 observed / expected per ordered pair of cell types and hop (CosMx)", "tissue",
     "Wilcoxon signed-rank test against 0; label test; Kruskal-Wallis test across the best-response classes",
     "BH over the four follow-up pairs (hop 1); BH over the 72 ordered pairs, per hop and test",
     "Cliff's delta with bootstrap 95% CI", "Supp. Table {stab:neighbours_cosmx}; Supp. Fig. {sfig:neighbours_cosmx}"),
    ("Cell Phenotypes Similarity (CPS)", "4_4", "robustness of the within-tissue contrast, neighbor enrichment and burden (CosMx)", "tissue",
     "label permutation within slide (9,999 permutations); leave one patient out; other thresholds (label test)",
     "none (checks of the main results)", "Cliff's delta; AUROC", "Supp. Table {stab:robustness_cosmx}"),
    ("Cell Phenotypes Similarity (CPS)", "4_6", "same-label CPS excess and CPS spread, by label and best-response class (CosMx)", "tissue",
     "paired tissue test (against 0); label test; Kruskal-Wallis test across the four classes",
     "BH over the four exponents, per comparison", "Cliff's delta; medians", "Supp. Table {stab:mixed_evidence_cosmx}"),
    ("Cell Phenotypes Similarity (CPS)", "4_6", "islands of responder-like cells (CosMx)", "tissue",
     "permutation of the PR and CR classes among the responder tissues (10,000 permutations); paired tissue test (niche types; programs near and far)",
     "BH within each block", "PR proportion; median paired difference", "Supp. Table {stab:islands_cosmx}"),
    ("Cell Phenotypes Similarity (CPS)", "4_6", "cytotoxic patches, near minus far malignant cells (CosMx)", "tissue",
     "label test (R against NR; SD against PD)", "BH over the 32 measures, per comparison", "Cliff's delta; medians",
     "Supp. Table {stab:continuum_cosmx}"),
    ("Typed cell niche (TCN) analysis", "4_2", "abundance and observed / expected, per niche type", "tissue",
     "label test", "BH within each family; permuted-label count of discoveries", "Cliff's delta with bootstrap 95% CI",
     "Fig. 3; Supp. Tables {stab:tcn_abundance_cosmx}, {stab:tcn_abundance_imc}, {stab:tcn_abundance_codex}"),
    ("Typed cell niche (TCN) analysis", "4_2", "composition, the center cell types' proportions per niche type", "tissue",
     "PERMANOVA (Hellinger, label permutations) per niche type; label test per center cell type in the selected niche types",
     "Benjamini-Bogomolov; permuted-label count of discoveries", "pseudo-F; Cliff's delta with bootstrap 95% CI",
     "Fig. 3; Supp. Tables {stab:tcn_composition_cosmx}, {stab:tcn_composition_imc}, {stab:tcn_composition_codex}"),
    ("Typed cell niche (TCN) analysis", "4_3", "markers, per niche type and cell-type group", "tissue (pseudobulk)",
     "moderated t (limma; limma-trend on log CPM, CosMx); permutation omnibus per group (mean squared moderated t)",
     "Benjamini-Bogomolov (groups selected by BH on the omnibus p); permuted-label count of discoveries",
     "difference of the label means; Cliff's delta",
     "Fig. 3; Supp. Tables {stab:tcn_marker_groups_cosmx}, {stab:tcn_marker_groups_imc}, {stab:tcn_marker_groups_codex}"),
    ("Typed cell niche (TCN) analysis", "4_3", "gene sets, per selected group and collection (CosMx)", "tissue",
     "GSEA of the moderated-t ranking (1,000 label permutations)", "GSEA FDR within each group and collection", "NES; leading edge",
     "Fig. 3; Supp. Fig. {sfig:tcn_enrichment_cosmx}"),
    ("Typed cell niche (TCN) analysis", "4_7", "refits at four other random seeds", "tissue",
     "each test above, niche types matched to the reference by the Hungarian algorithm on the centroid distances",
     "as above, within each fit", "fits with q < 0.05",
     "Supp. Tables {stab:tcn_abundance_cosmx}--{stab:tcn_marker_groups_cosmx}, {stab:tcn_abundance_imc}--{stab:tcn_marker_groups_imc}, "
     "{stab:tcn_abundance_codex}--{stab:tcn_marker_groups_codex}"),
    ("Out-of-fold evidence", "4_8", "out-of-fold evidence per niche type and cell type", "tissue",
     "paired tissue test (signed difference; unsigned difference within each label); label AUROC (no test)", "none",
     "signed difference; AUROC",
     "Supp. Tables {stab:evidence_niche_cosmx}, {stab:evidence_niche_imc}, {stab:evidence_niche_codex}"),
    ("Out-of-fold evidence", "4_8", "alignment of the evidence with the sCCA component scores", "tissue",
     "Spearman correlation per tissue; paired tissue test (signed); Mann-Whitney U test by label", "none", "signed rho",
     "Source Data (SuppMethods/evidence_scca)"),
    ("Out-of-fold evidence", "4_10", "cores without the follicle niche, per patient (score, composition, score by cell type, markers, "
     "niche contacts; CODEX)", "patient", "Mann-Whitney U test", "BH within each block", "AUROC; medians",
     "Supp. Table {stab:core_tests_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_2", "component selection", "component",
     "spatial-null permutation test of the held-out canonical correlation, one-sided (1,000 permutations); fold stability",
     "sequential (components kept in order while p < 0.05 and stable)", "held-out canonical correlation; stability",
     "Supp. Tables {stab:scca_selection_cosmx}, {stab:scca_selection_imc}, {stab:scca_selection_codex}; "
     "Supp. Figs {sfig:scca_fit}, {sfig:scca_null_cosmx}, {sfig:scca_null_imc}, {sfig:scca_null_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_3", "coupling and mean component scores, per component", "tissue",
     "label AUROC, two-sided", "BH over the components and quantities", "AUROC with stratified bootstrap 95% CI",
     "Fig. 4; Supp. Tables {stab:scca_response_cosmx}, {stab:scca_response_imc}, {stab:scca_response_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_4", "gene sets, per component and side (CosMx)", "gene set",
     "GSEA against random gene sets of the same size and against the spatial null", "BH within each collection, per null",
     "NES; leading edge", "Fig. 4; Supp. Fig. {sfig:scca_enrichment_cosmx}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_7", "marker categories, per component and pole", "category",
     "hypergeometric test of over-representation among the pole's selected markers (against the annotated panel)",
     "BH within each component, pole and annotation column", "observed / expected",
     "Fig. 4; Supp. Tables {stab:scca_components_cosmx}, {stab:scca_components_imc}, {stab:scca_components_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_5", "overlap of the selected genes with the combined model's top markers (CosMx)", "gene",
     "one-sided hypergeometric test", "none (one test)", "overlap against its expectation",
     "main text; Supp. Table {stab:scca_components_cosmx}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_8", "global Moran's I of the component score, per tissue; local Moran's I, per cell", "tissue; cell",
     "permutation of the score within the tissue (random) and within cell types (layout); conditional permutations (local I, two-sided)",
     "BH over the tissues, per component (global I); BH over each tissue's cells (local I)", "I; I minus the layout expectation",
     "Supp. Figs {sfig:scca_spatial_cosmx}, {sfig:scca_spatial_imc}, {sfig:scca_spatial_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_8", "overall clustering, per component", "component",
     "permutation test of the pooled I (199 permutations)", "none", "pooled I; I2 and the between-tissue s.d. (random effects)",
     "Supp. Tables {stab:scca_overall_cosmx}, {stab:scca_overall_imc}, {stab:scca_overall_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_8", "spatial measures by label (hotspot and outlier proportions, domain size, "
     "global I and its excess)", "tissue",
     "label test (domain sizes censored at ten hops, ranked last)",
     "BH over the poles (hotspot proportion) or components (other measures), technical components left out", "Cliff's delta",
     "Fig. 4; Supp. Tables {stab:scca_spatial_cosmx}, {stab:scca_spatial_imc}, {stab:scca_spatial_codex}"),
    ("Sparse canonical correlation analysis (sCCA)", "5_9", "SORBET refit on the five sCCA components (CosMx)", "test split",
     "corrected resampled t-test against all genes", "none",
     "dAUROC +/- s.e.; differences from PCA and random components (no test)",
     "main text; Supp. Table {stab:scca_directions_cosmx}"),
]

LEARNING_DIRS = {"imc": ["outputs/IMC/learning/"], "cosmx": ["outputs/CosMx/learning/", "outputs/CosMx/learning_slides/"],
                 "codex": ["outputs/CODEX/learning/"]}

def run_family(name: str) -> tuple:
    """(family, row, kind, seed) of a perf run name (abl_<ds>_<row>_<f|p|a>_s<seed>_C<c>: SORBET; bl_: generic; cb_:
    clinical; ext_: published; slide_cosmx_ref_...: SORBET on the slide hold-out)
    """
    import re
    m = re.match(r'^(?:abl_[a-z]+_(?P<row>.+)|(?P<slide>slide_[a-z]+_ref))_(?P<kind>[fpa])_s(?P<seed>\d+)_C[^_]+$', name)
    if m: return ("SORBET slide hold-out" if m.group("slide") else "SORBET", m.group("row") or "ref", m.group("kind"), int(m.group("seed")))
    for pre, fam in (("bl_", "generic"), ("cb_", "clinical"), ("ext_", "published")):
        if name.startswith(pre): return (fam, name[len(pre):], "", None)
    return ("other", name, "", None)

def training_index(datasets: list, out_dir: str, overrides: dict = None):
    """training_records_index.csv and training_records_summary.csv (module docstring): one row per fitted split
    (overrides: dataset -> learning directories, for --paths)"""
    import re
    rows = []
    for ds in datasets:
        for L in (overrides or {}).get(ds, LEARNING_DIRS.get(ds, [])):
            for rd in sorted(glob.glob(os.path.join(L, 'repeat_*'))):
                r = int(rd.rsplit('_', 1)[-1])
                for run in sorted(glob.glob(os.path.join(rd, 'perf', '*'))):
                    if not os.path.isdir(run): continue
                    fam, row, kind, seed = run_family(os.path.basename(run))
                    splits = sorted(int(m.group(1)) for f in os.listdir(run) for m in [re.match(r'^split_(\d+)\.json$', f)] if m)
                    for i in splits:
                        rec = {"dataset": ds, "learning_dir": L, "repeat": r, "run": os.path.basename(run), "family": fam, "row": row,
                               "kind": kind, "seed": "" if seed is None else seed, "split": i,
                               "train_file": "", "loss_epochs": 0, "selection_file": "", "heldout_curves": 0, "heldout_points": 0,
                               "chosen_epoch": "", "validation_file": "", "validation_epochs": 0}
                        tf, sf, hf = (os.path.join(run, f'{p}_{i}.json') for p in ("train", "selection", "heist_selection"))
                        if os.path.isfile(tf):
                            rec["train_file"] = tf
                            try: rec["loss_epochs"] = len(json.load(open(tf)).get("losses") or [])
                            except (ValueError, OSError): rec["loss_epochs"] = -1
                        if os.path.isfile(sf):
                            rec["selection_file"] = sf
                            try:
                                ch = (json.load(open(sf)).get("chosen") or [{}])[0]
                                cur = ch.get("fold_oof_loss") or []
                                rec.update(heldout_curves=len(cur), heldout_points=int(sum(len(c) for c in cur)), chosen_epoch=ch.get("epoch", ""))
                            except (ValueError, OSError, AttributeError, TypeError): rec["heldout_curves"] = -1
                        if os.path.isfile(hf):
                            rec["validation_file"] = hf
                            try: rec["validation_epochs"] = len(json.load(open(hf)).get("val_auroc") or [])
                            except (ValueError, OSError): rec["validation_epochs"] = -1
                        rows.append(rec)
    if not rows: print('training index: no runs found'); return
    keys = list(rows[0])
    with open(os.path.join(out_dir, 'training_records_index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = {}
    for x in rows:
        k = (x["dataset"], x["learning_dir"], x["family"], x["row"])
        s_ = summ.setdefault(k, {"runs": set(), "splits": 0, "with_loss_curve": 0, "with_heldout_curves": 0, "with_validation_curve": 0})
        s_["runs"].add((x["run"], x["repeat"])); s_["splits"] += 1
        s_["with_loss_curve"] += x["loss_epochs"] > 0; s_["with_heldout_curves"] += x["heldout_curves"] > 0
        s_["with_validation_curve"] += x["validation_epochs"] > 0
    with open(os.path.join(out_dir, 'training_records_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["dataset", "learning_dir", "family", "row", "runs", "splits", "with_loss_curve", "with_heldout_curves", "with_validation_curve"])
        for (d, L, fam, row), v in sorted(summ.items()):
            w.writerow([d, L, fam, row, len(v["runs"]), v["splits"], v["with_loss_curve"], v["with_heldout_curves"], v["with_validation_curve"]])
    print(f'training index: {len(rows)} fitted splits of {len({(x["learning_dir"], x["repeat"], x["run"]) for x in rows})} runs; '
          f'{sum(x["loss_epochs"] > 0 for x in rows)} with a training loss curve, {sum(x["heldout_curves"] > 0 for x in rows)} with held-out '
          f'curves, {sum(x["validation_epochs"] > 0 for x in rows)} with a validation curve')

def load_fit_module():
    spec = importlib.util.spec_from_file_location("fit_sgc", os.path.join(HERE, "1_1_fit_sgc_model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def reference_runs(L: str, pattern: str):
    """{(seed, repeat): run directory} of the reference
    """
    out = dict()
    for rd in glob.glob(os.path.join(L, 'repeat_*')):
        r = int(rd.rsplit('_', 1)[-1])
        for d in glob.glob(os.path.join(rd, 'perf', pattern.replace('{seed}', '*'))):
            seed = os.path.basename(d).split('_s')[-1].split('_')[0]
            out[(int(seed) if seed.isdigit() else seed, r)] = d
    return out

def count_parameters(fit, args: dict, n_markers: int):
    """Trainable parameters of the model built from a run's args.json (runs without n_parameters in train_<i>.json)
    """
    import torch
    opts = fit.build_parser().parse_args([args["learning_dirpath"], args["graphs_dirpath"], args["normalization_key"], args["output_dirname"],
                                          "--locations", str(args.get("locations"))]) # the defaults; then every recorded option
    for k, v in args.items():
        if hasattr(opts, k): setattr(opts, k, v)
    model_type, arch, _, _ = fit.model_spec(opts)
    model = model_type(in_channel=n_markers, input_mean=torch.zeros(n_markers), input_sd=torch.ones(n_markers), **arch)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def dataset_summary(G: str, key: str):
    import SORBET.data_handling as data_handling
    cells, labels, markers = [], [], None
    for f in sorted(os.listdir(G)):
        g = data_handling.load_omicsgraph(os.path.join(G, f))
        m, x = g.get_node_data(key)
        markers = markers or [str(v.decode() if isinstance(v, bytes) else v) for v in m]
        cells.append(x.shape[0]); labels.append(int(np.ravel(g.graph_label)[0]))
    return cells, labels, markers

def tex_escape(v) -> str:
    return str(v).replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')

def write_tex(fpath, caption, label, header, rows, notes='', colspec=None):
    lines = ['\\begin{table}[ht]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             '\\begin{tabular}{' + (colspec or 'l' * len(header)) + '}', '\\toprule', ' & '.join(header) + ' \\\\', '\\midrule']
    lines += [' & '.join(tex_escape(c) for c in row) + ' \\\\' for row in rows]
    lines += ['\\bottomrule', '\\end{tabular}'] + ([f'\\par\\footnotesize {notes}'] if notes else []) + ['\\end{table}']
    with open(fpath, 'w') as f: f.write('\n'.join(lines) + '\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--reference", default="abl_{dataset}_ref_f_s{{seed}}_C0.1")
    p.add_argument("--paths", nargs='*', default=[], help="DATASET=LEARNING_DIR,GRAPHS_DIR overrides")
    p.add_argument("--out_dir", default="outputs/report/")
    p.add_argument("--no_training_index", action="store_true", help="Skip training_records_index.csv / _summary.csv")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    over = {k: v.split(',') for k, v in (x.split('=', 1) for x in a.paths)}
    fit = load_fit_module()

    settings, data_rows, all_args = [], [], {}
    for ds in a.datasets:
        name, L, G, key, cat = DATASETS[ds]
        if ds in over: L, G = over[ds]
        runs = reference_runs(L, a.reference.format(dataset=ds))
        if not runs: print(f'== {name}: no reference runs ({a.reference.format(dataset=ds)} in {L}); skipped'); continue
        seeds, repeats = sorted({s for s, _ in runs}, key=str), sorted({r for _, r in runs})
        d0 = runs[min(runs, key=lambda k: (k[1], str(k[0])))]
        args = json.load(open(os.path.join(d0, 'args.json'))) if os.path.exists(os.path.join(d0, 'args.json')) else {}
        folds = len(json.load(open(os.path.join(L, f'repeat_{repeats[0]}', 'data_split.json'))))
        trains = [json.load(open(f)) for d in runs.values() for f in glob.glob(os.path.join(d, 'train_*.json'))]
        epochs = sorted({t.get("epochs") for t in trains if t.get("epochs") is not None})
        cells, labels, markers = dataset_summary(G, key) if os.path.isdir(G) else ([], [], None)
        n_par = sorted({t["n_parameters"] for t in trains if "n_parameters" in t})
        if not n_par and args and markers:
            try: n_par = [count_parameters(fit, args, len(markers))]
            except (Exception, SystemExit) as e: print(f'  parameters not counted: {type(e).__name__}: {e}')
        all_args[ds] = args
        lab = DATASET_LABELS[ds]
        row = {"dataset": name, "label 1 (positive) / 0": f'{lab[1]} / {lab[0]}', "seeds": ', '.join(map(str, seeds)), "repeats_x_folds": f'{len(repeats)} x {folds}',
               "parameters": ', '.join(map(str, n_par)) or 'n/a', **{h: json.dumps(args.get(k)) if isinstance(args.get(k), list) else args.get(k, 'n/a') for h, k in SHOWN}}
        row["Epochs"] = ', '.join(map(str, epochs)) or row["Epochs"]
        part = args.get("partition")
        if isinstance(part, list) and part: row["Partitions (um)"] = f'{part[0]:g}' # the model reads the first level only (the others: unused)
        if ds in ANCHOR_NOTES: row["Anchor marker"] = f'{row["Anchor marker"]} ({ANCHOR_NOTES[ds]})'
        settings.append(row)
        if cells:
            data_rows.append({"dataset": name, "graphs": len(cells), "label_1": sum(labels), "label_0": len(labels) - sum(labels),
                              "cells": sum(cells), "cells_per_graph": f'{int(np.median(cells))} ({min(cells)}-{max(cells)})',
                              "markers": len(markers), "features_key": key})
            cats = {}
            fp = os.path.join(ROOT, 'resources', 'marker_categories', f'{cat}.csv') if cat else None
            if fp and os.path.exists(fp):
                with open(fp) as f: cats = {r["marker"]: r for r in csv.DictReader(f)}
            with open(os.path.join(a.out_dir, f'panel_{ds}.csv'), 'w', newline='') as f:
                w = csv.writer(f); w.writerow(["index", "marker", "lineage", "function", "gene_symbol"])
                for i, m in enumerate(markers):
                    c = cats.get(m, {})
                    w.writerow([i, m, c.get("lineage", ""), c.get("function", ""), c.get("gene_symbol", "")])
        print(f'== {name}: {len(seeds)} seeds, {len(repeats)} x {folds} splits, parameters {row["parameters"]}'
              + (f'; {len(cells)} graphs, {sum(cells)} cells, {len(markers)} markers' if cells else '; graphs not found'))

    if settings:
        keys = list(settings[0])
        with open(os.path.join(a.out_dir, 'settings.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["option"] + [s["dataset"] for s in settings])
            for k in keys[1:]: w.writerow([k] + [s[k] for s in settings])
            for k in sorted({k for v in all_args.values() for k in v}): # every recorded option
                w.writerow([f'args.{k}'] + [json.dumps(all_args.get(DS, {}).get(k)) for DS in a.datasets if DS in all_args])
        write_tex(os.path.join(a.out_dir, 'table_settings.tex'), 'Settings of the reference model per dataset.', 'tab:settings',
                  ["Setting"] + [s["dataset"] for s in settings],
                  [[k.replace('_', ' ')] + [s[k] for s in settings] for k in keys[1:]],
                  'From the runs\' recorded options (args.json); every option is in settings.csv. Parameters: trainable parameters '
                  'of the fitted model. Epochs: as fitted (fixed unless chosen out-of-fold). Partitions: the subgraph spacing the '
                  'model reads. Raw anchor: True, the anchor read from the raw values; False, from the feature key when it holds '
                  'the marker, else from the raw values or the cell metadata (CosMx: the S100B protein stain of the cell '
                  'metadata, which the gene feature key does not hold).')
    if data_rows:
        with open(os.path.join(a.out_dir, 'datasets.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data_rows[0])); w.writeheader(); w.writerows(data_rows)
        write_tex(os.path.join(a.out_dir, 'table_datasets.tex'), 'Datasets.', 'tab:datasets',
                  ["Dataset", "Graphs", "Label 1 / 0", "Cells", "Cells per graph", "Markers"],
                  [[r["dataset"], r["graphs"], f'{r["label_1"]} / {r["label_0"]}', r["cells"], r["cells_per_graph"], r["markers"]] for r in data_rows],
                  'Cells per graph: median (range).')

    import torch
    sw = [("python", platform.python_version()), ("platform", platform.platform()),
          ("SORBET", getattr(__import__('SORBET'), '__version__', 'n/a')),
          ("cuda", torch.version.cuda or 'none'), ("cudnn", str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else 'none')]
    for pkg in PACKAGES:
        try: sw.append((pkg, metadata.version(pkg)))
        except metadata.PackageNotFoundError: sw.append((pkg, 'not installed'))
    with open(os.path.join(a.out_dir, 'software.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["software", "version"]); w.writerows(sw)
    env_files = [n for n in ('pip_freeze.txt', 'r_packages.csv') if os.path.exists(os.path.join('/opt/sorbet', n))]
    for n in env_files: shutil.copy(os.path.join('/opt/sorbet', n), os.path.join(a.out_dir, n))

    with open(os.path.join(a.out_dir, 'statistics_registry.csv'), 'w', newline='') as f:
        # reported_in names the Supplementary items by label ({stab:<label>}, {sfig:<label>}); written by number when
        # R_si_numbers.json (docs/revision/build_si.sh, from the supplement's .aux) is present, by label otherwise
        import re
        nf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "R_si_numbers.json")
        num = json.load(open(nf)) if os.path.exists(nf) else {}
        if not num: print("WARN: R_si_numbers.json not found: statistics_registry.csv names the Supplementary items by label")
        res = lambda v: re.sub(r"\{((?:stab|sfig):[^}]+)\}", lambda m: str(num.get(m.group(1), m.group(0))), v) if isinstance(v, str) else v
        w = csv.writer(f); w.writerow(REGISTRY_FIELDS); w.writerows([[res(v) for v in r] for r in REGISTRY])
    write_tex(os.path.join(a.out_dir, 'table_statistics.tex'), 'Statistical tests, all analyses.',
              'tab:statistics', ["Script", "Family", "Unit", "Test", "Correction", "Effect size"], [r[1:7] for r in REGISTRY],
              colspec='p{1.2cm}p{3.2cm}p{1.4cm}p{3.4cm}p{3.2cm}p{2.8cm}')
    if not a.no_training_index: training_index(a.datasets, a.out_dir, {ds: [v[0]] for ds, v in over.items()})
    print(f'-> {a.out_dir}: settings.csv, table_settings.tex, datasets.csv, table_datasets.tex, panel_<dataset>.csv, software.csv, '
          f'statistics_registry.csv, table_statistics.tex' + ''.join(f', {n}' for n in env_files))
