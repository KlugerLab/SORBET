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
    statistics_registry.csv, table_statistics.tex   every statistical test of the pipeline: the script, the family of
                                         tests, the test, its multiple-testing correction and its effect size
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
# script, family of tests, test, correction, effect size
REGISTRY = [
    ("1_3 / 1_6", "per dataset: each method or ablation row vs SORBET", "corrected resampled t-test of the paired split AUROC "
     "differences (Nadeau & Bengio 2003); for the published methods also DeLong's test of the pooled AUROC", "none for the "
     "ablation rows (each reported, not a discovery family); Holm over the eight published methods per dataset (1_6)",
     "split-mean dAUROC with the corrected t 95% CI; pooled dAUROC with the paired bootstrap 95% CI"),
    ("1_6", "per dataset: SORBET vs each null (permuted labels, shuffled cells, rewired graph)", "add-one null tail fraction (permuted labels: descriptive comparison of individual fits with the reference mean; "
     "spatial nulls: per randomization seed)", "none (three primary controls)",
     "SORBET minus the null mean AUROC; the null's 2.5-97.5th percentiles"),
    ("1_4", "per dataset: each clinical biomarker", "the biomarker's AUROC in the same CV splits", "none", "AUROC with bootstrap CI"),
    ("1_7", "the heterogeneity metrics of the out-of-fold patch logits (units)", "Mann-Whitney by label; Spearman with the "
     "probability and its confidence; Mann-Whitney misclassified vs correct; Kruskal-Wallis across categories",
     "Benjamini-Hochberg over the metrics (by label); permuted-label count of discoveries", "Cliff's delta with bootstrap 95% CI; Spearman rho"),
    ("1_8", "the clinical covariates (table 1); per covariate, SORBET's score adjusted for it; the batch", "Fisher's exact / "
     "permutation chi-square / Mann-Whitney; likelihood-ratio test of the score in a logistic model; permutation test of the "
     "score's batch AUROC within labels", "Benjamini-Hochberg over the covariates (table 1); none for the primary adjusted models",
     "Cramer's V, Cliff's delta; odds ratio per SD with 95% CI; AUROC within covariate levels"),
    ("3_1", "per p and direction: all cells", "label-permutation test of the IDWS score (anchor graphs' labels permuted, "
     "within --groups; own label fixed); descriptive", "Benjamini-Hochberg (q_high, q_low)", "z against the permutation null"),
    ("3_1", "per p: the samples (all cells; per cell type; per niche type)", "AUROC of the samples' excess against their labels, "
     "label permutations with the excess recomputed; absolute and relative to the sample's other cells", "Benjamini-Hochberg over "
     "the types (niche types) per p and test", "AUROC, Cliff's delta"),
    ("4_2", "per family (abundance, observed / expected): the units' values", "Mann-Whitney U of the units (patients or graphs) "
     "by label", "Benjamini-Hochberg within each family; permuted-label count of discoveries", "Cliff's delta with bootstrap 95% CI"),
    ("4_2", "composition: per niche type, the centre states' shares", "PERMANOVA (Hellinger, label permutations) per niche type, "
     "then Mann-Whitney U per state in the selected niche types", "Benjamini-Bogomolov (BH selection of niche types, BH within "
     "scaled by k / R); permuted-label count of discoveries", "pseudo-F; Cliff's delta with bootstrap 95% CI"),
    ("4_3", "per niche x state group: the markers", "moderated t (limma; limma-trend on log CPM for counts) of the units' "
     "pseudobulk; per group a permutation omnibus (mean squared moderated t)", "Benjamini-Bogomolov (q_bb; groups selected by BH "
     "on the omnibus p); BH over all tests (q_all); permuted-label count of discoveries", "difference of the label means, Cliff's delta"),
    ("4_3", "per selected group and collection: the gene sets", "GSEA (moderated-t ranking) against patient-label permutations",
     "GSEA FDR (pooled NES null) within each group and collection", "NES, leading edge"),
    ("5_3", "all sCCA components x quantities (rho, mean u, mean v)", "label-permutation test of the units' AUROC (two-sided)",
     "Benjamini-Hochberg (permutation_q)", "AUROC with stratified bootstrap 95% CI"),
    ("5_4", "per collection and test: the gene sets of every component and side", "GSEA enrichment score against random gene sets of the "
     "same size (p_gene) and against the components of spatially permuted tissue (5_2 null; empirical p of |ES|, p_scca_emp); "
     "over-representation among the selected genes (hypergeometric)", "Benjamini-Hochberg within each collection (all "
     "components, sides and sets of a collection together), per test (q, q_scca)", "NES, leading edge"),
    ("5_7", "per component, pole and annotation column: the marker categories", "over-representation among the pole's selected "
     "genes (hypergeometric against the annotated panel)", "Benjamini-Hochberg within the component, pole and column",
     "ratio observed / expected"),
    ("5_8", "per tissue: global Moran's I of each component's cell variate; per cell: local Moran's I", "permutation of the "
     "variate within the tissue (random) and within cell types (layout); conditional permutations for the local I (two-sided p)",
     "Benjamini-Hochberg over the tissues per component (global I, per tissue); over each tissue's cells (local I)", "I, I minus the layout "
     "expectation; I2 and the between-tissue SD (random-effects)"),
    ("5_8", "label tests: primary, the hotspot fraction per named pole; secondary, outlier fraction, domain size, global I "
     "and its excess per component", "Mann-Whitney U of the tissues by label (right-censored domain sizes ranked last)",
     "Benjamini-Hochberg over the poles (primary; technical components left out); within each quantity (secondary)",
     "Cliff's delta"),
    ("5_9", "SORBET refitted on k directions (sCCA, PCA, random draws) vs every marker", "corrected resampled t-test of the "
     "paired split AUROC differences; sCCA against the random draws by rank", "none (primary comparisons; the "
     "empirical p of the rank is at least 1 / (draws + 1))", "dAUROC; difference from the draws' mean in their SDs"),
    ("5_5", "the genes selected on the cell side by the kept sCCA components vs the combined model's top markers",
     "one-sided hypergeometric test of the overlap (reasoning.marker_agreement.selection_overlap)", "none (a single test)",
     "overlap against its expectation"),
    ("4_6", "CosMx, post hoc and descriptive: same-label CPS excess by label; spread and mixing of the CPS z per tissue between "
     "best-response classes; islands of Responder-like cells; program scores near and far from islands; prediction classes",
     "Mann-Whitney U; Kruskal-Wallis over the four classes; label permutation among Responder tissues (PR share); Wilcoxon "
     "signed-rank over tissues (programs)", "Benjamini-Hochberg over exponents within each measure and test, and within each "
     "block of the island tests; none for the prediction classes", "Cliff's delta (first-named class minus the second), medians"),
    ("4_7", "the 4_2 / 4_3 tests refitted at other k-means seeds, niche types matched to the reference fit by centroid",
     "none of its own (each fit's tests as 4_2 / 4_3)", "as 4_2 / 4_3 within each fit", "fits with q < 0.05 of the fits made and "
     "of the fits in which the niche type is matched (Jaccard >= 0.3); ARI and Jaccard against the reference"),
    ("1_12", "per method comparison of 1_6: the smallest AUROC difference detectable with its corrected standard error",
     "none (a power calculation from the corrected resampled t-test: two-sided alpha 0.05, power 0.8; Holm-adjusted alpha "
     "alongside)", "not applicable", "minimal detectable difference; the patients needed to detect the observed difference"),
    ("4_4", "CosMx: Responder-like cells (IDWS z > 2) per Non-responder tissue, SD vs PD (primary); other p, region "
     "presence, clinical columns (secondary)", "Mann-Whitney U (primary, a single test); Fisher's exact; "
     "Kruskal-Wallis / Spearman", "none (primary); Benjamini-Hochberg over the clinical columns", "Cliff's delta with "
     "bootstrap 95% CI; odds ratio; Spearman rho"),
    ("4_4", "CosMx: neighbour log2 observed / expected per pair of cell types and hop (expected: states permuted within the "
     "tissue)", "one-sample Wilcoxon against 0 (enrichment); Mann-Whitney U by label; Kruskal-Wallis by best response",
     "Benjamini-Hochberg over the primary pairs (hop 1), and separately over every pair per hop and test",
     "Cliff's delta with bootstrap 95% CI"),
    ("4_4", "CosMx robustness of the relative IDWS and neighbour results", "per slide, leave one tissue out, labels permuted "
     "within slides (permutation p), thresholds", "none (checks of the primary results)", "Cliff's delta, AUROC"),
    ("1_11", "Moran's I of the out-of-fold patch logits per tissue: across the cohorts", "Kruskal-Wallis across the cohorts; "
     "by label within a cohort from 1_7", "none (one test across the cohorts); 1_7's Benjamini-Hochberg within a cohort",
     "median Moran's I per cohort; Cliff's delta"),
    ("4_8", "out-of-fold evidence per niche type and cell type: each group's mean out-of-fold logit minus its tissue's mean, "
     "signed by the tissue's label; its alignment with the sCCA variates", "Wilcoxon signed-rank over tissues; Mann-Whitney U "
     "by label (alignment)", "none (descriptive)", "signed difference, share of tissues with a positive value, AUROC of the "
     "group's mean out-of-fold score"),
    ("4_9", "CosMx: the share of one cell state's cells in each niche type, per tissue", "Mann-Whitney U by label",
     "Benjamini-Hochberg over the niche types (descriptive; the state chosen after 4_2)", "Cliff's delta, medians"),
    ("4_10", "CODEX: the cores without the defining niche, per patient (score, composition, score per cell type, markers, "
     "contacts)", "Mann-Whitney U by label", "Benjamini-Hochberg within each family", "AUROC, medians"),
    ("5_2", "sCCA component selection: each leading component's held-out canonical correlation against its permutation null",
     "permutation test (each graph's profiles permuted within expression clusters), with fold stability", "sequential (the "
     "components kept in order while p < alpha and the stability passes its threshold)", "held-out canonical correlation "
     "against the null; fold stability"),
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
        w = csv.writer(f); w.writerow(["script", "family", "test", "correction", "effect_size"]); w.writerows(REGISTRY)
    write_tex(os.path.join(a.out_dir, 'table_statistics.tex'), 'Statistical tests, their families, corrections and effect sizes.',
              'tab:statistics', ["Script", "Family", "Test", "Correction", "Effect size"], REGISTRY,
              colspec='p{1.4cm}p{3.4cm}p{3.6cm}p{3.4cm}p{3cm}')
    if not a.no_training_index: training_index(a.datasets, a.out_dir, {ds: [v[0]] for ds, v in over.items()})
    print(f'-> {a.out_dir}: settings.csv, table_settings.tex, datasets.csv, table_datasets.tex, panel_<dataset>.csv, software.csv, '
          f'statistics_registry.csv, table_statistics.tex' + ''.join(f', {n}' for n in env_files))
