"""Supplementary Data 1-5 of the paper, as zipped CSV files, from the stage outputs (no fitting).

    1  Marker panels and annotations  outputs/report/panel_{cosmx,imc,codex}.csv with the marker categories and their evidence
                                      (resources/marker_categories/<cohort>.csv), and the CosMx gene-set collections
                                      (resources/gene_sets/: MSigDB Hallmark and the curated sets, with their panel genes)
    2  Fit, model size, held-out      outputs/report/overfitting.csv, and the diagnostics of every method
       performance, diagnostics       (diagnostics_runs.csv, diagnostics_heist.csv of external/diagnose_published.py)
    3  Concordance of the marker      outputs/<D>/reasoning/statistics/marker_concordance.csv (pairs of readouts) and
       readouts                       marker_concordance_scores.csv (the per-marker scores of every readout)
    4  Cell-type label of every cell  outputs/<D>/reasoning/statistics/cell_states_types.csv, with a key to the type codes
                                      and per-type counts (cell_states_types_summary.csv). graph and vertex are the
                                      identifiers used throughout the analysis; vertex is the source cell id (CosMx: the
                                      cell id within its field of view; IMC: the ROI cell id; CODEX: CellID of the
                                      published cell table)
    5  sCCA components, kept only     outputs/<D>/reasoning/statistics/scca_loadings_{x,y}.csv (canonical weights),
                                      scca_structure.npz (structure correlations: each marker's within-tissue correlation
                                      with its side's variate) and scca_component_summary.csv (kept components, pole
                                      names, technical flag); one long table per cohort, ranked per component, side and
                                      block by |structure correlation|

Each item is written as outputs/supplementary_data/Supplementary_Data_<n>.zip holding its CSV files and a
README.txt describing the columns.

Usage (from the repository root):
    python3 scripts/R_supplementary_data.py [--outputs outputs] [--out_dir outputs/supplementary_data]
"""
import os, io, argparse, zipfile

import numpy as np
import pandas as pd

COHORTS = [("CosMx", "cosmx", "CosMx melanoma"), ("IMC", "imc", "IMC NSCLC"), ("CODEX", "codex", "CODEX CRC")]
COSMX_TYPES = {"B.cell": "B cell", "CAF": "cancer-associated fibroblast", "Endo.": "endothelial cell", "Macrophage": "macrophage",
               "Mal": "malignant cell", "NK": "NK cell", "T.CD4": "CD4+ T cell", "T.CD8": "CD8+ T cell", "T.cell": "other T cell",
               "unassigned": "unassigned (no confident reference match)"}

def write_zip(path: str, tables: dict, readme: str):
    """tables: file name -> DataFrame; readme: the README.txt text
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme.strip() + "\n")
        for name, df in tables.items():
            buf = io.StringIO(); df.to_csv(buf, index=False); z.writestr(name, buf.getvalue())
    print("wrote", path, "(" + ", ".join(f"{n}: {len(d)} rows" for n, d in tables.items()) + ")")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENESETS = os.path.join(ROOT, "resources", "gene_sets")
# the papers of the curated gene-set files (Supplementary Methods cites them)
CURATED_REF = {"ayers_2017": "Ayers et al. 2017", "bagaev_2021": "Bagaev et al. 2021", "cabrita_2020": "Cabrita et al. 2020",
               "danaher_2017": "Danaher et al. 2017", "hoek_2006": "Hoek et al. 2006; Widmer et al. 2012", "jerby-arnon_2018": "Jerby-Arnon et al. 2018",
               "sade-feldman_2018": "Sade-Feldman et al. 2018", "tirosh_2016": "Tirosh et al. 2016", "tsoi_2018": "Tsoi et al. 2018"}

def _gene_symbols():
    """SORBET.data_handling.gene_symbols, loaded from its file (the package imports need the graph dependencies)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gene_symbols", os.path.join(ROOT, "SORBET", "data_handling", "gene_symbols.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def gene_sets_cosmx(o, panel_markers, min_size=4, max_size=300):
    """The gene-set collections tested on the CosMx panel: one row per set (Hallmark, curated primary, curated secondary).

    Symbols are harmonized to HGNC on both sides, as in the enrichment scripts. The panel sizes are checked against the
    sizes the enrichment tested (scca_enrichment.csv), when that output is present.
    """
    import glob
    gs = _gene_symbols(); sm = gs.load_symbol_map(GENESETS)
    panel = set(gs.harmonize(list(panel_markers), sm))
    primary = [l.strip() for l in open(os.path.join(GENESETS, "curated", "primary.txt")) if l.strip() and not l.startswith("#")]
    rows = []
    files = [("Hallmark", f) for f in sorted(glob.glob(os.path.join(GENESETS, "h.all.v*.symbols.gmt")))] + \
            [("curated", f) for f in sorted(glob.glob(os.path.join(GENESETS, "curated", "*.gmt")))]
    assert len(files) > 1, f"no gene-set files under {GENESETS}"
    for kind, fp in files:
        stem = os.path.basename(fp).replace(".gmt", "")
        for line in open(fp):
            t = line.rstrip("\n").split("\t")
            if len(t) <= 2: continue
            genes = sorted(set(gs.harmonize([g for g in t[2:] if g.strip()], sm))); inp = sorted(set(genes) & panel)
            if kind == "Hallmark":
                col, src, ref = "Hallmark", stem.replace(".symbols", ""), "Liberzon et al. 2015 (MSigDB)"
            else:
                col, src, ref = ("curated primary" if t[0] in primary else "curated secondary"), stem, CURATED_REF.get(stem, "")
            rows.append({"collection": col, "set": t[0], "source": src, "reference": ref, "published_genes": len(genes),
                         "panel_genes": len(inp), "tested": "yes" if min_size <= len(inp) <= max_size else "no", "panel_gene_list": " ".join(inp)})
    df = pd.DataFrame(rows)
    assert not df.duplicated(["set"]).any(), "a gene-set name appears twice"
    enr = os.path.join(o, "CosMx", "reasoning", "statistics", "scca_enrichment.csv")
    if os.path.exists(enr): # the tested sizes of the enrichment must be the panel sizes here
        E = pd.read_csv(enr).drop_duplicates(["collection", "set"]).set_index("set")["size"]
        tested = df[df.tested == "yes"].set_index("set").panel_genes
        common = tested.index.intersection(E.index)
        assert (E.loc[common].astype(int) == tested.loc[common]).all(), "gene sets: panel sizes differ from the enrichment's"
        assert len(common) == len(tested), "gene sets: tested sets missing from the enrichment output"
    return df

def item1(o):
    t = {}
    for _, k, _ in COHORTS:
        p = pd.read_csv(f"{o}/report/panel_{k}.csv").drop(columns=["index"], errors="ignore")[["marker"]]
        cat = pd.read_csv(os.path.join(ROOT, "resources", "marker_categories", f"{k}.csv")).rename(columns={"hgnc_symbol": "gene_symbol"})
        missing = set(p.marker) - set(cat.marker)
        assert not missing, f"panel_{k}: markers without a category row: {sorted(missing)[:5]}"
        m = p.merge(cat, on="marker", how="left") # the model's marker order, every category column
        lead = ["marker", "lineage", "function", "gene_symbol"]
        t[f"panel_{k}.csv"] = m[lead + [c for c in m.columns if c not in lead]]
    t["gene_sets_cosmx.csv"] = gene_sets_cosmx(o, t["panel_cosmx.csv"].marker)
    return t, """Supplementary Data 1. Marker panels and annotations of the three cohorts, and the gene-set collections tested on the CosMx panel.
panel_cosmx.csv (960 RNA targets of the CosMx 1000-plex panel analyzed; negative-control probes excluded), panel_imc.csv
(29 IMC channels after removing background channels), panel_codex.csv (56 CODEX markers), in the model's marker order.
Columns: marker (name as in the data), lineage and function (the marker categories), gene_symbol (HGNC symbol; ';' between
several targets) and the evidence behind the categories. Protein panels (IMC, CODEX; curated): go_support, go_evidence,
go_check (the Gene Ontology term supporting the function category, the annotation behind it and whether it supports the
category), lineage_evidence, lineage_check (the Human Protein Atlas cell types matching the lineage and whether they support
it), note. CosMx (by rule from the Human Protein Atlas single-cell classification): hpa_specificity, hpa_groups, hpa_cluster.
gene_sets_cosmx.csv: collection (Hallmark, curated primary, curated secondary; q values are computed within each), set,
source (file), reference, published_genes (unique HGNC symbols of the set), panel_genes (those on the CosMx panel),
tested (yes when the set keeps 4-300 panel genes), panel_gene_list (space-separated)."""

def item2(o):
    t = {"fit_model_size_heldout.csv": pd.read_csv(f"{o}/report/overfitting.csv")}
    for name, f in [("diagnostics_methods.csv", "diagnostics_runs.csv"), ("diagnostics_heist.csv", "diagnostics_heist.csv")]:
        fp = f"{o}/report/{f}"
        assert os.path.exists(fp), f"{fp} missing: run external/diagnose_published.py first"
        t[name] = pd.read_csv(fp)
    return t, """Supplementary Data 2. Fit, model size and diagnostics of every method.

fit_model_size_heldout.csv: one row per dataset and method (SORBET, its variants, the learned graph convolutions and the
generic baselines). Columns: dataset; method; row (variant code); kind; run (run name pattern); runs, seeds, splits (fits
summarized); n_parameters (trainable parameters); train_auroc / test_auroc (mean AUROC on the training / test graphs) with
_sd (SD over splits); gap_auroc (train minus test); train_logloss / test_logloss / gap_logloss likewise; seed_sd_auroc
(SD of the test AUROC across seeds, mean over splits); selected (epoch selection on inner folds used); epoch_median /
epoch_q25 / epoch_q75 (selected epoch, learned convolutions only).

diagnostics_methods.csv: one row per dataset and method (SORBET, the published methods and the generic and clinical
baselines), from the saved predictions; no method is refit. Columns: dataset; method; role; run; splits; auroc and
auroc_sd (split-mean test AUROC and its SD over splits); above / at_half / below (splits with a test AUROC above, at or
below 0.5) and sign_p (two-sided sign test of above against below); constant_folds (proportion of test folds in which every
tissue receives the same prediction, so that the AUROC is exactly 0.5); tied and mixed (mean proportion of tied predictions,
and of ties between tissues of different labels); auroc_lo / auroc_hi (split-mean AUROC with every tie broken against /
for the true label); train_auroc and train_splits (mean AUROC on the training graphs, where recorded); null_runs, null_q
and null_p (the position of the split-mean AUROC in the split-mean AUROCs of SORBET refit with permuted labels: number of
null fits, quantile and empirical two-sided p).

diagnostics_heist.csv: one row per dataset, for HEIST. Columns: dataset; run; selection_splits; best_epoch_median,
best_epoch_zero and best_val_auroc_mean / best_val_auroc_one (the epoch of the classification head kept by the
validation AUROC: its median, the proportion of splits that keep epoch 0, the untrained head, and the mean validation AUROC
and proportion of splits at validation AUROC 1); embed_splits, embed_lr_auroc, embed_lr_sd, embed_lr_below and
embed_lr_above (HEIST's frozen tissue embeddings classified by a standardized L2 logistic regression, C = 0.1, on the
same splits: split-mean AUROC, its SD and the splits below / above 0.5); embed_null_draws, embed_null_mean,
embed_null_lo and embed_null_hi (the same regression with the training labels permuted: draws per split, mean and 95%
range of the split-mean AUROC); heist_auroc and heist_null_q (HEIST's own split-mean AUROC and its quantile in that null)."""

def item3(o):
    t = {}
    for D, k, _ in COHORTS:
        s = f"{o}/{D}/reasoning/statistics"
        t[f"concordance_pairs_{k}.csv"] = pd.read_csv(f"{s}/marker_concordance.csv")
        t[f"marker_scores_{k}.csv"] = pd.read_csv(f"{s}/marker_concordance_scores.csv")
    return t, """Supplementary Data 3. Concordance of the marker readouts, three cohorts.
marker_scores_<cohort>.csv: one row per marker, one column per readout (tissue mean, the moderated t of the tissue mean of each marker; model_weight and
model_contribution, the linear-layer weight and its mean contribution; sCCA C<k>, the structure correlation on each kept
component; niche N<k>:<type>, the moderated t of the TCN marker tests per niche and center type; empty where a readout
does not cover the marker).
concordance_pairs_<cohort>.csv: one row per pair of readouts: n (markers in common), k (top-k compared), rho / rho_abs
(Spearman correlation of the scores / of their absolute values), jaccard and jaccard_random (overlap of the top-k
markers, observed and expected at random), sign_agreement (proportion of shared top markers with the same sign),
n_shared_top."""

def item4(o):
    t, keys = {}, []
    for D, k, name in COHORTS:
        s = f"{o}/{D}/reasoning/statistics"
        d = pd.read_csv(f"{s}/cell_states_types.csv").rename(columns={"vertex": "cell", "state": "cell_type"})
        t[f"cell_types_{k}.csv"] = d
        summ = pd.read_csv(f"{s}/cell_states_types_summary.csv").rename(columns={"state": "cell_type"})
        summ.insert(0, "cohort", name)
        summ.insert(2, "description", summ.cell_type.map(COSMX_TYPES) if k == "cosmx" else summ.cell_type)
        keys.append(summ)
    t["cell_type_key.csv"] = pd.concat(keys, ignore_index=True)
    return t, """Supplementary Data 4. Cell-type label of every cell, three cohorts.
cell_types_<cohort>.csv: graph (the patient graph identifier used throughout the analysis; the graph name carries the
label), cell (the source cell id: CosMx, the cell id within its field of view; IMC, the ROI cell id; CODEX, CellID of the
published cell table) and cell_type.
CosMx: scVI reference mapping to GSE115978 (Methods, Cell Typing); NSCLC: marker gates on the normalized intensities (without the intensity correction);
CRC: the published cluster annotation of Schurch et al. 2020.
cell_type_key.csv: per cohort and type, the description, cells, fraction, graphs_with_state (graphs holding the type),
median_graph_fraction and coherence (spatial coherence: > 1, the type clusters in space, as cell types do; about 1,
scattered)."""

def _component_range(kept: list, technical: list) -> str:
    """'C1-C6, C5 technical' from the kept components (in order) and the technical ones among them"""
    span = kept[0] if len(kept) == 1 else f"{kept[0]}-{kept[-1]}"
    assert kept == [f"C{i}" for i in range(1, len(kept) + 1)], f"components not C1..C{len(kept)}: {kept}"
    return span + (f", {' and '.join(technical)} technical" if technical else "")

def item5(o):
    t, kept_note, technical_note = {}, [], []
    short = {"cosmx": "CosMx", "imc": "NSCLC", "codex": "CRC"}
    for D, k, _ in COHORTS:
        s = f"{o}/{D}/reasoning/statistics"
        summ = pd.read_csv(f"{s}/scca_component_summary.csv")
        kept = list(dict.fromkeys(summ.component))
        tech_c = [c for c in kept if int(summ[summ.component == c].technical.max())]
        kept_note.append(f"{short[k]} {_component_range(kept, tech_c)}")
        technical_note += [f"{short[k]} {c}" for c in tech_c]
        z = np.load(f"{s}/scca_structure.npz")
        lx, ly = pd.read_csv(f"{s}/scca_loadings_x.csv"), pd.read_csv(f"{s}/scca_loadings_y.csv")
        assert (lx.marker.values == z["markers"]).all() and (ly.column.values == z["ycols"]).all(), f"{D}: row order differs"
        rows = []
        for c in kept:
            ci = int(c[1:]) - 1
            tech = int(summ[summ.component == c].technical.max())
            x = pd.DataFrame({"component": c, "technical": tech, "side": "cell", "block": "own", "marker": lx.marker,
                              "head_weight": np.nan, "weight": lx[c].values, "structure_correlation": z["sx"][ci]})
            y = pd.DataFrame({"component": c, "technical": tech, "side": "subgraph", "block": ly.block, "marker": ly.marker,
                              "head_weight": ly.head_weight, "weight": ly[c].values, "structure_correlation": z["sy"][ci]})
            for part in (x, y):
                part["rank"] = part.groupby("block").structure_correlation.transform(lambda v: v.abs().rank(ascending=False, method="first")).astype(int)
                rows.append(part.sort_values(["block", "rank"], key=lambda v: v.map({"own": 0, "hop1": 1, "hop2": 2}) if v.name == "block" else v))
        t[f"scca_{k}.csv"] = pd.concat(rows, ignore_index=True)
        t[f"scca_poles_{k}.csv"] = summ[["component", "pole", "name", "technical", "top_genes", "carried_by", "heldout_corr", "null_mean"]]
    return t, f"""Supplementary Data 5. Sparse CCA components kept in each cohort ({'; '.join(kept_note)}).
scca_<cohort>.csv: one row per component, side, block and marker. side: cell (each cell's standardized profile) or
subgraph (the pooled, standardized representation of the subgraph containing the cell); block: own (the cell's or the
subgraph's own profile columns), hop1 / hop2 (the one- and two-hop neighbor means; subgraph side only); head_weight: the
model's linear-layer weight of the subgraph column; weight: the canonical weight (sparse on the cell side; zero = not selected);
structure_correlation: the marker's within-tissue correlation with its side's variate (sign aligned so that the
subgraph-side vector points toward a higher subgraph logit); rank: by |structure correlation| within component, side
and block; technical: 1 for a component not interpreted ({', '.join(technical_note) if technical_note else 'none'}).
scca_poles_<cohort>.csv: per component and pole (+ / -), the assigned name, technical flag, top genes, the cell types
that carry the pole, the held-out canonical correlation and the mean of the spatial permutation null."""

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out_dir", default="outputs/supplementary_data")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for n, fn in enumerate([item1, item2, item3, item4, item5], 1):
        tables, readme = fn(a.outputs)
        write_zip(os.path.join(a.out_dir, f"Supplementary_Data_{n}.zip"), tables, readme)
