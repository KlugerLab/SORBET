"""Cells dropped at graph building, per cohort: the cells without a neighbour under each cohort's rule (no fitting).

Each cohort's graphs keep only the cells with at least one neighbour in a native graph, before the model's k-nearest-
neighbour edges are built:
    NSCLC (IMC)      the touching graph of the published segmentation (0_preprocess_imc_nsclc.py load_c1_patient)
    CRC (CODEX)      pairs of cells closer than the distance at which cells have about ten neighbours on average, per
                     patient, with the cores laid side by side (0_preprocess_codex_crc.py load_table, load_codex_patient)
    melanoma (CosMx) kept cells (cropped, >= 100 transcripts) without a kept neighbour within 1.5 mean cell widths
                     (0_preprocess_cosmx_summary.py, read from its cohort_accounting.csv)
The loaders of the preprocessing scripts are imported, so the rule is the one that built the graphs.

Output (--out, default outputs/report/cell_accounting.csv): per cohort, cells before graph building, cells dropped
(no neighbour) and cells in the graphs; the last is checked against the reported cell counts of the graphs.

Usage (from the repository root, on the machine with data/; after 0_preprocess_cosmx_summary.py):
    python3 scripts/0_cell_accounting.py [--imc_dir data/IMC/raw_data/] [--codex_dir data/CODEX/raw_data/]
        [--cosmx_accounting outputs/CosMx/qc/cohort_accounting.csv] [--out outputs/report/cell_accounting.csv]
"""
import os, sys, csv, argparse, importlib.util
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
EXPECTED = {"NSCLC (IMC)": 36081, "CRC (CODEX)": 256926, "melanoma (CosMx)": 75160} # cells in the graphs, as reported

def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def imc(raw_dir):
    m = load("0_preprocess_imc_nsclc.py")
    before = kept = 0
    for sub, label in (("DCB", 1), ("NDB", 0)):
        d = os.path.join(raw_dir, sub)
        for f in sorted(x for x in os.listdir(d) if x.lower().endswith('.csv')): # the ROI cell tables only
            with open(os.path.join(d, f)) as fh: before += sum(1 for _ in fh) - 1 # rows of the ROI's cell table
            graph, _ = m.load_c1_patient(os.path.join(d, f), label)
            kept += len(graph.get_vertices())
    return before, kept

def codex(raw_dir):
    m = load("0_preprocess_codex_crc.py")
    opts = SimpleNamespace(processed_data_dir=raw_dir, core_layout="offset", core_gap=1000.0, core_column="spots")
    data = m.load_table(opts)
    raw, cleaned = m.extract_codex_markers(data)
    before = kept = 0
    for p in sorted(set(data["patients"])):
        before += int((data["patients"] == p).sum())
        _, graph, _ = m.load_codex_patient(data, p, raw, cleaned)
        kept += len(graph.get_vertices())
    return before, kept

def cosmx(fpath):
    with open(fpath) as fh:
        r = next(x for x in csv.DictReader(fh) if x["run"] == "both" and x["scope"] == "analysed FOVs")
    return int(r["kept"]), int(r["in_graphs"])

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imc_dir", default="data/IMC/raw_data/")
    p.add_argument("--codex_dir", default="data/CODEX/raw_data/")
    p.add_argument("--cosmx_accounting", default="outputs/CosMx/qc/cohort_accounting.csv")
    p.add_argument("--out", default="outputs/report/cell_accounting.csv")
    a = p.parse_args()
    rows = []
    for name, fn, arg in [("melanoma (CosMx)", cosmx, a.cosmx_accounting), ("NSCLC (IMC)", imc, a.imc_dir), ("CRC (CODEX)", codex, a.codex_dir)]:
        before, kept = fn(arg)
        rows.append({"dataset": name, "cells_before_graph": before, "dropped_no_neighbor": before - kept, "cells_in_graphs": kept})
        print(f"{name}: {before} cells before graph building, {before - kept} without a neighbour dropped, {kept} in the graphs"
              + ("" if kept == EXPECTED[name] else f"  DIFFERS from the reported count ({EXPECTED[name]})"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)
