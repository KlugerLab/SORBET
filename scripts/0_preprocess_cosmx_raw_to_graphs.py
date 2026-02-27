"""
Preprocess CosMx from RAW expression matrices to OmicsGraph .h5py files.

Uses raw exprMat files (Run5612_TMA1_exprMat_file.csv, Run5619_TMA2_exprMat_file.csv)
for expression, and processed_data for spatial structure (metadata with positions,
precomputed graph edges). TMA mapping and clinical metadata can come from raw or processed.

Usage:
  python scripts/0_preprocess_cosmx_raw_to_graphs.py \
    --raw_data_dir /banach1/joe/SORBET_raw/data/CosMx/raw_data/8\ Metadata \
    --processed_data_dir /banach1/joe/SORBET_raw/data/CosMx/processed_data \
    --output_data_dir data/CosMx/graphs

If raw_data_dir does not contain clinical/mapping CSVs, they are read from processed_data_dir.
"""
import os
import argparse
import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling

parser = argparse.ArgumentParser(description="CosMx raw exprMat -> OmicsGraph (using processed spatial structure)")
parser.add_argument("--raw_data_dir", default="/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata",
                    help="Directory with Run5612_TMA1_exprMat_file.csv, Run5619_TMA2_exprMat_file.csv")
parser.add_argument("--processed_data_dir", default="/banach1/joe/SORBET_raw/data/CosMx/processed_data",
                    help="Directory with metadata_*.csv, graph_*_dist_3xradius.csv (for spatial structure)")
parser.add_argument("--output_data_dir", default="data/CosMx/graphs", help="Output directory for .h5py graphs")
parser.add_argument("--qc_total_count_percentile", type=float, default=0,
                    help="Keep cells with total count above this percentile per FOV (0 = no filter). E.g. 5 to drop bottom 5%%.")
parser.add_argument("--markers_file", default=None,
                    help="Path to file with one marker name per line; only these markers are used (e.g. from compute_differential_markers.py).")
opts = parser.parse_args()

raw_dir = opts.raw_data_dir
proc_dir = opts.processed_data_dir
output_dirpath = opts.output_data_dir
os.makedirs(output_dirpath, exist_ok=True)


def _read_csv_safe(path, **kwargs):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def _read_excel_safe(path, **kwargs):
    if not os.path.isfile(path):
        return None
    try:
        return pd.read_excel(path, **kwargs)
    except Exception:
        return None


# TMA mapping and clinical: prefer raw_dir (CSV), fallback to processed
for d, name in [(raw_dir, "raw"), (proc_dir, "processed")]:
    tma_path = os.path.join(d, "TMA_376_sample_mapping_simplified.csv")
    clin_path_xlsx = os.path.join(d, "TMA_376_clinical_metadata.xlsx")
    clin_path_csv = os.path.join(d, "TMA_376_clinical_metadata.csv")
    if os.path.isfile(tma_path):
        tma_mapping_data = pd.read_csv(tma_path)
        break
else:
    raise FileNotFoundError("TMA_376_sample_mapping_simplified.csv not found in raw or processed dir")

if os.path.isfile(clin_path_csv):
    clinical_metadata = pd.read_csv(clin_path_csv)
elif _read_excel_safe(clin_path_xlsx) is not None:
    clinical_metadata = pd.read_excel(clin_path_xlsx)
else:
    clinical_metadata = pd.read_excel(os.path.join(proc_dir, "TMA_376_clinical_metadata.xlsx"))

tma_mapping = {
    "TMA1_5612": {int(fov): int(cpid) for cpid, fov in
                  tma_mapping_data[tma_mapping_data["TMA1_5612"] != "X"][["CPID", "TMA1_5612"]].values},
    "TMA2_5619": {int(fov): int(cpid) for cpid, fov in
                  tma_mapping_data[tma_mapping_data["TMA2_5619"] != "X"][["CPID", "TMA2_5619"]].values},
}


def map_fov_to_label(fov, is_tma1=False, is_tma2=False):
    if (not is_tma1 and not is_tma2) or (is_tma1 and is_tma2):
        raise ValueError("Specify exactly one of is_tma1 or is_tma2")
    key = "TMA1_5612" if is_tma1 else "TMA2_5619"
    cpid = tma_mapping[key][fov]
    vi = clinical_metadata[clinical_metadata["CPID"] == cpid]["BEST_RESPONSE_BY_SCAN"].values[0]
    return 1 if vi in {"PR", "CR"} else 0


def load_cosmx_patient_raw(fov, raw_markers_df, proc_metadata, proc_edges, markers_list, graph_label, metadata_markers, qc_total_count_percentile=0):
    """Build OmicsGraph for one FOV: expression from raw_markers_df, structure from processed.
    If qc_total_count_percentile > 0, keep only cells with total count above that percentile (per FOV)."""
    # Cells present in raw expression for this FOV
    raw_fov = raw_markers_df[raw_markers_df["fov"] == fov]
    raw_cells = set(raw_fov["cell_ID"].values)
    # Processed metadata for this FOV (defines cell order and metadata columns)
    proc_fov_md = proc_metadata[proc_metadata["fov"] == fov]
    proc_cells = set(proc_fov_md["cell_ID"].values)
    # Intersection so we have both expression and spatial info
    cells_use = raw_cells & proc_cells
    if len(cells_use) == 0:
        return None
    # Keep processed order for consistency with edge list
    cell_list = [c for c in proc_fov_md["cell_ID"].values if c in cells_use]
    # Expression from raw (same marker columns: exclude last 20 neg probes like processed)
    raw_fov = raw_fov.set_index("cell_ID")
    marker_list = raw_fov.loc[cell_list, markers_list].values.astype(np.float64)
    # QC: filter low-quality cells by total count (per FOV)
    if qc_total_count_percentile > 0:
        total_count = np.asarray(marker_list.sum(axis=1)).ravel()
        thresh = np.percentile(total_count, qc_total_count_percentile)
        keep_idx = total_count >= thresh
        if keep_idx.sum() < 2:
            return None
        cell_list = [c for i, c in enumerate(cell_list) if keep_idx[i]]
        marker_list = marker_list[keep_idx]
        cells_use = set(cell_list)
    # Edges: only between cells we keep
    edge_list = proc_edges[(proc_edges["fov"] == fov) & (proc_edges["cell_ID_1"].isin(cells_use)) & (proc_edges["cell_ID_2"].isin(cells_use))][["cell_ID_1", "cell_ID_2"]].values
    edge_list = [tuple(e) for e in edge_list]
    # Metadata for embedding
    sel = lambda cid: proc_fov_md[proc_fov_md["cell_ID"] == cid][metadata_markers].values[0]
    metadata_marker_data = np.array([sel(cid) for cid in cell_list])
    return data_handling.OmicsGraph(
        cell_list, edge_list, marker_list, list(markers_list), graph_label,
        (list(metadata_markers), metadata_marker_data),
    )


# Raw expression matrices
run1_raw = _read_csv_safe(os.path.join(raw_dir, "Run5612_TMA1_exprMat_file.csv"))
run2_raw = _read_csv_safe(os.path.join(raw_dir, "Run5619_TMA2_exprMat_file.csv"))
# Processed metadata and edges (spatial structure)
run1_md = pd.read_csv(os.path.join(proc_dir, "metadata_tma_1_run5612.csv"))
run2_md = pd.read_csv(os.path.join(proc_dir, "metadata_tma_2_run5619.csv"))
run1_edges = pd.read_csv(os.path.join(proc_dir, "graph_tma_1_run5612_dist_3xradius.csv"))
run2_edges = pd.read_csv(os.path.join(proc_dir, "graph_tma_2_run5619_dist_3xradius.csv"))

# Marker columns: first two are fov, cell_ID; exclude last 20 (negative probes) like melanoma script
gene_cols = [c for c in run1_raw.columns if c not in ("fov", "cell_ID")]
markers_list = gene_cols[:-20] if len(gene_cols) > 20 else gene_cols
if opts.markers_file and os.path.isfile(opts.markers_file):
    with open(opts.markers_file) as f:
        want = set(line.strip() for line in f if line.strip())
    markers_list = [m for m in markers_list if m in want]
    if len(markers_list) == 0:
        raise ValueError(f"No markers from {opts.markers_file} found in expression columns.")
    print(f"Using {len(markers_list)} markers from {opts.markers_file}")
mdata_markers_list = run1_md.columns[-10:].tolist()
qc_percentile = float(opts.qc_total_count_percentile)
if qc_percentile > 0:
    print(f"QC filter: keeping cells with total count >= {qc_percentile}th percentile per FOV")

output_graphs = []
output_filepaths = []

# Run 1
for fov in run1_md["fov"].unique():
    if fov == 10:
        print("Skipping FOV 10 in Run 1 (Duplicate)")
        continue
    graph_label = [map_fov_to_label(fov, is_tma1=True)]
    g = load_cosmx_patient_raw(fov, run1_raw, run1_md, run1_edges, markers_list, graph_label, mdata_markers_list, qc_total_count_percentile=qc_percentile)
    if g is None:
        print(f"Skipping Run1 FOV {fov}: no cells in raw/processed intersection (or QC removed all)")
        continue
    output_graphs.append(g)
    output_filepaths.append(os.path.join(output_dirpath, f"run_5612_fov_{fov}.h5py"))

# Run 2
for fov in run2_md["fov"].unique():
    if fov == 18:
        print("Skipping FOV 18 in Run 2 (Insufficient Sequencing Depth)")
        continue
    if fov == 23:
        print("Skipping FOV 23 in Run 2 (Insufficient Cell Density)")
        continue
    graph_label = [map_fov_to_label(fov, is_tma2=True)]
    g = load_cosmx_patient_raw(fov, run2_raw, run2_md, run2_edges, markers_list, graph_label, mdata_markers_list, qc_total_count_percentile=qc_percentile)
    if g is None:
        print(f"Skipping Run2 FOV {fov}: no cells in raw/processed intersection (or QC removed all)")
        continue
    output_graphs.append(g)
    output_filepaths.append(os.path.join(output_dirpath, f"run_5619_fov_{fov}.h5py"))

print(f"Built {len(output_graphs)} graphs from raw expression.")

# Normalize (same as melanoma script)
for graph in output_graphs:
    data_handling.normalize_graph(graph, "log_normalize")
    data_handling.normalize_graph(graph, "total_count")
    data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
    data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")
try:
    data_handling.normalize_dataset_by_mnn(output_graphs, list(range(len(output_graphs))))
    print("Applied MNN batch correction.")
except Exception as e:
    print(f"MNN skipped ({e}). Use normalization_key 'to-range' or 'z-normalize' for training.")

for graph, ofile in zip(output_graphs, output_filepaths):
    data_handling.dump_omicsgraph(graph, ofile)

print(f"Wrote {len(output_filepaths)} graphs to {output_dirpath}")
