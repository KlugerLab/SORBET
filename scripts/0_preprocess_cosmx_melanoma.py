"""Preprocessing of the CosMx melanoma cohort (TMA 376: runs 5612 / TMA1 and 5619 / TMA2) into OmicsGraphs, one per FOV
(label 1 = best response PR / CR, 0 otherwise).

Inputs (--processed_data_dir):
    tma_<t>_run_<r>_processed.csv          per cell (fov, cell_ID, genes..., 20 trailing columns): gene counts
    metadata_tma_<t>_run<r>.csv            per cell: fov, cell_ID and (last 10 columns) cell-level stains / metadata,
                                           stored as the graphs' metadata (e.g. Mean.S100B, the anchor marker)
    graph_tma_<t>_run<r>_dist_3xradius.csv the native cell graph (fov, cell_ID_1, cell_ID_2), the default;
                                           --native_edges: e.g. the 4x-radius files
    cosmx_patient_metadata.csv (--patients) one row per patient (no identifier: the row is the patient): the study's
                                           clinical columns, BEST_RESPONSE_BY_RECIST among them, and the patient's FOVs
                                           in each run (TMA_5612, TMA_5619; empty when not on that TMA, several
                                           separated by ";"). The only clinical input
    --polygons_files Run<r>_TMA<t>-polygons.csv   cell polygons (fov, cell id, x, y per vertex; for --graph)
Excluded FOVs: run 5612 FOV 10 (duplicate), run 5619 FOV 18 (insufficient sequencing depth) and 23 (insufficient cell
density / poor tissue quality).

Graphs (the current analysis defaults):
    cells   the cells of the native 3x-radius graph (with at least one edge): the radius graph defines the cell set, as
            a cell without a neighbour within the radius is dropped. The 3x radius gives the cohort's cell set (75,160
            cells); the 4x-radius files (--native_edges) keep 280 more, small low-count cells, all in run 5619
    edges   --graph knn:6 (default): each cell joined to its 6 nearest cells by the mean of its polygon vertices
            (symmetrized; the same edges the fit's --graph knn:6 builds from combined_polygons.p); native:
            the 3x-radius graph; any SORBET.data_handling.spatial_edges spec (radius:R in pixels, delaunay)
Node data keys:
    pearson_c5   per-graph analytic Pearson residuals of the counts (theta 100), clipped to +-5 (the analysis key)
    --legacy_keys: also log_normalize, total_count, z-normalize, to-range, spanorm, lognorm_t100, lognorm_t100_rq995,
                 lognorm_t100_zc5 (the keys of the original SORBET release)
Output: <output_data_dir>/run_<r>_fov_<f>.h5py. Then write the cell polygons of these graphs' cells
(combined_polygons.p, for the fit's --locations).

Usage: python3 scripts/0_preprocess_cosmx_melanoma.py [--processed_data_dir data/CosMx/processed_data] [--output_data_dir data/CosMx/graphs]
           [--graph knn:6 | native] [--legacy_keys]
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling

RUNS = [("5612", "1"), ("5619", "2")] # (run, TMA)
# 5612 FOV 10 and FOV 15 are two cores of one patient. Which of the two to drop was drawn at random once and then fixed
# here (FOV 15 kept), so that every patient has one FOV.
EXCLUDED_FOVS = {"5612": {10: "duplicate"}, "5619": {18: "insufficient sequencing depth", 23: "insufficient cell density / poor tissue quality"}}
RESPONDERS = {"PR", "CR"}
NON_RESPONDERS = {"SD", "PD"} # any other best response (e.g. missing, NE) stops the preprocessing (load_fov_labels)

def load_cosmx_patient(fov: int, metadata: pd.DataFrame, marker_data: pd.DataFrame, edges: pd.DataFrame, markers: list,
        graph_label: list, metadata_markers: list) -> data_handling.OmicsGraph:
    """One FOV as its native OmicsGraph (the --native_edges radius graph; cells without an edge dropped)

    Args:
        fov: the FOV number
        metadata, marker_data, edges: the run's metadata, counts and native-graph tables
        markers: the gene columns; metadata_markers: the metadata columns stored as the graph's metadata
        graph_label: [label]

    Returns:
        The OmicsGraph (raw counts as the unnormalized node data, metadata as metadata)
    """
    cell_marker_data = marker_data[marker_data['fov'] == fov][['cell_ID', *markers]].values
    cell_list = [int(c) for c in cell_marker_data[:, 0]] # ints even when a float column makes .values float
    marker_list = np.array(cell_marker_data[:, 1:])

    cells = set(cell_list)
    edge_list = [e for e in edges[edges['fov'] == fov][['cell_ID_1', 'cell_ID_2']].values if e[0] in cells and e[1] in cells]

    # metadata in the order of the cell list (the first row per cell)
    md = metadata[metadata['fov'] == fov].drop_duplicates('cell_ID').set_index('cell_ID')
    metadata_marker_data = md.loc[cell_list, list(metadata_markers)].values

    return data_handling.OmicsGraph(cell_list, edge_list, np.array(marker_list), markers, graph_label, (metadata_markers, metadata_marker_data))

PATIENTS_FILE = "cosmx_patient_metadata.csv"
RESPONSE_COLUMN = "BEST_RESPONSE_BY_RECIST"
TMA_COLUMN = {run: f"TMA_{run}" for run, _ in RUNS} # run -> its FOV column in the patient table

def load_patient_table(fpath: str) -> pd.DataFrame:
    """The patient table (cosmx_patient_metadata.csv): one row per patient, values as text with surrounding spaces
    removed, empty cells as ""; the patient is the row number (1-based, column "patient"), so the table carries no
    identifier of its own
    """
    t = pd.read_csv(fpath, dtype=str).fillna("").apply(lambda s: s.str.strip())
    missing = [c for c in [RESPONSE_COLUMN, *TMA_COLUMN.values()] if c not in t.columns]
    assert not missing, f'{fpath}: no column(s) {missing}'
    return t.assign(patient=np.arange(1, len(t) + 1))

def fov_patients(table: pd.DataFrame) -> dict:
    """(run, fov) -> patient (the row number) from the table's TMA columns (";" separates several FOVs of one run).
    Stops on a FOV given to two patients
    """
    out = dict()
    for run, col in TMA_COLUMN.items():
        for p, v in zip(table["patient"], table[col]):
            for f in filter(None, (x.strip() for x in v.replace(",", ";").split(";"))):
                key = (run, int(f))
                assert key not in out, f'run {run} FOV {f} given to patients {out[key]} and {p}'
                out[key] = int(p)
    return out

def load_fov_labels(processed_data_dir: str, patients_fpath: str = None):
    """(run, fov) -> label: FOV -> patient -> best response (the patient table, default
    <processed_data_dir>/cosmx_patient_metadata.csv); PR / CR -> 1, SD / PD -> 0. Stops on a response outside these
    (missing, NE, ...) and on a FOV given to two patients. Also returns (run, fov) -> patient (the table's row number;
    main checks one written graph per patient)
    """
    table = load_patient_table(patients_fpath or os.path.join(processed_data_dir, PATIENTS_FILE))
    response = dict(zip(table["patient"], table[RESPONSE_COLUMN].str.upper()))
    patient = fov_patients(table)
    labels = dict()
    for key, p in patient.items():
        r = response[p]
        assert r in RESPONDERS | NON_RESPONDERS, f'patient {p} (run {key[0]} FOV {key[1]}): best response {r!r} is not one of {sorted(RESPONDERS | NON_RESPONDERS)}'
        labels[key] = 1 if r in RESPONDERS else 0
    return labels, patient

def load_polygon_means(polygons_fpath: str) -> dict:
    """(fov, cell id) -> mean of the cell's polygon vertices (the coordinates of the --graph edges)
    """
    poly = pd.read_csv(polygons_fpath)
    fov, cid, x, y = (poly.iloc[:, i] for i in range(4))
    points = defaultdict(list)
    for f, c, xi, yi in zip(fov.astype(int), cid.astype(int), x.astype(float), y.astype(float)):
        points[(f, c)].append([xi, yi])
    return {k: data_handling.point_mean(v) for k, v in points.items()} # as the fit script's --graph coordinates

def add_node_data(graph: data_handling.OmicsGraph, legacy_keys: bool = False):
    """The per-graph node data keys (see module docstring); modifies graph in place
    """
    data_handling.normalize_graph(graph, "pearson-residuals", {"theta": 100.0, "clip": 5.0}, output_data_key="pearson_c5")
    if legacy_keys:
        data_handling.normalize_graph(graph, "log_normalize")
        data_handling.normalize_graph(graph, "total_count")
        data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
        data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")
        data_handling.normalize_graph_spatial_neighbor_median(graph)
        # depth-normalized log counts (each cell scaled to 100 total counts), with per-graph clipped scaling
        data_handling.normalize_graph(graph, "total_count", output_data_key="lognorm_t100",
                normalize_args={"normalize_total_args": {"target_sum": 100, "exclude_highly_expressed": False}})
        data_handling.normalize_graph(graph, "to-range", input_data_key="lognorm_t100",
                normalize_args={"quantile": 99.5}, output_data_key="lognorm_t100_rq995")
        data_handling.normalize_graph(graph, "z-normalize", input_data_key="lognorm_t100",
                normalize_args={"max_value": 5}, output_data_key="lognorm_t100_zc5")

def main(opts):
    """Builds, normalizes and writes all FOV graphs (see module docstring)
    """
    os.makedirs(opts.output_data_dir, exist_ok=True)
    labels, patient = load_fov_labels(opts.processed_data_dir, opts.patients)
    written = list() # (run, fov) of the graphs: one per patient (the splits are by graph)
    markers_list = mdata_markers_list = None
    graphs, fpaths, lengths = list(), list(), list()
    for run, tma in RUNS:
        md = pd.read_csv(os.path.join(opts.processed_data_dir, f"metadata_tma_{tma}_run{run}.csv"))
        counts = pd.read_csv(os.path.join(opts.processed_data_dir, f"tma_{tma}_run_{run}_processed.csv"))
        edges = pd.read_csv(os.path.join(opts.processed_data_dir, opts.native_edges.format(tma=tma, run=run)))
        if markers_list is None: # the genes / metadata columns of the first run, used for both
            markers_list, mdata_markers_list = list(counts.columns[2:-20]), list(md.columns[-10:])
        else:
            assert list(counts.columns[2:-20]) == markers_list and list(md.columns[-10:]) == mdata_markers_list, f'run {run}: other columns than run {RUNS[0][0]}'
        centers = load_polygon_means((opts.polygons_files or os.path.join(opts.processed_data_dir, 'Run{0}_TMA{1}-polygons.csv')).format(run, tma)) if opts.graph != 'native' else None
        for fov in md['fov'].unique():
            if int(fov) in EXCLUDED_FOVS[run]:
                print(f'Skipping run {run} FOV {fov} ({EXCLUDED_FOVS[run][int(fov)]})')
                continue
            graph = load_cosmx_patient(fov, md, counts, edges, markers_list, [labels[(run, int(fov))]], mdata_markers_list)
            if centers is not None:
                coords = {v: centers[(int(fov), int(v))] for v in graph.vertices}
                graph = data_handling.rebuild_graph_edges(graph, coords, opts.graph)
                lengths.append(data_handling.edge_lengths(graph, coords))
            graphs.append(graph)
            fpaths.append(os.path.join(opts.output_data_dir, f'run_{run}_fov_{fov}.h5py'))
            written.append((run, int(fov)))
    no_data = sorted(set(labels) - set(written) - {(run, f) for run, fs in EXCLUDED_FOVS.items() for f in fs})
    if no_data: print(f'{len(no_data)} mapped FOVs without cells in the metadata (no graph): ' + ', '.join(f'run {r} FOV {f}' for r, f in no_data))
    by_patient = defaultdict(list)
    for key in written: by_patient[patient[key]].append(key)
    repeated = {p: k for p, k in by_patient.items() if len(k) > 1}
    assert not repeated, f'patients with several graphs (the splits must stay patient-level): {repeated}' 
    for graph in graphs:
        add_node_data(graph, opts.legacy_keys)
    for graph, ofile in zip(graphs, fpaths):
        data_handling.dump_omicsgraph(graph, ofile)
    if lengths: # edges with cell coordinates (CosMx: not for --graph native)
        lengths = np.concatenate(lengths)
        print(f'edge lengths (coordinate units): median {np.median(lengths):.1f}, 99.9th percentile {np.percentile(lengths, 99.9):.1f}, longest {lengths.max():.1f}')
    print(f'{len(graphs)} graphs ({opts.graph} edges), {sum(len(g.vertices) for g in graphs)} cells -> {opts.output_data_dir}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed_data_dir", default="data/CosMx/processed_data")
    parser.add_argument("--output_data_dir", default="data/CosMx/graphs")
    parser.add_argument("--patients", default=None, help=f"The patient table (default <processed_data_dir>/{PATIENTS_FILE})")
    parser.add_argument("--polygons_files", default=None, help="Polygon CSVs ({0}: run, {1}: TMA; default <processed_data_dir>/Run{0}_TMA{1}-polygons.csv)")
    parser.add_argument("--native_edges", default="graph_tma_{tma}_run{run}_dist_3xradius.csv", help="Native graph files ({tma}, {run}); default: the 3x radius (4x: graph_tma_{tma}_run{run}_dist_4xradius.csv)")
    parser.add_argument("--graph", default="knn:6", help="Cell graph: knn:K (default knn:6), native (the --native_edges graph), radius:R (pixels), delaunay[:L]")
    parser.add_argument("--legacy_keys", action="store_true", help="Also write the keys of the original SORBET release")
    main(parser.parse_args())
