"""Preprocessing of the CODEX colorectal cancer cohort (Schurch et al. 2020) into OmicsGraphs, one per patient (label 1 =
CLR, Crohn's-like reaction; 0 = DII, diffuse inflammatory infiltration, the worse outcome).

Input (--processed_data_dir): CRC_clusters_neighborhoods_markers.csv, one row per cell: CellID, patients, groups (1 =
CLR, 2 = DII), spots (the TMA core: 4 per patient), X:X / Y:Y coordinates (within each core's image), marker
intensities in columns 12:61 and 70:77 (names cleaned to their first word).

Cores: each patient's 4 cores are imaged separately, so their coordinates overlay (about 70% of kNN-6 edges would join
two cores). --core_layout offset (default) lays them out side by side (SORBET.data_handling.offset_cores; --core_gap
coordinate units between cores, more than the partition spacing), so edges and patches stay within a core; overlay: the
raw coordinates (the earlier graphs). The locations script applies the same layout.

Graphs (the current analysis defaults):
    cells   the cells of the native graph (with at least one edge): pairs of cells closer than the distance at which a
            graph would have ~10 neighbours per cell on average (the (10 / cells) quantile of all pairwise distances)
    edges   --graph knn:6 (default): each cell joined to its 6 nearest cells (symmetrized; the same edges
            fit's --graph knn:6 builds from cell_locations.p); native: the distance-threshold graph; any
            SORBET.data_handling.spatial_edges spec (radius:R, delaunay)
Node data keys:
    log_p100      log(max(x, 0) + 100)
    log_p100_zc4  log_p100, per-graph z-scaled and clipped to +-4 (the current analysis key)
    --legacy_keys: also log_normalize, total_count, z-normalize, to-range, spanorm, log_p20, log_p20_rq995, log_p100_rq995,
                  log_p1_rq995 (the keys of the original SORBET release)
Output: <output_data_dir>/patient_<id>_label_<label>.h5py (the label is part of the file name, as in the original
pipeline). Cell coordinates: data/CODEX/cell_locations.p (written by the CODEX locations script).

Usage: python3 scripts/0_preprocess_codex_crc.py [--processed_data_dir data/CODEX/raw_data/] [--output_data_dir data/CODEX/graphs]
           [--graph knn:6 | native] [--legacy_keys]
"""
import os
from tqdm import tqdm as tqdm

import numpy as np
import pandas as pd
import scipy.spatial.distance as ssd

import SORBET.data_handling as data_handling

MARKER_COLUMN_RANGES = [(12, 61), (70, 77)]
COORDINATES = ["X:X", "Y:Y"]

def extract_codex_markers(codex_data: pd.DataFrame, markers_column_ranges=MARKER_COLUMN_RANGES):
    """The marker columns and their cleaned names (first word)
    """
    markers = list()
    for start, end in markers_column_ranges:
        markers.extend(codex_data.columns[start:end])
    return markers, [mi.split()[0] for mi in markers]

def load_table(opts) -> pd.DataFrame:
    """The cell table, with the cores of each patient laid out side by side unless --core_layout overlay (see module
    docstring; the locations script uses this function, so the graphs and the locations share the layout)
    """
    codex_data = pd.read_csv(os.path.join(opts.processed_data_dir, "CRC_clusters_neighborhoods_markers.csv"))
    if getattr(opts, 'core_layout', 'offset') == 'offset':
        codex_data[COORDINATES[0]] = data_handling.offset_cores(codex_data[opts.core_column], codex_data[COORDINATES[0]],
                codex_data['patients'], opts.core_gap)
    return codex_data

def threshold_edges(cell_coords: np.ndarray, approximate_neighbors: int = 10) -> np.ndarray:
    """The native graph's edges (row-index pairs i < j): all pairs within the (approximate_neighbors / cells) quantile of
    the pairwise distances (the distance of the order statistic at index int(pairs * fraction); without the
    dense distance matrix)
    """
    n = len(cell_coords)
    Y = ssd.pdist(cell_coords)
    m = int(len(Y) * approximate_neighbors / n)
    threshold = np.partition(Y, m)[m] # = Y[np.argsort(Y)[m]]
    k = np.nonzero(Y <= threshold)[0]
    # condensed index k -> (i, j), i < j
    i = (n - 2 - np.floor(np.sqrt(-8 * k + 4 * n * (n - 1) - 7) / 2 - 0.5)).astype(np.int64)
    j = (k + i + 1 - n * (n - 1) // 2 + (n - i) * ((n - i) - 1) // 2).astype(np.int64)
    return np.stack([i, j], 1)

def load_codex_patient(codex_data: pd.DataFrame, patient_id, raw_markers: list, cleaned_markers: list, approximate_neighbors: int = 10):
    """One patient as its native OmicsGraph (threshold_edges), and its cells' coordinates

    Returns:
        The patient id, the OmicsGraph (cells without an edge dropped) and a dictionary cell id -> (x, y)
    """
    patient = codex_data[codex_data['patients'] == patient_id]
    cell_ids = patient['CellID'].to_numpy()
    assert np.all(cell_ids == np.round(cell_ids)), f'patient {patient_id}: non-integer CellID values'
    cell_list = cell_ids.astype(int).tolist() # OmicsGraph: integer cell ids
    markers = patient[raw_markers].to_numpy()
    # labels are 1 (CLR) and 2 (DII): 2 -> 0 (DII, the worse outcome, is the negative case)
    labels = set(patient["groups"])
    assert len(labels) == 1 and labels <= {1, 2}, f'patient {patient_id}: groups {sorted(labels)} (one of 1 = CLR, 2 = DII expected)'
    graph_label = labels.pop() % 2
    cell_coords = patient[COORDINATES].to_numpy()
    edge_list = [(cell_list[i], cell_list[j]) for i, j in threshold_edges(cell_coords, approximate_neighbors)]
    coords = {cid: tuple(xy) for cid, xy in zip(cell_list, cell_coords)}
    return patient_id, data_handling.OmicsGraph(cell_list, edge_list, markers, cleaned_markers, [graph_label]), coords

def add_node_data(graph: data_handling.OmicsGraph, legacy_keys: bool = False):
    """The per-graph node data keys (see module docstring); modifies graph in place
    """
    data_handling.normalize_graph(graph, "log_normalize", normalize_args={"pseudocount": 100, "min_value": 0.0}, output_data_key="log_p100")
    data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_p100", normalize_args={"max_value": 4}, output_data_key="log_p100_zc4")
    if legacy_keys:
        data_handling.normalize_graph(graph, "log_normalize")
        data_handling.normalize_graph(graph, "total_count")
        data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
        data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")
        data_handling.normalize_graph_spatial_neighbor_median(graph)
        # log(x + p) with larger pseudocounts (compresses background), with per-graph clipped scaling
        data_handling.normalize_graph(graph, "log_normalize", normalize_args={"pseudocount": 20, "min_value": 0.0}, output_data_key="log_p20")
        for p in (20, 100):
            data_handling.normalize_graph(graph, "to-range", input_data_key=f"log_p{p}", normalize_args={"quantile": 99.5}, output_data_key=f"log_p{p}_rq995")
        data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize", normalize_args={"quantile": 99.5}, output_data_key="log_p1_rq995")

def main(opts):
    """Builds, normalizes and writes all patient graphs (see module docstring)
    """
    os.makedirs(opts.output_data_dir, exist_ok=True)
    codex_data = load_table(opts)
    raw_marker_ids, cleaned_marker_labels = extract_codex_markers(codex_data)
    graphs, fpaths, lengths, cross_core = list(), list(), list(), 0
    for patient_id in tqdm(sorted(set(codex_data['patients']))):
        patient_id, graph, coords = load_codex_patient(codex_data, patient_id, raw_marker_ids, cleaned_marker_labels)
        label = int(np.ravel(graph.graph_label)[0])
        if opts.graph != 'native':
            graph = data_handling.rebuild_graph_edges(graph, coords, opts.graph)
        lengths.append(data_handling.edge_lengths(graph, coords))
        rows = codex_data[codex_data['patients'] == patient_id]
        core = dict(zip(rows['CellID'].astype(int), rows[opts.core_column]))
        cross_core += sum(core[a] != core[b] for a, b in graph.graph.edges())
        graphs.append(graph)
        fpaths.append(os.path.join(opts.output_data_dir, f'patient_{patient_id}_label_{label}.h5py'))
    for graph in graphs:
        add_node_data(graph, opts.legacy_keys)
    for graph, ofile in zip(graphs, fpaths):
        data_handling.dump_omicsgraph(graph, ofile)
    if lengths: # edges with cell coordinates (CosMx: not for --graph native)
        lengths = np.concatenate(lengths)
        print(f'edge lengths (coordinate units): median {np.median(lengths):.1f}, 99.9th percentile {np.percentile(lengths, 99.9):.1f}, longest {lengths.max():.1f}')
    print(f'{cross_core} edges join two cores ({opts.core_layout} layout)')
    print(f'{len(graphs)} graphs ({opts.graph} edges), {sum(len(g.vertices) for g in graphs)} cells -> {opts.output_data_dir}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed_data_dir", default="data/CODEX/raw_data/")
    parser.add_argument("--output_data_dir", default="data/CODEX/graphs")
    parser.add_argument("--graph", default="knn:6", help="Cell graph: knn:K (default knn:6), native (distance threshold), radius:R, delaunay[:L]")
    parser.add_argument("--legacy_keys", action="store_true", help="Also write the keys of the original SORBET release")
    parser.add_argument("--core_layout", default="offset", choices=["offset", "overlay"], help="Cores of a patient side by side (default) or overlaid (the raw coordinates)")
    parser.add_argument("--core_gap", type=float, default=1000.0, help="Space between cores (coordinate units: px of 0.377 um; 1000 px = 377 um, > the model's partition spacing)")
    parser.add_argument("--core_column", default="spots", help="Column of the core id")
    main(parser.parse_args())
