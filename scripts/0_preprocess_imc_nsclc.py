"""Preprocessing of the IMC NSCLC cohort into OmicsGraphs (one per ROI; label 1 = durable clinical benefit, DCB).

Input (--processed_data_dir): one CSV per ROI in DCB/ (label 1) and NDB/ (label 0). Columns: 1 = cell id, 2:35 = marker
intensities (the Xe / Hg / background channels are dropped), 44 / 45 = centroid x / y, and after "Number_Neighbors"
the ids of the touching cells (0 = none).

Graphs (the current analysis defaults):
    cells   the cells with at least one touching neighbour (the native touching graph's cells; --all_cells: every cell)
    edges   --graph knn:6 (default): each cell joined to its 6 nearest cells by centroid distance (symmetrized; the
            same edges the fit's --graph knn:6 builds from cell_locations.p); native: the touching graph;
            any SORBET.data_handling.spatial_edges spec (radius:R, delaunay)
Node data keys:
    asinh                 arcsinh(x / 5)
    asinh_c5_rq995        asinh, then per-graph scaling to [0, 1] after clipping each marker to its 0.5 / 99.5
                          percentiles (the current analysis key)
    asinh_c5_rq995_ctot   asinh_c5_rq995 with the per-cell intensity factor (mean standardized marker) removed, fit on
                          the cells of all graphs (= the fit's --correct total on asinh_c5_rq995)
    --legacy_keys: also log_normalize, total_count, z-normalize, to-range (the keys of the original SORBET release)
Output: <output_data_dir>/<roi>.h5py. Cell coordinates: data/IMC/cell_locations.p (written by the IMC locations script).

Usage: python3 scripts/0_preprocess_imc_nsclc.py [--processed_data_dir data/IMC/raw_data/] [--output_data_dir data/IMC/graphs]
           [--graph knn:6 | native] [--all_cells] [--legacy_keys]
"""
import os
import csv
from tqdm import tqdm as tqdm

import numpy as np

import SORBET.data_handling as data_handling

EXCLUDED_MARKERS = {"Cell_131Xe_131Xe", "Cell_132Xe_132Xe", "Cell_200Hg_200Hg", "Cell_190BCKG_190BCKG"}
MARKER_COLUMNS = slice(2, 35) # marker intensities
CENTROID_COLUMNS = (44, 45) # centroid x, y (as for the cell locations)

def load_c1_patient(fpath: str, graph_label: int, excluded: set = EXCLUDED_MARKERS, all_cells: bool = False):
    """One ROI as its native touching-neighbour OmicsGraph, and the centroids of its cells

    Args:
        fpath: the ROI's CSV (see module docstring)
        graph_label: 1 (DCB) or 0 (NDB)
        excluded: marker columns to drop
        all_cells: keep cells without a touching neighbour (each gets a self-loop, so the constructor keeps it; the
            loop is replaced when the edges are rebuilt)

    Returns:
        The OmicsGraph (touching edges; cells without a touching neighbour dropped unless all_cells) and a dictionary
        cell id -> (x, y) centroid
    """
    cell_list, edge_list, marker_list, coords = list(), set(), list(), dict()
    make_edge = lambda i, j: tuple(sorted([i, j]))
    with open(fpath, 'r') as ifile:
        reader = csv.reader(ifile, delimiter=',')
        header = next(reader)
        neighbors_start_index = header.index('Number_Neighbors') + 1
        markers = header[MARKER_COLUMNS]
        keep = [mi not in excluded for mi in markers]
        for row in reader:
            cell_id = int(row[1])
            cell_list.append(cell_id)
            marker_list.append([float(mv) for mv, k in zip(row[MARKER_COLUMNS], keep) if k])
            neighbors = [int(i) for i in row[neighbors_start_index:] if int(i) != 0]
            edge_list |= set(make_edge(nid, cell_id) for nid in neighbors)
            coords[cell_id] = (float(row[CENTROID_COLUMNS[0]]), float(row[CENTROID_COLUMNS[1]]))
    if all_cells: edge_list |= set((ci, ci) for ci in cell_list)
    markers = [mi for mi, k in zip(markers, keep) if k]
    return data_handling.OmicsGraph(cell_list, list(edge_list), np.array(marker_list), markers, [graph_label]), coords

def add_node_data(graph: data_handling.OmicsGraph, legacy_keys: bool = False):
    """The per-graph node data keys (see module docstring); modifies graph in place
    """
    if legacy_keys:
        data_handling.normalize_graph(graph, "log_normalize")
        data_handling.normalize_graph(graph, "total_count")
        data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
        data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")
    # arcsinh (cofactor 5), then per-graph scaling to [0, 1] after clipping each marker to its 0.5 / 99.5 percentiles
    data_handling.normalize_graph(graph, "asinh", {"cofactor": 5.0})
    data_handling.normalize_graph(graph, "to-range", {"quantile": 99.5}, input_data_key="asinh", output_data_key="asinh_c5_rq995")

def main(opts):
    """Builds, normalizes and writes all ROI graphs (see module docstring)
    """
    os.makedirs(opts.output_data_dir, exist_ok=True)
    graphs, fpaths, lengths = list(), list(), list()
    roi_files = lambda d: sorted(f for f in os.listdir(d) if f.lower().endswith('.csv')) # the ROI cell tables only
    names = {sub: {os.path.splitext(f)[0] for f in roi_files(os.path.join(opts.processed_data_dir, sub))} for sub in ("DCB", "NDB")}
    assert not names["DCB"] & names["NDB"], f'ROI files in both DCB/ and NDB/ (their graphs would overwrite each other): {sorted(names["DCB"] & names["NDB"])}'
    for subdir, label in (("DCB", 1), ("NDB", 0)):
        dirpath = os.path.join(opts.processed_data_dir, subdir)
        for ifile in tqdm(roi_files(dirpath), desc=subdir):
            graph, coords = load_c1_patient(os.path.join(dirpath, ifile), label, all_cells=opts.all_cells)
            if opts.graph != 'native':
                graph = data_handling.rebuild_graph_edges(graph, coords, opts.graph)
            lengths.append(data_handling.edge_lengths(graph, coords))
            graphs.append(graph)
            fpaths.append(os.path.join(opts.output_data_dir, f'{os.path.splitext(ifile)[0]}.h5py'))
    for graph in graphs:
        add_node_data(graph, opts.legacy_keys)
    # per-cell intensity factor (mean standardized marker) removed from asinh_c5_rq995, fit on the cells of all graphs
    # (no labels): = the fit's --correct total
    data_handling.normalize_dataset(graphs, "intensity-correct", {"factor": "total"}, input_data_key="asinh_c5_rq995",
            output_data_key="asinh_c5_rq995_ctot")
    # markers set to 0 in a whole graph by the percentile clip (positive in under 0.5 % of its cells: 99.5th = 0.5th percentile)
    zeroed = list()
    for graph, ofile in zip(graphs, fpaths):
        (mk, a), (_, r) = graph.get_node_data("asinh"), graph.get_node_data("asinh_c5_rq995")
        zeroed += [(os.path.splitext(os.path.basename(ofile))[0], mk[j]) for j in np.flatnonzero((r.max(0) == r.min(0)) & (a.max(0) > a.min(0)))]
    print(f'asinh_c5_rq995: {len(zeroed)} marker-graph pairs constant after the percentile clip' + (': ' + ', '.join(f'{m} ({g})' for g, m in zeroed[:10]) + (' ...' if len(zeroed) > 10 else '') if zeroed else ''))
    for graph, ofile in zip(graphs, fpaths):
        data_handling.dump_omicsgraph(graph, ofile)
    if lengths: # edges with cell coordinates (CosMx: not for --graph native)
        lengths = np.concatenate(lengths)
        print(f'edge lengths (coordinate units): median {np.median(lengths):.1f}, 99.9th percentile {np.percentile(lengths, 99.9):.1f}, longest {lengths.max():.1f}')
    print(f'{len(graphs)} graphs ({opts.graph} edges), {sum(len(g.vertices) for g in graphs)} cells -> {opts.output_data_dir}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed_data_dir", default="data/IMC/raw_data/")
    parser.add_argument("--output_data_dir", default="data/IMC/graphs")
    parser.add_argument("--graph", default="knn:6", help="Cell graph: knn:K (default knn:6), native (touching cells), radius:R, delaunay[:L]")
    parser.add_argument("--all_cells", action="store_true", help="Keep cells without a touching neighbour (default: dropped, as the native graph)")
    parser.add_argument("--legacy_keys", action="store_true", help="Also write the keys of the original SORBET release (log_normalize, total_count, z-normalize, to-range)")
    opts = parser.parse_args()
    assert not (opts.all_cells and opts.graph == 'native'), '--all_cells: needs rebuilt edges (--graph knn:K, ...)'
    main(opts)
