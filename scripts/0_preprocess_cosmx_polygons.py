"""Cell polygons of the CosMx graphs: {graph id: {cell id: [[x, y], ...] polygon vertices (pixels)}}, pickled to
--output_file (default data/CosMx/processed_data/combined_polygons.p), for the cells of the graphs in --graphs_directory
(after the CosMx graphs are written). Read by the fit (--locations ... --px_size 0.18:
partitions use the polygon centroid, --graph edges the vertex mean) and the spatial plots (--is_polygons).

Input: --polygons_files Run<run>_TMA<tma>-polygons.csv (columns fov, cell id, x, y; one row per polygon vertex).

Usage: python3 scripts/0_preprocess_cosmx_polygons.py [--graphs_directory data/CosMx/graphs] [--output_file ...]
"""
import os
import csv, pickle
from collections import defaultdict

import SORBET.data_handling as data_handling

RUNS = [("5612", "1"), ("5619", "2")] # (run, TMA), as the CosMx graphs

def graph_vertices(graphs_directory: str) -> dict:
    """graph id -> the set of its cell ids
    """
    out = dict()
    for fname in data_handling.graph_files(graphs_directory):
        out[os.path.splitext(fname)[0]] = set(data_handling.load_omicsgraph(os.path.join(graphs_directory, fname)).vertices)
    return out

def main(opts):
    """Collects the polygon vertices of every graph cell and writes them
    """
    vertices_per_graph = graph_vertices(opts.graphs_directory)
    polygons_dict = {gi: defaultdict(list) for gi in vertices_per_graph}
    for run_id, tma_id in RUNS:
        with open(opts.polygons_files.format(run_id, tma_id), 'r') as ifile:
            reader = csv.reader(ifile); next(reader)
            for row in reader:
                fov, cell_id = row[0], int(row[1])
                gi = f'run_{run_id}_fov_{fov}'
                if gi in vertices_per_graph and cell_id in vertices_per_graph[gi]:
                    polygons_dict[gi][cell_id].append(list(map(float, row[2:4])))
    with open(opts.output_file, 'wb+') as ofile:
        pickle.dump(polygons_dict, ofile)
    print(f'{len(polygons_dict)} graphs, {sum(len(v) for v in polygons_dict.values())} cells with polygons -> {opts.output_file}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs_directory", default="data/CosMx/graphs")
    parser.add_argument("--polygons_files", default="data/CosMx/processed_data/Run{0}_TMA{1}-polygons.csv", help="{0}: run, {1}: TMA")
    parser.add_argument("--output_file", default="data/CosMx/processed_data/combined_polygons.p")
    main(parser.parse_args())
