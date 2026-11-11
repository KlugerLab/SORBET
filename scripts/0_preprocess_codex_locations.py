"""Cell coordinates of the CODEX CRC cohort: {graph id (patient_<id>_label_<label>): {cell id: (x, y)}}, pickled to
--output_file (default data/CODEX/cell_locations.p). Read by the fit (--locations: partitions, --graph edges) and the
spatial plots. Input: CRC_clusters_neighborhoods_markers.csv (the table of the CODEX graphs; columns CellID, patients,
groups, spots, X:X, Y:Y), with the same core layout as the graphs (--core_layout offset: each patient's cores side by
side; overlay: the raw per-image coordinates). Use the same --core_layout / --core_gap as for the graphs.

Usage: python3 scripts/0_preprocess_codex_locations.py [--processed_data_dir data/CODEX/raw_data/] [--output_file data/CODEX/cell_locations.p]
           [--core_layout offset | overlay] [--core_gap 1000]
"""
import os
import pickle
import importlib.util
from tqdm import tqdm as tqdm

import pandas as pd

_spec = importlib.util.spec_from_file_location("codex_graphs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "0_preprocess_codex_crc.py"))
codex = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(codex) # the table, its core layout and coordinates

def load_codex_locations(codex_data: pd.DataFrame, patient_id):
    """One patient's cell coordinates

    Returns:
        The patient id, its graph label (groups 1 = CLR -> 1, 2 = DII -> 0) and a dictionary cell id -> (x, y)
    """
    patient = codex_data[codex_data['patients'] == patient_id]
    cell_list = patient['CellID'].tolist()
    cell_coords = patient[codex.COORDINATES].to_numpy()
    labels = set(patient["groups"])
    assert len(labels) == 1
    graph_label = labels.pop() % 2
    return patient_id, graph_label, {cid: (xi, yi) for cid, (xi, yi) in zip(cell_list, cell_coords)}

def main(opts):
    """Collects and writes the locations of every patient
    """
    codex_data = codex.load_table(opts)
    cell_locations = dict()
    for patient_id in tqdm(sorted(set(codex_data['patients']))):
        patient_id, graph_label, locations = load_codex_locations(codex_data, patient_id)
        cell_locations[f'patient_{patient_id}_label_{graph_label}'] = locations
    with open(opts.output_file, 'wb+') as ofile:
        pickle.dump(cell_locations, ofile)
    print(f'{len(cell_locations)} patients ({opts.core_layout} cores) -> {opts.output_file}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed_data_dir", default="data/CODEX/raw_data/")
    parser.add_argument("--output_file", default="data/CODEX/cell_locations.p")
    parser.add_argument("--core_layout", default="offset", choices=["offset", "overlay"])
    parser.add_argument("--core_gap", type=float, default=1000.0)
    parser.add_argument("--core_column", default="spots")
    main(parser.parse_args())
