import os
from tqdm import tqdm as tqdm

import numpy as np
import pandas as pd
import scipy.spatial.distance as ssd

import SORBET.data_handling as data_handling

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--processed_data_dir", default="data/CODEX/raw_data/")
parser.add_argument("--output_data_dir", default="data/CODEX/graphs")
opts = parser.parse_args()

output_dirpath = opts.output_data_dir
if not os.path.exists(output_dirpath):
    os.makedirs(output_dirpath)

def extract_codex_markers(codex_data, markers_column_ranges = [(12,61), (70,77)]):
    markers = list()
    for start, end in markers_column_ranges:
        markers.extend(codex_data.columns[start:end])

    cleaned = [mi.split()[0] for mi in markers]
    return markers, cleaned

def load_codex_patient(codex_data, patient_id,  raw_markers, cleaned_markers, approximate_neighbors = 10):
    
    cell_list = list()
    edge_list = set()
    marker_list = cleaned_markers
    
    make_edge = lambda i,j: tuple(sorted([i,j]))

    patient_codex_data = codex_data[codex_data['patients'] == patient_id]
    cell_list = patient_codex_data['CellID'].tolist()

    markers = patient_codex_data[raw_markers].to_numpy()

    # In data, labels are 1 (CLR) and 2 (DII).
    # Re-assign 2 => 0 (e.g. DII, the worse outcome, is the negative case).
    labels = set(patient_codex_data["groups"])
    assert len(labels) == 1
    graph_label = labels.pop() % 2

    # Compute pairwise distance and estimate based on ~[approximate_neighbors] NN
    cell_coords = patient_codex_data[["X:X", "Y:Y"]].to_numpy()
    Y = ssd.pdist(cell_coords)

    frac = approximate_neighbors / markers.shape[0]
    idx = np.argsort(Y)[int(len(Y) * frac)]

    edge_list = set()
    make_edge = lambda i,j: tuple(sorted([cell_list[i], cell_list[j]]))
    Y_sf = ssd.squareform(Y)
    for i,j in np.argwhere(Y_sf <= Y[idx]):
        if i != j:
            edge_list.add(make_edge(i,j))

    return patient_id, data_handling.OmicsGraph(cell_list, list(edge_list), markers, cleaned_markers, [graph_label])

codex_data = pd.read_csv(os.path.join(opts.processed_data_dir, "CRC_clusters_neighborhoods_markers.csv"))

raw_marker_ids, cleaned_marker_labels = extract_codex_markers(codex_data)

output_graphs = list()
output_filepaths = list()
for patient_id in tqdm(set(codex_data['patients'])):
    patient_id, codex_graph = load_codex_patient(codex_data, patient_id, raw_marker_ids, cleaned_marker_labels)
    graph_label = codex_graph.graph_label[0]

    gid = f'patient_{patient_id}_label_{graph_label}'
    fpath = os.path.join(output_dirpath, f'{gid}.h5py') 

    output_graphs.append(codex_graph)
    output_filepaths.append(fpath)

for graph in output_graphs:
    data_handling.normalize_graph(graph, "log_normalize")
    data_handling.normalize_graph(graph, "total_count") 
    
    data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
    data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")

for graph, ofile in zip(output_graphs, output_filepaths):
    data_handling.dump_omicsgraph(graph, ofile)
