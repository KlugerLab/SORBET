import os
import csv

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--processed_data_dir", default="data/IMC/raw_data/")
parser.add_argument("--output_data_dir", default="data/IMC/graphs")
opts = parser.parse_args()

output_dirpath = opts.output_data_dir
if not os.path.exists(output_dirpath):
    os.makedirs(output_dirpath)

excluded_markers = set(["Cell_131Xe_131Xe", "Cell_132Xe_132Xe", "Cell_200Hg_200Hg", "Cell_190BCKG_190BCKG"])
def load_c1_patient(fpath, graph_label, excluded=excluded_markers):

    cell_list = list()
    edge_list = set()
    marker_list = list()

    make_edge = lambda i,j: tuple(sorted([i,j]))

    with open(fpath, 'r') as ifile:
        reader = csv.reader(ifile, delimiter=',')

        header = next(reader)
        neighbors_start_index = header.index('Number_Neighbors') + 1

        markers = header[2:35]
        marker_filt_list = [True if mi not in excluded else False for mi in markers]

        for row in reader:
            cell_id = int(row[1])
            cell_list.append(cell_id)

            cell_markers = list(map(float, row[2:35]))
            cell_markers = [float(mv) for mv, mfilt in zip(row[2:35], marker_filt_list) if mfilt]
            marker_list.append(cell_markers)

            neighbors = list(filter(lambda cid: cid != 0, (int(i) for i in row[neighbors_start_index:])))
            edge_list |= set(map(lambda nid: make_edge(nid, cell_id), neighbors))

    markers = [mi for mi, mfilt in zip(markers, marker_filt_list) if mfilt]
    return data_handling.OmicsGraph(cell_list, edge_list, np.array(marker_list), markers, [graph_label])

output_dirpath = opts.output_data_dir 
if not os.path.exists(output_dirpath):
    os.makedirs(output_dirpath)

responders_dirpath = os.path.join(opts.processed_data_dir, "DCB") 
nonresponders_dirpath = os.path.join(opts.processed_data_dir, "NDB") 

output_graphs = list()
output_filepaths = list()

for ifile in os.listdir(responders_dirpath):
    gid = os.path.splitext(ifile)[0]
    data_graph = load_c1_patient(os.path.join(responders_dirpath, ifile), 1)

    output_graphs.append(data_graph)
    output_filepaths.append(os.path.join(output_dirpath, f'{gid}.h5py'))

for ifile in os.listdir(nonresponders_dirpath):
    gid = os.path.splitext(ifile)[0]
    data_graph = load_c1_patient(os.path.join(nonresponders_dirpath, ifile), 0)
    
    output_graphs.append(data_graph)
    output_filepaths.append(os.path.join(output_dirpath, f'{gid}.h5py'))
   
for graph in output_graphs:
    data_handling.normalize_graph(graph, "log_normalize")
    data_handling.normalize_graph(graph, "total_count") 
    
    data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
    data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")

for graph, ofile in zip(output_graphs, output_filepaths):
    data_handling.dump_omicsgraph(graph, ofile)
