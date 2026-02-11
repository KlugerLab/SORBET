import os

import numpy as np
import pandas as pd

import SORBET.data_handling as data_handling

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--processed_data_dir", default="data/CosMx/processed_data")
parser.add_argument("--output_data_dir", default="data/CosMx/graphs")
opts = parser.parse_args()

output_dirpath = opts.output_data_dir
if not os.path.exists(output_dirpath):
    os.makedirs(output_dirpath)

def load_cosmx_patient(fov, metadata, marker_data, edges, markers, graph_label, metadata_markers):
    
    cell_marker_data = marker_data[marker_data['fov'] == fov][['cell_ID', *markers]].values
        
    cell_list = list(cell_marker_data[:,0])
    marker_list = np.array(cell_marker_data[:,1:])
    
    edge_list = edges[edges['fov'] == fov][['cell_ID_1', 'cell_ID_2']].values      
    cells = set(cell_list)
    edge_list = filter(lambda ei: ei[0] in cells and ei[1] in cells, edge_list)
    
    # Extract in same order as cell list
    sel_metadata = lambda cid: metadata[(metadata['fov'] == fov) & (metadata['cell_ID'] == cid)][metadata_markers].values[0] 
    metadata_marker_data = [sel_metadata(cid) for cid in cell_list]
       
    return data_handling.OmicsGraph(cell_list, edge_list, np.array(marker_list), markers, graph_label, (metadata_markers, metadata_marker_data))

tma_mapping_data = pd.read_csv(os.path.join(opts.processed_data_dir, "TMA_376_sample_mapping_simplified.csv"))

# tma_mapping = {"TMA1_5612": dict(), "TMA2_5619": dict()}
tma_mapping = dict()
tma_mapping['TMA1_5612'] = {int(fov):int(cpid) for cpid, fov in
                            tma_mapping_data[tma_mapping_data['TMA1_5612'] != 'X'][['CPID', 'TMA1_5612']].values}
tma_mapping['TMA2_5619'] = {int(fov):int(cpid) for cpid, fov in
                            tma_mapping_data[tma_mapping_data['TMA2_5619'] != 'X'][['CPID', 'TMA2_5619']].values}

clinical_metadata = pd.read_excel(os.path.join(opts.processed_data_dir, "TMA_376_clinical_metadata.xlsx"))

def map_fov_to_label(fov, is_tma1 = False, is_tma2 = False, tma_mapping = tma_mapping, clinical_metadata = clinical_metadata):
    if (not is_tma1 and not is_tma2) or (is_tma1 and is_tma2):
        raise ValueError("No TMA specified. Please specify run.")

    key = 'TMA1_5612' if is_tma1 else 'TMA2_5619'
    cpid = tma_mapping[key][fov]

    vi = clinical_metadata[clinical_metadata['CPID'] == cpid]['BEST_RESPONSE_BY_SCAN'].values[0]
    response = 1 if vi in set(['PR', 'CR']) else 0
    return response

output_graphs, output_filepaths = list(), list()

run1_md = pd.read_csv(os.path.join(opts.processed_data_dir, "metadata_tma_1_run5612.csv"))
run1_markers = pd.read_csv(os.path.join(opts.processed_data_dir, "tma_1_run_5612_processed.csv"))
run1_edges = pd.read_csv(os.path.join(opts.processed_data_dir, "graph_tma_1_run5612_dist_3xradius.csv"))

markers_list = run1_markers.columns[2:-20]
mdata_markers_list = run1_md.columns[-10:]

for fov in run1_md['fov'].unique():
    if fov == 10:
        print(f'Skipping {fov} in Run 1 (Duplicate)')
        continue

    graph_label = [map_fov_to_label(fov, is_tma1=True)]
    data_graph = load_cosmx_patient(fov, run1_md, run1_markers, run1_edges, markers_list, graph_label, mdata_markers_list)

    output_graphs.append(data_graph)
    output_file = os.path.join(output_dirpath, f'run_5612_fov_{fov}.h5py')
    output_filepaths.append(output_file)

run2_md = pd.read_csv(os.path.join(opts.processed_data_dir, "metadata_tma_2_run5619.csv"))
run2_markers = pd.read_csv(os.path.join(opts.processed_data_dir, "tma_2_run_5619_processed.csv"))
run2_edges = pd.read_csv(os.path.join(opts.processed_data_dir, "graph_tma_2_run5619_dist_3xradius.csv"))

for fov in run2_md['fov'].unique():
    if fov == 18:
        print(f'Skipping {fov} in Run 2 (Insufficent Sequencing Depth)')
        continue
    if fov == 23:
        print(f'Skipping {fov} in Run 2 (Insufficient Cell Density / Poor Tissue Quality)')
        continue

    graph_label = [map_fov_to_label(fov, is_tma2=True)]
    data_graph = load_cosmx_patient(fov, run2_md, run2_markers, run2_edges, markers_list, graph_label, mdata_markers_list)

    output_graphs.append(data_graph)
    output_file = os.path.join(output_dirpath, f'run_5619_fov_{fov}.h5py')
    output_filepaths.append(output_file)


for graph in output_graphs:
    data_handling.normalize_graph(graph, "log_normalize")
    data_handling.normalize_graph(graph, "total_count") 
    
    data_handling.normalize_graph(graph, "z-normalize", input_data_key="log_normalize")
    data_handling.normalize_graph(graph, "to-range", input_data_key="log_normalize")

data_handling.normalize_dataset_by_mnn(output_graphs, list(range(len(output_graphs)))) 

for graph, ofile in zip(output_graphs, output_filepaths):
    data_handling.dump_omicsgraph(graph, ofile)
