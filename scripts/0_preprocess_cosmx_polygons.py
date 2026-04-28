import os
import csv, pickle
from collections import defaultdict

import numpy as np

import SORBET.data_handling as data_handling

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--graphs_directory", default="data/CosMx/graphs")
parser.add_argument("--polygons_files", default="data/CosMx/processed_data/Run{0}_TMA{1}-polygons.csv")
parser.add_argument("--output_file", default="data/CosMx/processed_data/combined_polygons.p")
opts = parser.parse_args()

vertices_per_graph = dict()
for gi_fname in os.listdir(opts.graphs_directory):
    gi = os.path.splitext(gi_fname)[0]
    igraph = data_handling.load_omicsgraph(os.path.join(opts.graphs_directory, gi_fname))
    vertices_per_graph[gi] = set(igraph.vertices)

polygons_dict = {gi:defaultdict(list) for gi in vertices_per_graph.keys()}


for run_id, repeat_id in [("5612", "1"), ("5619", "2")]:
    reader = csv.reader(open(opts.polygons_files.format(run_id, repeat_id), 'r')); next(reader)
    for row in reader:
        fov, cell_id = row[:2]
        cell_id = int(cell_id) 
        
        gi = f'run_{run_id}_fov_{fov}'

        xy = list(map(float, row[2:4]))
        
        if gi in vertices_per_graph and cell_id in vertices_per_graph[gi]: 
            polygons_dict[gi][int(cell_id)].append(xy)

output_parent = os.path.dirname(os.path.abspath(opts.output_file))
if output_parent:
    os.makedirs(output_parent, exist_ok=True)

with open(opts.output_file, 'wb+') as ofile:
    pickle.dump(polygons_dict, ofile)
