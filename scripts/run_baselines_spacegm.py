#!/usr/bin/env python3
"""Run Space-GM baseline: subgraph GNN with cell type and biomarker features."""
import argparse
import csv
import json
import os
import pickle
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from SORBET.baselines import spacegm
from SORBET.baselines.utils import extract_graph_data


def create_networkx_graph(
    graph_id,
    graph_label,
    graph_vertices,
    graph_edges,
    data_arr,
    markers,
    cell_typing_dct,
):
    """Build a NetworkX graph compatible with Space-GM."""
    node_data = dict()
    for vi, di in zip(graph_vertices, data_arr):
        biomarker_expression = {marker: val for marker, val in zip(markers, di)}
        cell_type = cell_typing_dct[graph_id].get(vi, -1)
        node_info = {
            "cell_id": vi,
            "cell_type": cell_type,
            "biomarker_expression": biomarker_expression,
            "voronoi_polygon": None,
        }
        node_data[vi] = node_info

    _node_subset = sorted(set(ni for edge in graph_edges for ni in edge))
    re_indexing = {ni: idx for idx, ni in enumerate(_node_subset)}

    edges_reidxed = [(re_indexing[ei], re_indexing[ej]) for ei, ej in graph_edges]
    edges_reidxed.extend(
        (re_indexing[ej], re_indexing[ei]) for ei, ej in graph_edges
    )
    edges_reidxed.extend((re_indexing[ei], re_indexing[ei]) for ei in _node_subset)
    nodes_reidxed = [re_indexing[ni] for ni in _node_subset]

    G = nx.Graph()
    G.add_nodes_from(nodes_reidxed)
    G.add_edges_from(edges_reidxed)

    node_data_reidxed = {
        re_indexing[vi]: di for vi, di in node_data.items() if vi in re_indexing
    }
    nx.set_node_attributes(G, node_data_reidxed)

    edge_properties = {
        _e: {"distance": 10, "edge_type": "neighbor"} for _e in edges_reidxed
    }
    nx.set_edge_attributes(G, edge_properties)

    G.region_id = graph_id
    return G


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_directory", type=str)
    parser.add_argument("splits_directory", type=str)
    parser.add_argument("cell_types_filepath", type=str)
    parser.add_argument("output_directory", type=str)
    parser.add_argument("--graph_directory", type=str, default="spacegm_graphs")
    parser.add_argument("--data_key", type=str, default="non_normalized")
    parser.add_argument("--force_recompute", action="store_true", default=False)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--num-iterations", type=int, default=50)
    parser.add_argument("--num-eval-iterations", type=int, default=10)
    opts = parser.parse_args()

    if not os.path.isdir(opts.data_directory):
        print(f"Error: data directory not found: {opts.data_directory}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(opts.splits_directory):
        print(f"Error: splits directory not found: {opts.splits_directory}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(opts.cell_types_filepath):
        print(f"Error: cell types file not found: {opts.cell_types_filepath}", file=sys.stderr)
        sys.exit(1)
    os.makedirs(opts.output_directory, exist_ok=True)

    try:
        graph_ids, graph_labels, (vertices, edges), data_arrs, markers = extract_graph_data(
            opts.data_directory, opts.data_key
        )
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"Error loading graph data: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(opts.cell_types_filepath, "rb") as ifile:
            cell_typing_dct = pickle.load(ifile)
    except OSError as e:
        print(f"Error reading cell types: {e}", file=sys.stderr)
        sys.exit(1)

    graph_labels_lst = [["REGION_ID", "response_status"]]
    spacegm_outputs_dirpath = os.path.join(opts.output_directory, "spacegm")
    output_graphs_dirpath = os.path.join(spacegm_outputs_dirpath, opts.graph_directory)
    os.makedirs(output_graphs_dirpath, exist_ok=True)
    output_graph_labels_file = os.path.join(
        spacegm_outputs_dirpath, "full_graph_labels.csv"
    )

    if len(os.listdir(output_graphs_dirpath)) == 0 or opts.force_recompute:
        for graph_id, graph_label, graph_vertices, graph_edges, node_data in zip(
            graph_ids, graph_labels, vertices, edges, data_arrs
        ):
            graph = create_networkx_graph(
                graph_id,
                graph_label,
                graph_vertices,
                graph_edges,
                node_data,
                markers,
                cell_typing_dct,
            )
            graph_fpath = os.path.join(output_graphs_dirpath, f"{graph_id}.gpkl")
            with open(graph_fpath, "wb+") as ofile:
                pickle.dump(graph, ofile)
            graph_labels_lst.append([graph_id, graph_label])

        with open(output_graph_labels_file, "w+") as ofile:
            writer = csv.writer(ofile)
            writer.writerows(graph_labels_lst)

    dataset_kwargs = {
        "transform": [],
        "pre_transform": None,
        "raw_folder_name": opts.graph_directory,
        "processed_folder_name": f"{opts.graph_directory}_processed",
        "node_features": ["cell_type", "biomarker_expression"],
        "subgraph_size": 3,
        "subgraph_source": "on-the-fly",
        "subgraph_allow_distant_edge": True,
        "subgraph_radius_limit": -1,
    }

    lower_bound, upper_bound = np.infty, -np.infty
    for ifile in os.listdir(output_graphs_dirpath):
        with open(os.path.join(output_graphs_dirpath, ifile), "rb") as f:
            graph = pickle.load(f)
        _lb = min(
            min(graph.nodes[idx]["biomarker_expression"].values())
            for idx in graph.nodes()
        )
        _ub = max(
            max(graph.nodes[idx]["biomarker_expression"].values())
            for idx in graph.nodes()
        )
        lower_bound = min(_lb, lower_bound)
        upper_bound = max(_ub, upper_bound)

    graph_label_mapping_fpath = os.path.join(
        spacegm_outputs_dirpath, "full_graph_labels.csv"
    )
    with open(graph_label_mapping_fpath, "r") as f:
        reader = csv.reader(f)
        next(reader)
        graph_labels_mapping = {graph_id: int(label) for graph_id, label in reader}

    feature_kwargs = {
        "biomarker_expression_process_method": "linear",
        "biomarker_expression_lower_bound": lower_bound,
        "biomarker_expression_upper_bound": upper_bound,
        "neighborhood_size": 10,
    }
    dataset_kwargs.update(feature_kwargs)

    dataset = spacegm.CellularGraphDataset(spacegm_outputs_dirpath, **dataset_kwargs)
    dataset_gid_order = dataset.region_ids
    print("Loaded CellularGraphDataset")

    transformers = [
        spacegm.AddCenterCellType(dataset),
        spacegm.AddGraphLabel(output_graph_labels_file, tasks=["response_status"]),
    ]
    dataset.set_transforms(transformers)

    model_kwargs = {
        "num_layer": dataset.subgraph_size,
        "num_node_type": len(dataset.cell_type_mapping) + 1,
        "num_feat": data_arrs[0].shape[1],
        "emb_dim": 512,
        "num_node_tasks": len(dataset.cell_type_mapping),
        "num_graph_tasks": 1,
        "node_embedding_output": "last",
        "drop_ratio": 0.25,
        "graph_pooling": "max",
        "gnn_type": "gin",
    }

    train_kwargs = {
        "batch_size": 64,
        "lr": 0.001,
        "graph_loss_weight": 1.0,
        "num_iterations": opts.num_iterations,
        "node_task_loss_fn": nn.CrossEntropyLoss(),
        "graph_task_loss_fn": spacegm.models.BinaryCrossEntropy(),
        "evaluate_fn": [
            spacegm.train.evaluate_by_sampling_subgraphs,
            spacegm.train.evaluate_by_full_graph,
            spacegm.train.save_model_weight,
        ],
        "evaluate_freq": 10,
    }
    evaluate_kwargs = {
        "node_task_evaluate_fn": spacegm.inference.cell_type_prediction_evaluate_fn,
        "graph_task_evaluate_fn": spacegm.inference.graph_classification_evaluate_fn,
        "full_graph_node_task_evaluate_fn": spacegm.inference.full_graph_cell_type_prediction_evaluate_fn,
        "full_graph_graph_task_evaluate_fn": spacegm.inference.full_graph_graph_classification_evaluate_fn,
        "num_eval_iterations": opts.num_eval_iterations,
    }
    train_kwargs.update(evaluate_kwargs)

    for idir in sorted(os.listdir(opts.splits_directory)):
        if "repeat_" not in idir:
            continue
        data_split_filepath = os.path.join(opts.splits_directory, idir, "data_split.json")
        if not os.path.isfile(data_split_filepath):
            print(f"Warning: skipping {idir}, missing data_split.json", file=sys.stderr)
            continue
        with open(data_split_filepath, "r") as f:
            data_split = json.load(f)
        output_dirpath = os.path.join(opts.output_directory, idir, "spacegm")
        os.makedirs(output_dirpath, exist_ok=True)

        for idx, (train, val, test) in enumerate(data_split):
            ofpath = os.path.join(output_dirpath, f"split_{idx}_results.p")
            if os.path.exists(ofpath) and not opts.force_recompute:
                print(f"Skipping split {idx} in {idir}; existing result found")
                continue

            repeat_idx = int(idir.split("_")[-1])
            random_seed = opts.seed_base + repeat_idx * 100 + idx
            random.seed(random_seed)
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(random_seed)
                torch.cuda.manual_seed_all(random_seed)

            train_c = [*train, *val]
            train_c_inds = [
                i for i, gid in enumerate(dataset_gid_order) if gid in train_c
            ]
            test_inds = [
                i for i, gid in enumerate(dataset_gid_order) if gid in test
            ]

            model = spacegm.GNN_pred(**model_kwargs)
            device = "cuda" if torch.cuda.is_available() else "cpu"

            evaluate_kwargs["score_file"] = os.path.join(
                output_dirpath, f"split_{idx}_results.txt"
            )
            evaluate_kwargs["model_folder"] = os.path.join(
                output_dirpath, f"split_{idx}_models"
            )
            train_kwargs.update(evaluate_kwargs)

            # Do not pass test as valid_inds (train-test leak). Use valid_inds=None so
            # evaluation during training is on train only; test is used only for final prediction.
            model = spacegm.train.train_subgraph(
                model,
                dataset,
                device,
                train_inds=train_c_inds,
                valid_inds=None,
                **train_kwargs,
            )

            node_preds, graph_preds = spacegm.inference.collect_predict_for_all_nodes(
                model,
                dataset,
                device,
                inds=test_inds,
                shuffle=True,
                subsample_ratio=0.2,
                num_workers=0,
                **train_kwargs,
            )

            labels, preds, test_ids = list(), list(), list()
            for graph_idx, _preds in graph_preds.items():
                graph_id = dataset_gid_order[graph_idx]
                test_ids.append(graph_id)
                _logits = np.array([pi for pi in _preds if pi is not None])
                _graph_pred = np.mean(1 / (1 + np.exp(-1 * _logits)))
                preds.append(_graph_pred)
                labels.append(graph_labels_mapping[graph_id])

            auroc = roc_auc_score(labels, preds)
            print(f"Split Idx {idx} in {idir} with AUROC: {auroc:.3f}")

            with open(ofpath, "wb+") as ofile:
                pickle.dump([labels, preds, [test_ids]], ofile)


if __name__ == "__main__":
    main()
