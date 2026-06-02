import os
import csv
import time
import re

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import torch

import SORBET.data_handling as data_handling
import SORBET.reasoning as reasoning

DEF_C_components = 5

DEF_learning_rate = 1e-2
DEF_iters = 100
DEF_batch_size = 4096

DEF_corr_threshold = 0.0
DEF_tolerance = 1e-20

def fit_model(in_data: np.ndarray, out_data: np.ndarray, C: int = DEF_C_components, chosen_lambda: float = 0.0, 
        learning_rate: float = DEF_learning_rate, max_iters: int = DEF_iters, batch_size: int = DEF_batch_size, 
        correlation_threshold: float = DEF_corr_threshold, tol: float = DEF_tolerance, 
        model_fpath: str = None, model_fit_fpath: str = None,
        init_max_rows: int = 0, init_seed: int = 0, init_method: str = "cca",
        component_checkpoint_fpath: str = None, resume_component_checkpoints: bool = False):
    
    ds = [in_data.shape[1], out_data.shape[1]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if component_checkpoint_fpath and resume_component_checkpoints:
        checkpoint = _latest_component_checkpoint(component_checkpoint_fpath)
        if checkpoint:
            _log(f"Resuming from component checkpoint {checkpoint}")
            model = reasoning.load_cca_model(checkpoint)
            completed = 0 if model.canonical_weight_vectors is None else int(model.canonical_weight_vectors[0].shape[0])
            if completed > C:
                raise ValueError(f"Checkpoint has {completed} components but requested {C}")
            if [int(model.d1), int(model.d2)] != ds:
                raise ValueError(f"Checkpoint dimensions {[model.d1, model.d2]} do not match current data {ds}")
            model.C = C
            model.lambdas = [chosen_lambda, 0.0]
            model.optimizer_class = torch.optim.Adam
            model.LR = learning_rate
            model.maxiters = max_iters
            model.batch_size = batch_size
            model.dev = device
            model.correlation_threshold = correlation_threshold if correlation_threshold else -1
            model.tol = tol
    if model is None:
        model = reasoning.L0SparseCCA(C = C, lambdas = [chosen_lambda, 0.0], ds=ds,
                max_iters = max_iters, batch_size = batch_size, learning_rate = learning_rate,
                dev = device, correlation_threshold = correlation_threshold, tol=tol
                )

    def checkpoint_component(fitted_model, component_idx: int) -> None:
        if not component_checkpoint_fpath:
            return
        checkpoint_path = component_checkpoint_fpath.format(component=component_idx + 1)
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        reasoning.save_cca_model(fitted_model, checkpoint_path)
        _log(f"Wrote component checkpoint {checkpoint_path}")

    model.fit(
        in_data.astype(float, copy=False),
        out_data.astype(float, copy=False),
        init_max_rows=init_max_rows,
        init_seed=init_seed,
        init_method=init_method,
        component_callback=checkpoint_component,
    )

    if model.canonical_weight_vectors is None:
        raise ValueError("Sparse CCA fit produced no canonical weight vectors")
    if any(np.isnan(w).any() for w in model.canonical_weight_vectors):
        raise ValueError("Sparse CCA fit produced NaN canonical weight vectors")

    if model_fpath:
        reasoning.save_cca_model(model, model_fpath)

    if model_fit_fpath:
        fig = model.plot_fit()
        fig.savefig(f'{model_fit_fpath}.svg', format='svg', bbox_inches='tight', transparent=True, dpi=720)
        fig.savefig(f'{model_fit_fpath}.png', format='png', bbox_inches='tight', transparent=True)

    return model


def _latest_component_checkpoint(pattern: str) -> str | None:
    if "{component}" not in pattern:
        return pattern if os.path.isfile(pattern) else None
    directory = os.path.dirname(pattern) or "."
    basename = os.path.basename(pattern)
    escaped = re.escape(basename).replace(re.escape("{component}"), r"(\d+)")
    regex = re.compile(f"^{escaped}$")
    candidates: list[tuple[int, str]] = []
    if not os.path.isdir(directory):
        return None
    for fname in os.listdir(directory):
        match = regex.match(fname)
        if match:
            candidates.append((int(match.group(1)), os.path.join(directory, fname)))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


def _model_summary_row(model, hop, marker_count, in_rows, out_dims, expected_components=None):
    a, b = model.canonical_weight_vectors
    component_count = int(a.shape[0])
    if expected_components is not None and component_count != expected_components:
        raise ValueError(
            f"Hop {hop} produced {component_count} canonical components; "
            f"expected {expected_components}"
        )
    return {
        "hop": hop,
        "input_rows": int(in_rows),
        "marker_count": int(marker_count),
        "embedding_dims": int(out_dims),
        "component_count": component_count,
        "nonzero_marker_weights": int(np.count_nonzero(np.abs(a) > 1e-12)),
        "nonzero_embedding_weights": int(np.count_nonzero(np.abs(b) > 1e-12)),
        "lambda_x": float(model.lambdas[0]),
        "lambda_y": float(model.lambdas[1]),
        "max_iters": int(model.maxiters),
        "batch_size": int(model.batch_size),
        "learning_rate": float(model.LR),
        "init_rows": int(getattr(model, "init_row_count", in_rows)),
        "init_max_rows": int(getattr(model, "init_max_rows", 0)),
        "init_seed": int(getattr(model, "init_seed", 0)),
        "init_method": str(getattr(model, "init_method", "unknown")),
    }


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _log(message: str) -> None:
    print(f"[sparse-cca-combined {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {message}", flush=True)


def _read_existing_summary(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {int(row["hop"]): row for row in rows if row.get("hop") not in {None, ""}}


def _existing_model_is_complete(path, expected_components):
    if not os.path.isfile(path):
        return False
    try:
        model = reasoning.load_cca_model(path)
    except Exception:
        return False
    if model.canonical_weight_vectors is None:
        return False
    weights = model.canonical_weight_vectors
    if any(np.isnan(np.asarray(weight)).any() for weight in weights):
        return False
    return int(np.asarray(weights[0]).shape[0]) == int(expected_components)


def _write_summary(record, csvfile, rows):
    if not rows:
        return
    _write_csv(
        os.path.join(record.model_dir, csvfile),
        rows,
        [
            "hop",
            "input_rows",
            "marker_count",
            "embedding_dims",
            "component_count",
            "nonzero_marker_weights",
            "nonzero_embedding_weights",
            "lambda_x",
            "lambda_y",
            "max_iters",
            "batch_size",
            "learning_rate",
            "init_rows",
            "init_max_rows",
            "init_seed",
            "init_method",
        ],
    )

def _load_matched_raw_data(cell_embedding: np.ndarray, cell_subgraph_keys: np.ndarray, cell_indices: np.ndarray, 
        graph_data_dirpath: str, processing_key: str):

    cell_graph_keys = np.array([sgi.split("_sg_")[0] for sgi in cell_subgraph_keys])
    cell_subgraph_idx = np.array([int(sgi.split("_sg_")[1]) for sgi in cell_subgraph_keys])

    graph_fnames = os.listdir(graph_data_dirpath)
    nmarkers = len(data_handling.load_omicsgraph(os.path.join(graph_data_dirpath, graph_fnames[0])).markers)

    _raw_data = np.zeros((len(cell_graph_keys), nmarkers), dtype=float)

    graph_fnames_dict = {os.path.splitext(gfname)[0]:gfname for gfname in graph_fnames}
    for gid in set(cell_graph_keys):
        graph = data_handling.load_omicsgraph(os.path.join(graph_data_dirpath, graph_fnames_dict[gid]))
        node_data = graph.get_node_data(processing_key)[1]

        graph_vertices = graph.vertices 

        graph_mask = cell_graph_keys == gid
        for sgi in set(cell_subgraph_idx[graph_mask]):
            combined_mask = np.logical_and(graph_mask, cell_subgraph_idx == sgi)
            
            _cell_indices_subset = cell_indices[combined_mask]
            node_data_reidxed = np.array([np.argwhere(ci == graph_vertices).flatten()[0] for ci in _cell_indices_subset])
    
            _raw_data[combined_mask] = node_data[node_data_reidxed]

    return _raw_data, cell_embedding


def _preprocess_graph_structured_data_sampled(
        input_data_dir: str,
        data_key: str,
        output_data: np.ndarray,
        output_labels: np.ndarray,
        output_vertex_indices: np.ndarray,
        nhops: int,
        max_rows: int,
        seed: int,
):
    """Sample graph-structured CCA rows while constructing them.

    This is used for smoke tests. The full manuscript run leaves ``max_rows`` at
    zero and uses the complete graph-structured data path.
    """
    graph_labels = np.array([sgi.split("_sg_")[0] for sgi in output_labels])
    subgraph_indices = np.array([int(sgi.split("_sg_")[1]) for sgi in output_labels])
    rng = np.random.default_rng(seed)
    sampled_cell_rows = np.sort(
        rng.choice(len(output_labels), size=min(max_rows, len(output_labels)), replace=False)
    )
    sampled_cell_mask = np.zeros(len(output_labels), dtype=bool)
    sampled_cell_mask[sampled_cell_rows] = True
    in_rows, out_rows, row_indexing, subgraph_indexing = [], [], [], []
    seen = 0
    graph_indexing = {}
    marker_labels = None
    for idx, ifile in enumerate(sorted(os.listdir(input_data_dir))):
        if not ifile.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(ifile)[0]
        graph_indexing[graph_id] = idx
        embedding_mask = np.logical_and(graph_labels == graph_id, sampled_cell_mask)
        if not np.any(embedding_mask):
            continue
        vertices = output_vertex_indices[embedding_mask]
        embeddings = output_data[embedding_mask]
        sg_indices = subgraph_indices[embedding_mask]
        graph = data_handling.load_omicsgraph(os.path.join(input_data_dir, ifile))
        markers, node_data = graph.get_node_data(data_key)
        marker_labels = markers
        input_data_dict = {vi: di for vi, di in zip(graph.vertices, node_data)}
        for vi, emb, sg_idx in zip(vertices, embeddings, sg_indices):
            neighborhood = set(graph.get_khop_neighborhood(vi, nhops))
            if nhops > 1:
                neighborhood = neighborhood.difference(graph.get_khop_neighborhood(vi, nhops - 1))
            neighborhood.discard(vi)
            for vj in neighborhood:
                if vj not in input_data_dict:
                    continue
                seen += 1
                candidate = (input_data_dict[vj], emb, [vi, vj, idx, sg_idx], sg_idx)
                if len(in_rows) < max_rows:
                    in_rows.append(candidate[0])
                    out_rows.append(candidate[1])
                    row_indexing.append(candidate[2])
                    subgraph_indexing.append(candidate[3])
                else:
                    replacement = rng.integers(0, seen)
                    if replacement < max_rows:
                        in_rows[replacement] = candidate[0]
                        out_rows[replacement] = candidate[1]
                        row_indexing[replacement] = candidate[2]
                        subgraph_indexing[replacement] = candidate[3]
    if not in_rows:
        raise ValueError(f"No sampled CCA rows were generated for hop {nhops}")
    indexing = reasoning.CCADataIndexing(
        row_indexing=np.asarray(row_indexing),
        graph_indexing=graph_indexing,
        subgraph_indexing=np.asarray(subgraph_indexing),
        in_col_indexing=marker_labels,
    )
    return reasoning.CCAData(
        in_array=np.vstack(in_rows),
        out_array=np.vstack(out_rows),
        indexing=indexing,
    )
    
if __name__=='__main__':
    _default_regularization = [0.1, 1.0] #[10**i for i in range(-8, 8, 2)]

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("reasoning_directory", type=str)
    parser.add_argument("graphs_directory", type=str)
    parser.add_argument("data_key", type=str)
    parser.add_argument("chosen_lambda", type=float)
    
    parser.add_argument("-i", "--max_iters", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--max_cells", type=int, default=0)
    parser.add_argument("--init_max_rows", type=int, default=0)
    parser.add_argument("--init_seed", type=int, default=0)
    parser.add_argument("--init_method", choices=["cca", "cov_svd"], default="cca")
    parser.add_argument("--components", type=int, default=DEF_C_components)
    parser.add_argument("--hops", type=str, default="0,1,2,3")
    parser.add_argument("--fail_on_incomplete", action="store_true")
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument("--resume_component_checkpoints", action="store_true")

    parser.add_argument("--model_fpath", type=str, default="sparse_cca_model_hop_{0}.p")
    parser.add_argument("--model_fit_fpath", type=str, default="sparse_cca_model_fit_hop_{0}")
    parser.add_argument("--component_checkpoint_fpath", type=str, default="sparse_cca_model_hop_{0}_component_{component}.p")
    parser.add_argument("--marker_csvfile", type=str, default="markers.csv")
    parser.add_argument("--summary_csvfile", type=str, default="sparse_cca_combined_fit_summary.csv")
    opts = parser.parse_args()

    hops = [int(h.strip()) for h in opts.hops.split(",") if h.strip()]
    if not hops:
        raise ValueError("--hops resolved to an empty hop list")
    if any(h < 0 for h in hops):
        raise ValueError("--hops must be non-negative integers")

    record = reasoning.create_data_split_record(opts.reasoning_directory)
    
    # Reload previously calculated embeddings
    cell_embedding, cell_labels, cell_subgraph_keys, cell_indices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    cell_embedding = cell_embedding.astype(float)

    subgraph_embedding, subgraph_labels, subgraph = reasoning.load_model_precomputed_embedding(record.subgraph_embedding_file)
    subgraph_embedding = subgraph_embedding.astype(float)

    fit_rows = []
    marker_list = None
    summary_path = os.path.join(record.model_dir, opts.summary_csvfile)
    existing_summary = _read_existing_summary(summary_path)

    if 0 in hops:
        model_path = os.path.join(record.model_dir, opts.model_fpath.format("0"))
        marker_path = os.path.join(record.model_dir, "markers_hop_0.csv")
        if (
            opts.resume_existing
            and 0 in existing_summary
            and os.path.isfile(marker_path)
            and _existing_model_is_complete(model_path, opts.components)
        ):
            _log("Reusing existing complete hop 0 model")
            fit_rows.append(existing_summary[0])
            with open(marker_path, newline="") as handle:
                marker_list = next(csv.reader(handle))
        else:
            _log("Loading matched hop 0 raw marker data")
            _raw_data, _cell_niche_embeddings  = _load_matched_raw_data(cell_embedding, cell_subgraph_keys, cell_indices, opts.graphs_directory, opts.data_key)
            first_graph = next(fname for fname in sorted(os.listdir(opts.graphs_directory)) if fname.endswith(".h5py"))
            marker_list = data_handling.load_omicsgraph(
                os.path.join(opts.graphs_directory, first_graph)
            ).markers
            if opts.max_cells and _raw_data.shape[0] > opts.max_cells:
                rng = np.random.default_rng(0)
                selected = np.sort(rng.choice(_raw_data.shape[0], size=opts.max_cells, replace=False))
                _raw_data = _raw_data[selected]
                _cell_niche_embeddings = _cell_niche_embeddings[selected]
            _log(f"Fitting hop 0 with X={_raw_data.shape}, Y={_cell_niche_embeddings.shape}, lambda={opts.chosen_lambda}")
            model = fit_model(_raw_data, _cell_niche_embeddings,
                    C = opts.components,
                    chosen_lambda = opts.chosen_lambda,
                    learning_rate = opts.learning_rate,
                    max_iters = opts.max_iters,
                    batch_size = opts.batch_size,
                    init_max_rows = opts.init_max_rows,
                    init_seed = opts.init_seed,
                    init_method = opts.init_method,
                    component_checkpoint_fpath = os.path.join(record.model_dir, opts.component_checkpoint_fpath.format("0", component="{component}")),
                    resume_component_checkpoints = opts.resume_component_checkpoints,
                    model_fpath = model_path, 
                    model_fit_fpath = os.path.join(record.model_dir, opts.model_fit_fpath.format("0")))
            fit_rows.append(
                _model_summary_row(
                    model, 0, len(marker_list), _raw_data.shape[0], _cell_niche_embeddings.shape[1],
                    expected_components=opts.components if opts.fail_on_incomplete else None,
                )
            )
            with open(marker_path, "w", newline="") as ofile:
                writer = csv.writer(ofile, delimiter=",")
                writer.writerow(marker_list)
            _write_summary(record, opts.summary_csvfile, fit_rows)
            _log("Finished hop 0")

    # Iterate over all additional hops:
    for nhops in [h for h in hops if h > 0]:
        model_path = os.path.join(record.model_dir, opts.model_fpath.format(str(nhops)))
        marker_path = os.path.join(record.model_dir, f"markers_hop_{nhops}.csv")
        if (
            opts.resume_existing
            and nhops in existing_summary
            and os.path.isfile(marker_path)
            and _existing_model_is_complete(model_path, opts.components)
        ):
            _log(f"Reusing existing complete hop {nhops} model")
            fit_rows.append(existing_summary[nhops])
            with open(marker_path, newline="") as handle:
                marker_list = next(csv.reader(handle))
            continue
        _log(f"Building graph-structured CCA rows for hop {nhops}")
        if opts.max_cells:
            cca_data = _preprocess_graph_structured_data_sampled(
                opts.graphs_directory,
                opts.data_key,
                cell_embedding,
                cell_subgraph_keys,
                cell_indices,
                nhops=nhops,
                max_rows=opts.max_cells,
                seed=nhops,
            )
        else:
            cca_data = reasoning.preprocess_graph_structured_data(opts.graphs_directory, opts.data_key,
                    cell_embedding, cell_subgraph_keys, cell_indices, nhops=nhops)
        marker_list = cca_data.indexing.in_col_indexing
        _log(f"Fitting hop {nhops} with X={cca_data.in_array.shape}, Y={cca_data.out_array.shape}, lambda={opts.chosen_lambda}")
        model = fit_model(cca_data.in_array, cca_data.out_array,  
                C = opts.components,
                chosen_lambda = opts.chosen_lambda,
                learning_rate = opts.learning_rate,
                max_iters = opts.max_iters,
                batch_size = opts.batch_size,
                init_max_rows = opts.init_max_rows,
                init_seed = opts.init_seed + nhops,
                init_method = opts.init_method,
                component_checkpoint_fpath = os.path.join(record.model_dir, opts.component_checkpoint_fpath.format(str(nhops), component="{component}")),
                resume_component_checkpoints = opts.resume_component_checkpoints,
                model_fpath = model_path, 
                model_fit_fpath = os.path.join(record.model_dir, opts.model_fit_fpath.format(str(nhops))))
        fit_rows.append(
            _model_summary_row(
                model, nhops, len(marker_list), cca_data.in_array.shape[0], cca_data.out_array.shape[1],
                expected_components=opts.components if opts.fail_on_incomplete else None,
            )
        )
        with open(marker_path, "w", newline="") as ofile:
            writer = csv.writer(ofile, delimiter=",")
            writer.writerow(marker_list)
        _write_summary(record, opts.summary_csvfile, fit_rows)
        _log(f"Finished hop {nhops}")

    if marker_list is None:
        raise ValueError("No marker list was resolved; no sparse CCA hops were fit")
    with open(os.path.join(record.model_dir, opts.marker_csvfile), 'w+', newline="") as ofile:
        writer = csv.writer(ofile, delimiter=',')
        writer.writerow(marker_list)
    _write_summary(record, opts.summary_csvfile, fit_rows)
    _log(f"Wrote sparse CCA combined summary for {len(fit_rows)} hops")
