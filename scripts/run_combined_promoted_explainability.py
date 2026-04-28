#!/usr/bin/env python3
"""Fit a promoted combined model and export explainability artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import SORBET.learning as learning
import SORBET.reasoning as reasoning
from SORBET.data_handling.graph_model import load_omicsgraph


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_input_dims(graphs_dir: Path, normalization_key: str) -> int:
    for graph_path in sorted(graphs_dir.glob("*.h5py")):
        graph = load_omicsgraph(str(graph_path))
        keys = set(graph.get_node_data_types())
        if normalization_key not in keys:
            raise KeyError(
                f"Graph {graph_path} does not contain normalization key {normalization_key!r}; "
                f"available keys: {sorted(keys)}"
            )
        _, data = graph.get_node_data(normalization_key)
        return int(data.shape[1])
    raise FileNotFoundError(f"No .h5py graphs found in {graphs_dir}")


def graph_ids(graphs_dir: Path) -> list[str]:
    ids = [path.stem for path in sorted(graphs_dir.glob("*.h5py"))]
    if not ids:
        raise FileNotFoundError(f"No .h5py graphs found in {graphs_dir}")
    return ids


def run_plot_command(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + " ".join(cmd) + "\n\n")
        handle.flush()
        subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def plot_step_complete(markers: list[Path], expected_graph_count: int) -> bool:
    if len(markers) == 1 and markers[0].name == "per_graph":
        return markers[0].is_dir() and sum(1 for path in markers[0].iterdir() if path.is_file()) >= expected_graph_count
    return all(marker.exists() for marker in markers)


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--graphs-dir", required=True, type=Path)
    parser.add_argument("--subgraph-masks", required=True, type=Path)
    parser.add_argument("--normalization-key", required=True)
    parser.add_argument("--fixed-config", default=ROOT / "docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--umap-k", type=int, default=10)
    parser.add_argument("--locations-file", type=Path, default=None)
    parser.add_argument("--locations-are-polygons", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing explainability output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs_dir = args.graphs_dir.resolve()
    mask_path = args.subgraph_masks.resolve()
    fixed_config = args.fixed_config.resolve()
    ids = graph_ids(graphs_dir)
    input_dims = infer_input_dims(graphs_dir, args.normalization_key)
    with fixed_config.open(encoding="utf-8") as handle:
        best_config = json.load(handle)

    record = reasoning.create_data_split_record(str(output_dir))
    model_root = Path(record.model_dir) / "combined"
    cell_embedding_path = Path(record.cell_embedding_file)
    subgraph_embedding_path = Path(record.subgraph_embedding_file)

    resume_with_embeddings = args.resume and cell_embedding_path.exists() and subgraph_embedding_path.exists()
    scores: tuple[Optional[float], Optional[float]] = (None, None)
    result_tuple: Optional[tuple[np.ndarray, np.ndarray]] = None
    if resume_with_embeddings:
        print(f"Reusing existing embeddings under {output_dir}")
    else:
        subgraphs_dir = output_dir / "_subgraphs_tmp"
        subgraphs_dir.mkdir(parents=True, exist_ok=True)
        subgraphs_dirpath = learning.preprocess_subgraphs_for_torch(
            str(graphs_dir),
            str(mask_path),
            normalization_key=args.normalization_key,
            subgraphs_dirpath=str(subgraphs_dir),
            progressbar=True,
        )

        dataset = learning.TorchOmicsDataset(str(ROOT), str(subgraphs_dirpath), str(mask_path), split=ids)
        train_params, model_structure = learning.get_model_and_training_specifications(
            best_config,
            learning.GCNSorbetBase,
            input_dims,
            args.random_seed,
        )
        train_params["collate_fn"] = learning.get_collate_fn_for_config(best_config, str(mask_path))
        train_params["validate_step"] = max(1, int(train_params.get("epochs", 50)) - 2)
        train_params["return_graph_level"] = bool(best_config.get("subgraph_attention", False))
        train_params["n_dropout_passes"] = (
            best_config.get("n_dropout_passes", 1) if best_config.get("eval_dropout_variance") else 1
        )
        train_params.pop("num_workers", None)

        model, result_tuple, scores, train_loss, val_loss = learning.train_model(
            learning.GCNSorbetBase,
            model_structure,
            [dataset, dataset],
            **train_params,
            print_lvl=1,
            random_seed=args.random_seed,
            progressbar=True,
        )
        learning.save_model(model, model_structure, str(model_root))
        reasoning.load_model_subgraph_embeddings(
            model,
            dataset,
            ofpath=record.subgraph_embedding_file,
            batch_size=int(train_params["batch_size"]),
        )
        reasoning.load_model_cell_embeddings(
            model,
            dataset,
            str(graphs_dir),
            str(mask_path),
            ofpath=record.cell_embedding_file,
            batch_size=int(train_params["batch_size"]),
        )

    plot_commands: list[list[str]] = []
    if not args.skip_plots:
        plot_steps: list[tuple[list[str], list[Path]]] = []
        plot_steps.append((
            [sys.executable, "scripts/2_2_plot_cell_subgraph_embeddings.py", str(output_dir)],
            [
                Path(record.embeddings_dir) / "cell_niche_embedding_dimred_coords.npz",
                Path(record.embeddings_dir) / "subgraph_embedding_dimred_coords.npz",
            ],
        ))
        plot_steps.append((
            [sys.executable, "scripts/3_1_plot_idws_embeddings.py", str(output_dir), str(args.umap_k)],
            [Path(record.embeddings_dir) / "idw_scores.npz"],
        ))
        if args.locations_file is not None:
            cmd = [
                sys.executable,
                "scripts/3_2_plot_idws_cell_plots.py",
                str(output_dir),
                str(args.locations_file.resolve()),
            ]
            if args.locations_are_polygons:
                cmd.append("--is_polygons")
            plot_steps.append((cmd, [Path(record.plots_dir) / "per_graph"]))
        for idx, (cmd, markers) in enumerate(plot_steps):
            plot_commands.append(cmd)
            if args.resume and plot_step_complete(markers, len(ids)):
                print(f"Skipping existing plot step {idx}: {' '.join(cmd)}")
                continue
            run_plot_command(cmd, output_dir / "logs" / f"plot_{idx}.log")

    if result_tuple is None:
        preds = labels = None
    else:
        preds = np.asarray(result_tuple[0], dtype=float)
        labels = np.asarray(result_tuple[1], dtype=int)
    manifest = {
        "dataset": args.dataset,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "graphs_dir": str(graphs_dir),
        "graph_count": len(ids),
        "subgraph_masks": str(mask_path),
        "subgraph_masks_sha256": sha256_file(mask_path),
        "normalization_key": args.normalization_key,
        "fixed_config": str(fixed_config),
        "fixed_config_sha256": sha256_file(fixed_config),
        "input_dims": input_dims,
        "model_root": str(model_root),
        "cell_embeddings": record.cell_embedding_file,
        "subgraph_embeddings": record.subgraph_embedding_file,
        "locations_file": str(args.locations_file.resolve()) if args.locations_file else None,
        "locations_file_sha256": sha256_file(args.locations_file.resolve()) if args.locations_file else None,
        "train_test_same_graphs_for_reasoning_only": True,
        "combined_model_subgraph_auroc_not_for_reporting": float(scores[0]) if scores[0] is not None else None,
        "combined_model_subgraph_pr_auc_not_for_reporting": float(scores[1]) if scores[1] is not None else None,
        "subgraph_prediction_count": int(preds.size) if preds is not None else None,
        "positive_subgraph_labels": int(labels.sum()) if labels is not None else None,
        "resumed_from_existing_embeddings": resume_with_embeddings,
        "plot_commands": plot_commands,
    }
    write_manifest(output_dir / "explainability_manifest.json", manifest)
    print(f"Explainability artifacts written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
