#!/usr/bin/env python3
"""Recover the CosMx T-cell activation CPS analysis from current artifacts.

This script intentionally replaces the broken legacy
``3_3_sub_tcell_analysis.py`` execution path with a small, auditable analysis:

* load current CosMx graph files;
* load scVI-transferred cell-type labels from the h5ad files;
* average model-faithful CPS/IDWS scores per physical cell;
* test whether T cells near MHC-expressing APCs have shifted CPS values.

The output is a set of CSV tables and heatmaps. Large outputs should be written
outside git; only small summaries/manifests belong in the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


RunFov = tuple[int, int]
CellKey = tuple[int, int, int]

CLASS_I_MHC = ("HLA-A", "HLA-B", "HLA-C", "HLA-E")
CLASS_II_MHC = ("HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "HLA-DRA", "HLA-DRB1", "HLA-DRB5")
CD4_SUBTYPE_MARKERS = ("STAT1", "STAT3", "STAT4", "STAT6", "IL17A", "IL17B", "IL17D", "CXCR5")

DEFAULT_GRAPH_ROOT = Path("/banach1/shay/CosMx_graphs")
DEFAULT_H5AD_5612 = Path("/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad")
DEFAULT_H5AD_5619 = Path("/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad")
DEFAULT_SCORES_NPZ = Path(
    "/banach1/shay/submission_ready_20260428/downstream_runs/"
    "model_faithful_cps_by_dataset_20260516_001/cosmx/attribution_weighted_idws_scores.npz"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/banach1/shay/submission_ready_20260428/downstream_runs/"
    "tcell_activation_model_faithful_cps_20260516_001"
)


@dataclass(frozen=True)
class GraphData:
    run_id: int
    fov_id: int
    label: int
    vertices: np.ndarray
    adjacency: dict[int, set[int]]
    markers: list[str]
    data: np.ndarray
    marker_index: dict[str, int]
    vertex_index: dict[int, int]


def decode_values(values: Iterable[object]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_h5ad_arg(raw: str) -> tuple[int | None, Path]:
    if "=" in raw:
        run_id, path = raw.split("=", 1)
        return int(run_id), Path(path).resolve()
    return None, Path(raw).resolve()


def parse_cosmx_obs_name(obs_name: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(?P<cell>\d+)_(?P<fov>\d+)-(?P<run>\d+)", str(obs_name))
    if not match:
        raise ValueError(f"Cannot parse CosMx obs name: {obs_name!r}")
    return int(match.group("run")), int(match.group("fov")), int(match.group("cell"))


def read_h5ad_obs_index(path: Path) -> list[str]:
    with h5py.File(path, "r") as handle:
        if "obs/_index" not in handle:
            raise ValueError(f"{path} missing obs/_index")
        return decode_values(handle["obs/_index"][:])


def read_h5ad_categorical(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as handle:
        obs_path = f"obs/{key}"
        if obs_path not in handle:
            raise ValueError(f"{path} missing {obs_path}")
        obj = handle[obs_path]
        if isinstance(obj, h5py.Group):
            categories = decode_values(obj["categories"][:])
            codes = obj["codes"][:]
            return [categories[int(code)] if int(code) >= 0 else "" for code in codes]
        return decode_values(obj[:])


def load_cell_type_map(h5ads: list[tuple[int | None, Path]], cell_type_key: str) -> tuple[dict[RunFov, dict[int, str]], Counter[str]]:
    mapping: dict[RunFov, dict[int, str]] = defaultdict(dict)
    counts: Counter[str] = Counter()
    for run_override, path in h5ads:
        obs_names = read_h5ad_obs_index(path)
        cell_types = read_h5ad_categorical(path, cell_type_key)
        if len(obs_names) != len(cell_types):
            raise ValueError(f"{path} obs index and {cell_type_key} lengths differ")
        for obs_name, cell_type in zip(obs_names, cell_types):
            run_id, fov_id, cell_id = parse_cosmx_obs_name(obs_name)
            if run_override is not None:
                run_id = run_override
            counts[cell_type] += 1
            if cell_type == "?":
                continue
            mapping[(run_id, fov_id)][cell_id] = cell_type
    return dict(mapping), counts


def parse_subgraph_id(subgraph_id: object) -> tuple[int, int] | None:
    match = re.fullmatch(r"run_(\d+)_fov_(\d+)_sg_\d+", str(subgraph_id))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def load_cell_scores(scores_npz: Path, score_key: str) -> tuple[dict[CellKey, float], dict[str, object]]:
    data = np.load(scores_npz, allow_pickle=True)
    missing = {score_key, "subgraphs", "vertices"}.difference(data.files)
    if missing:
        raise ValueError(f"{scores_npz} missing required keys: {sorted(missing)}")
    accum: dict[CellKey, list[float]] = defaultdict(list)
    labels_by_cell: dict[CellKey, set[int]] = defaultdict(set)
    malformed = 0
    for subgraph, vertex, score in zip(data["subgraphs"], data["vertices"], data[score_key]):
        parsed = parse_subgraph_id(subgraph)
        if parsed is None:
            malformed += 1
            continue
        run_id, fov_id = parsed
        key = (run_id, fov_id, int(vertex))
        accum[key].append(float(score))
    if "labels" in data.files:
        for subgraph, vertex, label in zip(data["subgraphs"], data["vertices"], data["labels"]):
            parsed = parse_subgraph_id(subgraph)
            if parsed is None:
                continue
            run_id, fov_id = parsed
            labels_by_cell[(run_id, fov_id, int(vertex))].add(int(label))
    scores = {key: float(np.mean(values)) for key, values in accum.items()}
    duplicate_counts = [len(values) for values in accum.values()]
    meta = {
        "rows": int(len(data[score_key])),
        "unique_cells": int(len(scores)),
        "malformed_subgraph_ids": int(malformed),
        "mean_instances_per_cell": float(np.mean(duplicate_counts)) if duplicate_counts else math.nan,
        "max_instances_per_cell": int(max(duplicate_counts)) if duplicate_counts else 0,
        "cells_with_conflicting_labels": int(sum(1 for labels in labels_by_cell.values() if len(labels) > 1)),
    }
    return scores, meta


def parse_graph_name(path: Path) -> RunFov:
    match = re.fullmatch(r"run_(\d+)_fov_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Cannot parse graph name: {path.name}")
    return int(match.group(1)), int(match.group(2))


def load_graph(path: Path, marker_data_key: str) -> GraphData:
    run_id, fov_id = parse_graph_name(path)
    with h5py.File(path, "r") as handle:
        vertices = np.asarray(handle["vertices"][:], dtype=int)
        edges = np.asarray(handle["edges"][:], dtype=int)
        label = int(np.asarray(handle["graph_label"][:]).flat[0])
        node_group = handle[f"node_data/{marker_data_key}"]
        markers = decode_values(node_group["markers"][:])
        data = np.asarray(node_group["data"][:], dtype=float)
    adjacency: dict[int, set[int]] = {int(vertex): set() for vertex in vertices}
    for a, b in edges:
        ai, bi = int(a), int(b)
        adjacency.setdefault(ai, set()).add(bi)
        adjacency.setdefault(bi, set()).add(ai)
    vertex_index = {int(vertex): idx for idx, vertex in enumerate(vertices)}
    return GraphData(
        run_id=run_id,
        fov_id=fov_id,
        label=label,
        vertices=vertices,
        adjacency=adjacency,
        markers=markers,
        data=data,
        marker_index={marker: idx for idx, marker in enumerate(markers)},
        vertex_index=vertex_index,
    )


def khop_neighbors(adjacency: dict[int, set[int]], center: int, k: int) -> set[int]:
    seen = {center}
    frontier = {center}
    out: set[int] = set()
    for _ in range(k):
        nxt: set[int] = set()
        for vertex in frontier:
            nxt.update(adjacency.get(vertex, set()))
        nxt.difference_update(seen)
        out.update(nxt)
        seen.update(nxt)
        frontier = nxt
        if not frontier:
            break
    return out


def collect_cd4_marker_values(
    graph_paths: list[Path],
    marker_data_key: str,
    cell_type_map: dict[RunFov, dict[int, str]],
    scores: dict[CellKey, float],
) -> tuple[dict[str, float], Counter[str]]:
    values: dict[str, list[float]] = {marker: [] for marker in CD4_SUBTYPE_MARKERS}
    counts: Counter[str] = Counter()
    for path in graph_paths:
        graph = load_graph(path, marker_data_key)
        missing = [marker for marker in CD4_SUBTYPE_MARKERS if marker not in graph.marker_index]
        if missing:
            raise ValueError(f"{path} missing CD4 subtype markers: {missing}")
        per_fov_types = cell_type_map.get((graph.run_id, graph.fov_id), {})
        for vertex, cell_type in per_fov_types.items():
            if cell_type != "T.CD4":
                continue
            if (graph.run_id, graph.fov_id, int(vertex)) not in scores:
                continue
            if int(vertex) not in graph.vertex_index:
                continue
            row = graph.vertex_index[int(vertex)]
            counts["CD4_scored"] += 1
            for marker in CD4_SUBTYPE_MARKERS:
                values[marker].append(float(graph.data[row, graph.marker_index[marker]]))
    medians = {marker: float(np.median(vals)) if vals else math.nan for marker, vals in values.items()}
    return medians, counts


def cd4_subtypes(expr: dict[str, float], medians: dict[str, float]) -> list[str]:
    th1 = expr["STAT1"] > medians["STAT1"] or expr["STAT4"] > medians["STAT4"]
    th2 = expr["STAT6"] > medians["STAT6"]
    il17 = any(expr[gene] > medians[gene] for gene in ("IL17A", "IL17B", "IL17D"))
    stat3 = expr["STAT3"] > medians["STAT3"]
    th17 = il17 and stat3
    tfh = stat3 and expr["CXCR5"] > medians["CXCR5"] and not il17
    naive = not any(expr[gene] > medians[gene] for gene in ("STAT1", "STAT3", "STAT4", "STAT6"))
    flags = {"CD4_Th1": th1, "CD4_Th2": th2, "CD4_Th17": th17, "CD4_TFh": tfh, "CD4_Naive": naive}
    active = [name for name, flag in flags.items() if flag]
    groups = ["CD4_all"]
    if len(active) == 1:
        groups.append(active[0])
    elif len(active) > 1:
        groups.append("CD4_Ambiguous")
    else:
        groups.append("CD4_Unassigned")
    return groups


def build_events(
    graph_paths: list[Path],
    marker_data_key: str,
    cell_type_map: dict[RunFov, dict[int, str]],
    scores: dict[CellKey, float],
    cd4_medians: dict[str, float],
    neighborhood_hop: int,
    expression_threshold: float,
    max_centers_per_graph: int,
) -> tuple[list[dict[str, object]], Counter[str]]:
    events: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    cd4_apcs = ("B.cell", "Macrophage")
    cd8_apcs = ("Mal", "CAF", "Endo.")
    required = set(CLASS_I_MHC) | set(CLASS_II_MHC) | set(CD4_SUBTYPE_MARKERS)
    for path in graph_paths:
        graph = load_graph(path, marker_data_key)
        missing = sorted(required.difference(graph.marker_index))
        if missing:
            raise ValueError(f"{path} missing required markers: {missing}")
        per_fov_types = cell_type_map.get((graph.run_id, graph.fov_id), {})
        centers = [
            int(vertex)
            for vertex, cell_type in per_fov_types.items()
            if cell_type in {"T.CD4", "T.CD8"}
            and int(vertex) in graph.vertex_index
            and (graph.run_id, graph.fov_id, int(vertex)) in scores
        ]
        centers = sorted(centers)
        if max_centers_per_graph > 0:
            centers = centers[:max_centers_per_graph]
        counts["graphs_processed"] += 1
        counts["tcell_centers_processed"] += len(centers)
        for center in centers:
            cell_type = per_fov_types.get(center)
            row = graph.vertex_index[center]
            if cell_type == "T.CD4":
                expr = {marker: float(graph.data[row, graph.marker_index[marker]]) for marker in CD4_SUBTYPE_MARKERS}
                tcell_groups = cd4_subtypes(expr, cd4_medians)
                apcs = cd4_apcs
                genes = CLASS_II_MHC
            elif cell_type == "T.CD8":
                tcell_groups = ["CD8_all"]
                apcs = cd8_apcs
                genes = CLASS_I_MHC
            else:
                continue
            neighbors = khop_neighbors(graph.adjacency, center, neighborhood_hop)
            for apc in apcs:
                apc_vertices = [v for v in neighbors if per_fov_types.get(int(v)) == apc and int(v) in graph.vertex_index]
                if not apc_vertices:
                    continue
                apc_rows = np.array([graph.vertex_index[int(v)] for v in apc_vertices], dtype=int)
                for gene in genes:
                    gene_idx = graph.marker_index[gene]
                    exposed = bool(np.nanmax(graph.data[apc_rows, gene_idx]) > expression_threshold)
                    for group in tcell_groups:
                        events.append(
                            {
                                "run_id": graph.run_id,
                                "fov_id": graph.fov_id,
                                "graph_label": graph.label,
                                "center_vertex": center,
                                "center_cell_type": cell_type,
                                "tcell_group": group,
                                "apc_type": apc,
                                "mhc_gene": gene,
                                "exposed": int(exposed),
                                "cps": scores[(graph.run_id, graph.fov_id, center)],
                                "n_apc_neighbors": len(apc_vertices),
                            }
                        )
    counts["events"] = len(events)
    return events, counts


def fdr_by(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    sorted_p = np.asarray(p_values, dtype=float)[order]
    correction = float(np.sum(1.0 / np.arange(1, m + 1)))
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m, 0, -1):
        value = sorted_p[rank - 1] * m * correction / rank
        running = min(running, value)
        adjusted[rank - 1] = min(running, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out.tolist()


def bootstrap_median_diff_ci(x: np.ndarray, y: np.ndarray, n_bootstrap: int, seed: int, alpha: float) -> tuple[float, float]:
    if n_bootstrap <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for idx in range(n_bootstrap):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        diffs[idx] = float(np.median(xb) - np.median(yb))
    low, high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def summarize_tests(
    events: list[dict[str, object]],
    min_group_size: int,
    n_bootstrap: int,
    bootstrap_seed: int,
    ci_alpha: float,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, int], dict[int, list[float]]] = defaultdict(lambda: {0: [], 1: []})
    for row in events:
        key = (str(row["tcell_group"]), str(row["apc_type"]), str(row["mhc_gene"]), int(row["graph_label"]))
        grouped[key][int(row["exposed"])].append(float(row["cps"]))

    rows: list[dict[str, object]] = []
    p_values: list[float] = []
    valid_indices: list[int] = []
    for key, values in sorted(grouped.items()):
        exposed = np.asarray(values[1], dtype=float)
        unexposed = np.asarray(values[0], dtype=float)
        tcell_group, apc_type, mhc_gene, graph_label = key
        row: dict[str, object] = {
            "tcell_group": tcell_group,
            "apc_type": apc_type,
            "mhc_gene": mhc_gene,
            "graph_label": graph_label,
            "n_exposed": int(len(exposed)),
            "n_unexposed": int(len(unexposed)),
            "median_exposed": float(np.median(exposed)) if len(exposed) else math.nan,
            "median_unexposed": float(np.median(unexposed)) if len(unexposed) else math.nan,
            "mean_exposed": float(np.mean(exposed)) if len(exposed) else math.nan,
            "mean_unexposed": float(np.mean(unexposed)) if len(unexposed) else math.nan,
            "median_diff_exposed_minus_unexposed": math.nan,
            "median_diff_ci_low": math.nan,
            "median_diff_ci_high": math.nan,
            "mannwhitney_u": math.nan,
            "p_value": math.nan,
            "q_value_by_all_tests": math.nan,
            "cliffs_delta": math.nan,
            "significant_q05": 0,
            "status": "insufficient_n",
        }
        if len(exposed) >= min_group_size and len(unexposed) >= min_group_size:
            result = stats.mannwhitneyu(exposed, unexposed, alternative="two-sided")
            u_stat = float(result.statistic)
            denominator = float(len(exposed) * len(unexposed))
            ci_low, ci_high = bootstrap_median_diff_ci(
                exposed,
                unexposed,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed + len(rows),
                alpha=ci_alpha,
            )
            row.update(
                {
                    "median_diff_exposed_minus_unexposed": float(np.median(exposed) - np.median(unexposed)),
                    "median_diff_ci_low": ci_low,
                    "median_diff_ci_high": ci_high,
                    "mannwhitney_u": u_stat,
                    "p_value": float(result.pvalue),
                    "cliffs_delta": float((2.0 * u_stat / denominator) - 1.0),
                    "status": "tested",
                }
            )
            valid_indices.append(len(rows))
            p_values.append(float(result.pvalue))
        rows.append(row)

    q_values = fdr_by(p_values)
    for idx, q_value in zip(valid_indices, q_values):
        rows[idx]["q_value_by_all_tests"] = q_value
        rows[idx]["significant_q05"] = int(q_value <= 0.05)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmaps(rows: list[dict[str, object]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    row_lookup = {
        (row["tcell_group"], row["apc_type"], row["mhc_gene"], int(row["graph_label"])): row
        for row in rows
        if row.get("status") == "tested"
    }
    panels = [
        ("CD8_all", ("Mal", "CAF", "Endo."), CLASS_I_MHC),
        ("CD4_Th1", ("B.cell", "Macrophage"), CLASS_II_MHC),
        ("CD4_Naive", ("B.cell", "Macrophage"), CLASS_II_MHC),
        ("CD4_all", ("B.cell", "Macrophage"), CLASS_II_MHC),
    ]
    for tcell_group, apcs, genes in panels:
        if not any(key[0] == tcell_group for key in row_lookup):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(max(5, 0.75 * len(genes)), max(2.8, 0.65 * len(apcs))), sharey=True)
        vmax = 0.0
        matrices = []
        for label in (0, 1):
            matrix = np.zeros((len(apcs), len(genes)), dtype=float)
            for i, apc in enumerate(apcs):
                for j, gene in enumerate(genes):
                    row = row_lookup.get((tcell_group, apc, gene, label))
                    if row is None or not np.isfinite(float(row["q_value_by_all_tests"])):
                        continue
                    q = max(float(row["q_value_by_all_tests"]), 1e-300)
                    delta = float(row["cliffs_delta"])
                    value = -math.log10(q) * (1 if delta >= 0 else -1)
                    if int(row["significant_q05"]) == 0:
                        value = 0.0
                    matrix[i, j] = value
            matrices.append(matrix)
            vmax = max(vmax, float(np.max(np.abs(matrix))) if matrix.size else 0.0)
        vmax = max(vmax, 1.0)
        for ax, label, matrix in zip(np.atleast_1d(axes), (0, 1), matrices):
            im = ax.imshow(matrix, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title(f"label {label}")
            ax.set_xticks(np.arange(len(genes)), genes, rotation=45, ha="right")
            ax.set_yticks(np.arange(len(apcs)), apcs)
            for i in range(len(apcs)):
                for j in range(len(genes)):
                    value = matrix[i, j]
                    if value:
                        ax.text(j, i, f"{abs(value):.1f}", ha="center", va="center", fontsize=7)
        fig.suptitle(f"{tcell_group}: signed -log10(BY q), exposed vs unexposed CPS")
        fig.colorbar(im, ax=np.atleast_1d(axes).ravel().tolist(), shrink=0.75)
        png = output_dir / f"{tcell_group}_mhc_cps_heatmap.png"
        svg = output_dir / f"{tcell_group}_mhc_cps_heatmap.svg"
        fig.savefig(png, dpi=240, bbox_inches="tight")
        fig.savefig(svg, bbox_inches="tight")
        plt.close(fig)
        written.extend([png, svg])
    return written


def write_manifest(path: Path, artifacts: list[Path]) -> None:
    rows = []
    for artifact in sorted(artifacts):
        if not artifact.exists():
            continue
        rows.append(
            {
                "path": str(artifact),
                "relative_name": artifact.name,
                "size_bytes": artifact.stat().st_size,
                "sha256": sha256_file(artifact),
            }
        )
    write_csv(path, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPH_ROOT)
    parser.add_argument("--scores-npz", type=Path, default=DEFAULT_SCORES_NPZ)
    parser.add_argument("--score-key", default="significance")
    parser.add_argument("--h5ad", action="append", default=None)
    parser.add_argument("--cell-type-key", default="predicted_cell_type")
    parser.add_argument("--marker-data-key", default="non_normalized")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--neighborhood-hop", type=int, default=3)
    parser.add_argument("--expression-threshold", type=float, default=0.0)
    parser.add_argument("--min-group-size", type=int, default=10)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260516)
    parser.add_argument("--ci-alpha", type=float, default=0.05)
    parser.add_argument("--max-centers-per-graph", type=int, default=0)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-summary-csv", type=Path)
    parser.add_argument("--write-tests-csv", type=Path)
    parser.add_argument("--write-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    graph_paths = sorted(Path(args.graphs_dir).glob("run_*_fov_*.h5py"))
    h5ad_args = args.h5ad or [f"5612={DEFAULT_H5AD_5612}", f"5619={DEFAULT_H5AD_5619}"]
    h5ads = [parse_h5ad_arg(raw) for raw in h5ad_args]
    print(f"Graphs: {len(graph_paths)} under {args.graphs_dir}")
    print(f"Scores: {args.scores_npz}")
    print(f"Output root: {args.output_root}")
    if args.dry_run:
        for run_id, path in h5ads:
            print(f"h5ad run_override={run_id}: {path}")
        return 0
    if not graph_paths:
        raise SystemExit(f"No graph files found under {args.graphs_dir}")
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing output root: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    cell_type_map, h5ad_counts = load_cell_type_map(h5ads, args.cell_type_key)
    scores, score_meta = load_cell_scores(args.scores_npz, args.score_key)
    cd4_medians, cd4_counts = collect_cd4_marker_values(graph_paths, args.marker_data_key, cell_type_map, scores)
    events, event_counts = build_events(
        graph_paths=graph_paths,
        marker_data_key=args.marker_data_key,
        cell_type_map=cell_type_map,
        scores=scores,
        cd4_medians=cd4_medians,
        neighborhood_hop=args.neighborhood_hop,
        expression_threshold=args.expression_threshold,
        max_centers_per_graph=args.max_centers_per_graph,
    )
    test_rows = summarize_tests(
        events=events,
        min_group_size=args.min_group_size,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        ci_alpha=args.ci_alpha,
    )

    subtype_counts = Counter(row["tcell_group"] for row in events)
    summary = {
        "graphs": len(graph_paths),
        "h5ad_cell_type_counts": dict(h5ad_counts),
        "score_meta": score_meta,
        "cd4_scored_cells": int(cd4_counts["CD4_scored"]),
        "cd4_subtype_medians": cd4_medians,
        "event_counts": dict(event_counts),
        "tcell_group_event_counts": dict(subtype_counts),
        "tested_comparisons": int(sum(1 for row in test_rows if row["status"] == "tested")),
        "significant_q05": int(sum(int(row["significant_q05"]) for row in test_rows)),
        "parameters": {
            "marker_data_key": args.marker_data_key,
            "neighborhood_hop": args.neighborhood_hop,
            "expression_threshold": args.expression_threshold,
            "min_group_size": args.min_group_size,
            "n_bootstrap": args.n_bootstrap,
            "ci_alpha": args.ci_alpha,
            "score_aggregation": "mean_per_physical_cell",
            "fdr_family": "all tested T-cell/APC/MHC/label comparisons in this run",
            "test": "two-sided Mann-Whitney U; Cliff's delta from U statistic; bootstrap median-difference CI",
        },
    }

    summary_path = args.output_root / "tcell_activation_summary.json"
    tests_path = args.output_root / "tcell_activation_tests.csv"
    events_path = args.output_root / "tcell_activation_events.csv"
    subtype_path = args.output_root / "tcell_group_event_counts.csv"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    write_csv(tests_path, test_rows)
    write_csv(events_path, events)
    write_csv(subtype_path, [{"tcell_group": key, "event_rows": value} for key, value in sorted(subtype_counts.items())])
    figure_paths = plot_heatmaps(test_rows, args.output_root / "figures")

    if args.write_summary_csv:
        write_csv(
            args.write_summary_csv,
            [
                {
                    "dataset": "cosmx",
                    "analysis": "tcell_activation_model_faithful_cps",
                    "graphs": len(graph_paths),
                    "score_rows": score_meta["rows"],
                    "unique_scored_cells": score_meta["unique_cells"],
                    "tcell_centers_processed": event_counts["tcell_centers_processed"],
                    "event_rows": len(events),
                    "tested_comparisons": summary["tested_comparisons"],
                    "significant_q05": summary["significant_q05"],
                    "output_root": str(args.output_root),
                }
            ],
        )
    if args.write_tests_csv:
        write_csv(args.write_tests_csv, test_rows)
    artifacts = [summary_path, tests_path, events_path, subtype_path, *figure_paths]
    if args.write_manifest:
        write_manifest(args.write_manifest, artifacts)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("T-cell activation recovery complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
