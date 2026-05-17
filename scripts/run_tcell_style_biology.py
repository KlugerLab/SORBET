#!/usr/bin/env python3
"""Run dataset-aware T-cell/CPS association analyses for IMC and CODEX.

This is intentionally a cautious companion to the CosMx T-cell recovery script.
The three datasets do not share the same marker panel or cell-type annotation
format, so the analysis uses dataset-specific cell annotations and marker
proxies while keeping the statistical contract consistent:

* aggregate model-faithful CPS/IDWS scores per physical cell;
* identify scored T cells from available annotations;
* test whether T cells near marker-positive APC/tumor compartments have shifted
  CPS distributions;
* report BY-adjusted p-values, Cliff's delta, and bootstrap median-difference
  intervals.

The result is an association screen, not proof of T-cell activation.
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
from typing import Callable

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_REGENERATED_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_CPS_ROOT = DEFAULT_STAGE_ROOT / "downstream_runs/model_faithful_cps_by_dataset_20260516_001"
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE_ROOT / "downstream_runs/tcell_style_biology_imc_codex_20260517_002"
DEFAULT_IMC_METADATA = Path("data/IMC/373Cohort1_IMCPanel1_all_data-AllCutpoints.txt")
DEFAULT_CODEX_METADATA = Path("/banach1/joe/projects/SORBET/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv")


@dataclass(frozen=True)
class GraphData:
    dataset: str
    graph_id: str
    label: int
    vertices: np.ndarray
    adjacency: dict[int, set[int]]
    markers: list[str]
    data: np.ndarray
    marker_index: dict[str, int]
    vertex_index: dict[int, int]


@dataclass(frozen=True)
class CellAnnotation:
    cell_type: str
    context_name: str = ""
    context_number: str = ""


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    graphs_dir: Path
    scores_npz: Path
    marker_data_key: str
    marker_aliases: dict[str, str]
    exposure_quantile: float | None
    graph_glob: str = "*.h5py"


def decode_values(values: np.ndarray) -> list[str]:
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


def parse_score_graph_id(raw: object) -> str | None:
    match = re.fullmatch(r"(?P<graph>.+)_sg_\d+", str(raw))
    if not match:
        return None
    return match.group("graph")


def load_cell_scores(scores_npz: Path, score_key: str) -> tuple[dict[tuple[str, int], float], dict[str, object]]:
    data = np.load(scores_npz, allow_pickle=True)
    required = {score_key, "subgraphs", "vertices"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{scores_npz} missing required keys: {sorted(missing)}")
    accum: dict[tuple[str, int], list[float]] = defaultdict(list)
    labels_by_cell: dict[tuple[str, int], set[int]] = defaultdict(set)
    malformed = 0
    for subgraph, vertex, score in zip(data["subgraphs"], data["vertices"], data[score_key]):
        graph_id = parse_score_graph_id(subgraph)
        if graph_id is None:
            malformed += 1
            continue
        accum[(graph_id, int(vertex))].append(float(score))
    if "labels" in data.files:
        for subgraph, vertex, label in zip(data["subgraphs"], data["vertices"], data["labels"]):
            graph_id = parse_score_graph_id(subgraph)
            if graph_id is None:
                continue
            labels_by_cell[(graph_id, int(vertex))].add(int(label))
    counts = [len(values) for values in accum.values()]
    scores = {key: float(np.mean(values)) for key, values in accum.items()}
    return scores, {
        "rows": int(len(data[score_key])),
        "unique_cells": int(len(scores)),
        "malformed_subgraph_ids": int(malformed),
        "mean_instances_per_cell": float(np.mean(counts)) if counts else math.nan,
        "max_instances_per_cell": int(max(counts)) if counts else 0,
        "cells_with_conflicting_labels": int(sum(1 for labels in labels_by_cell.values() if len(labels) > 1)),
    }


def load_graph(path: Path, dataset: str, marker_data_key: str) -> GraphData:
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
    return GraphData(
        dataset=dataset,
        graph_id=path.stem,
        label=label,
        vertices=vertices,
        adjacency=adjacency,
        markers=markers,
        data=data,
        marker_index={marker: idx for idx, marker in enumerate(markers)},
        vertex_index={int(vertex): idx for idx, vertex in enumerate(vertices)},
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


def imc_tcell_groups(annotation: CellAnnotation) -> list[str]:
    if annotation.cell_type == "CD8+":
        return ["CD8_all"]
    if annotation.cell_type == "CD4+":
        return ["CD4_all"]
    return []


def imc_apc_group(annotation: CellAnnotation) -> str | None:
    if annotation.cell_type == "CK+":
        return "CK_tumor"
    if annotation.cell_type == "CD68":
        return "Macrophage_CD68"
    return None


def codex_tcell_groups(annotation: CellAnnotation) -> list[str]:
    cell_type = annotation.cell_type
    groups: list[str] = []
    if "CD8+ T cells" in cell_type:
        groups.append("CD8_all")
    if "CD4+ T cells" in cell_type:
        groups.append("CD4_all")
    if "Tregs" in cell_type:
        groups.append("Treg")
        groups.append("CD4_all")
    if cell_type == "CD3+ T cells":
        groups.append("T_cell_other")
    return groups


def codex_apc_group(annotation: CellAnnotation) -> str | None:
    cell_type = annotation.cell_type
    if cell_type == "tumor cells":
        return "Tumor"
    if "macrophage" in cell_type.lower():
        return "Macrophage"
    if cell_type == "B cells":
        return "B_cell"
    if "DCs" in cell_type:
        return "DC"
    if cell_type == "stroma":
        return "Stroma"
    if cell_type == "vasculature":
        return "Vasculature"
    return None


def load_imc_annotations(path: Path, graph_ids: set[str]) -> tuple[dict[tuple[str, int], CellAnnotation], Counter[str], dict[str, object]]:
    cols = ["sname", "CellId", "cell_type", "mult", "class"]
    frame = pd.read_csv(path, sep="\t", usecols=cols)
    frame = frame[frame["sname"].isin(graph_ids)].copy()
    annotations: dict[tuple[str, int], CellAnnotation] = {}
    for row in frame.itertuples(index=False):
        annotations[(str(row.sname), int(row.CellId))] = CellAnnotation(cell_type=str(row.cell_type))
    counts = Counter(str(value) for value in frame["cell_type"])
    meta = {
        "metadata_rows": int(len(frame)),
        "metadata_graphs": int(frame["sname"].nunique()),
        "metadata_source": str(path),
        "cell_type_column": "cell_type",
        "coverage_note": "IMC annotation file contains typed CK+/CD68/CD8+/CD4+ subset, not all graph vertices.",
    }
    return annotations, counts, meta


def load_codex_annotations(path: Path, graph_id_by_patient: dict[int, str]) -> tuple[dict[tuple[str, int], CellAnnotation], Counter[str], dict[str, object]]:
    cols = ["patients", "CellID", "ClusterName", "neighborhood name", "neighborhood number final"]
    frame = pd.read_csv(path, usecols=cols)
    frame = frame[frame["patients"].isin(graph_id_by_patient)].copy()
    annotations: dict[tuple[str, int], CellAnnotation] = {}
    for row in frame.to_dict("records"):
        graph_id = graph_id_by_patient[int(row["patients"])]
        context_number = row["neighborhood number final"]
        annotations[(graph_id, int(row["CellID"]))] = CellAnnotation(
            cell_type=str(row["ClusterName"]),
            context_name=str(row["neighborhood name"]),
            context_number="" if pd.isna(context_number) else str(int(context_number)),
        )
    counts = Counter(str(value) for value in frame["ClusterName"])
    neighborhood_counts = Counter(str(value) for value in frame["neighborhood name"])
    meta = {
        "metadata_rows": int(len(frame)),
        "metadata_graphs": int(frame["patients"].nunique()),
        "metadata_source": str(path),
        "cell_type_column": "ClusterName",
        "context_columns": ["neighborhood name", "neighborhood number final"],
        "coverage_note": "CODEX ClusterName is used as per-cell type; neighborhood name/number are retained as tissue-neighborhood context.",
        "neighborhood_name_counts": dict(neighborhood_counts),
    }
    return annotations, counts, meta


def marker_index_or_fail(markers: dict[str, int], marker_aliases: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    missing: list[str] = []
    for alias, marker in marker_aliases.items():
        if marker not in markers:
            missing.append(f"{alias}={marker}")
        else:
            out[alias] = markers[marker]
    if missing:
        raise ValueError(f"Missing marker aliases: {missing}")
    return out


def build_events(
    dataset: str,
    graph_paths: list[Path],
    marker_data_key: str,
    marker_aliases: dict[str, str],
    annotations: dict[tuple[str, int], CellAnnotation],
    scores: dict[tuple[str, int], float],
    tcell_classifier: Callable[[CellAnnotation], list[str]],
    apc_classifier: Callable[[CellAnnotation], str | None],
    neighborhood_hop: int,
    expression_threshold: float,
    exposure_quantile: float | None,
    max_centers_per_graph: int,
) -> tuple[list[dict[str, object]], Counter[str]]:
    events: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for path in graph_paths:
        graph = load_graph(path, dataset=dataset, marker_data_key=marker_data_key)
        marker_indices = marker_index_or_fail(graph.marker_index, marker_aliases)
        exposure_thresholds = {
            marker_alias: (
                float(np.nanquantile(graph.data[:, marker_idx], exposure_quantile))
                if exposure_quantile is not None
                else expression_threshold
            )
            for marker_alias, marker_idx in marker_indices.items()
        }
        centers = [
            int(vertex)
            for vertex in graph.vertices
            if (graph.graph_id, int(vertex)) in annotations
            and (graph.graph_id, int(vertex)) in scores
            and tcell_classifier(annotations[(graph.graph_id, int(vertex))])
        ]
        centers = sorted(centers)
        if max_centers_per_graph > 0:
            centers = centers[:max_centers_per_graph]
        counts["graphs_processed"] += 1
        counts["tcell_centers_processed"] += len(centers)
        for center in centers:
            center_annotation = annotations[(graph.graph_id, center)]
            tcell_groups = tcell_classifier(center_annotation)
            neighbors = khop_neighbors(graph.adjacency, center, neighborhood_hop)
            apc_vertices_by_group: dict[str, list[int]] = defaultdict(list)
            for neighbor in neighbors:
                annotation = annotations.get((graph.graph_id, int(neighbor)))
                if annotation is None or int(neighbor) not in graph.vertex_index:
                    continue
                apc_group = apc_classifier(annotation)
                if apc_group is not None:
                    apc_vertices_by_group[apc_group].append(int(neighbor))
            for apc_group, apc_vertices in sorted(apc_vertices_by_group.items()):
                if not apc_vertices:
                    continue
                apc_rows = np.array([graph.vertex_index[vertex] for vertex in apc_vertices], dtype=int)
                for marker_alias, marker_idx in marker_indices.items():
                    marker_threshold = exposure_thresholds[marker_alias]
                    exposed = bool(np.nanmax(graph.data[apc_rows, marker_idx]) > marker_threshold)
                    for tcell_group in tcell_groups:
                        events.append(
                            {
                                "dataset": dataset,
                                "graph_id": graph.graph_id,
                                "graph_label": graph.label,
                                "center_vertex": center,
                                "center_cell_type": center_annotation.cell_type,
                                "center_context_name": center_annotation.context_name,
                                "center_context_number": center_annotation.context_number,
                                "tcell_group": tcell_group,
                                "apc_type": apc_group,
                                "marker": marker_alias,
                                "exposed": int(exposed),
                                "exposure_threshold": marker_threshold,
                                "cps": scores[(graph.graph_id, center)],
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


def summarize_tests(events: list[dict[str, object]], min_group_size: int, n_bootstrap: int, bootstrap_seed: int, ci_alpha: float) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, int], dict[int, list[float]]] = defaultdict(lambda: {0: [], 1: []})
    for row in events:
        key = (
            str(row["dataset"]),
            str(row["tcell_group"]),
            str(row["apc_type"]),
            str(row["marker"]),
            int(row["graph_label"]),
        )
        grouped[key][int(row["exposed"])].append(float(row["cps"]))

    rows: list[dict[str, object]] = []
    p_values: list[float] = []
    valid_indices: list[int] = []
    for key, values in sorted(grouped.items()):
        dataset, tcell_group, apc_type, marker, graph_label = key
        exposed = np.asarray(values[1], dtype=float)
        unexposed = np.asarray(values[0], dtype=float)
        row: dict[str, object] = {
            "dataset": dataset,
            "tcell_group": tcell_group,
            "apc_type": apc_type,
            "marker": marker,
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
            denom = float(len(exposed) * len(unexposed))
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
                    "cliffs_delta": float((2.0 * u_stat / denom) - 1.0),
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
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
    else:
        fieldnames = ["empty"]
        rows = [{"empty": ""}]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmaps(dataset: str, rows: list[dict[str, object]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    dataset_rows = [row for row in rows if row.get("dataset") == dataset and row.get("status") == "tested"]
    if not dataset_rows:
        return written
    row_lookup = {
        (row["tcell_group"], row["apc_type"], row["marker"], int(row["graph_label"])): row
        for row in dataset_rows
    }
    tcell_groups = sorted({str(row["tcell_group"]) for row in dataset_rows})
    apcs = sorted({str(row["apc_type"]) for row in dataset_rows})
    markers = sorted({str(row["marker"]) for row in dataset_rows})
    for tcell_group in tcell_groups:
        if not any(key[0] == tcell_group for key in row_lookup):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(max(5.5, 0.78 * len(markers)), max(3.2, 0.52 * len(apcs))), sharey=True)
        vmax = 0.0
        matrices: list[np.ndarray] = []
        for label in (0, 1):
            matrix = np.zeros((len(apcs), len(markers)), dtype=float)
            for i, apc in enumerate(apcs):
                for j, marker in enumerate(markers):
                    row = row_lookup.get((tcell_group, apc, marker, label))
                    if row is None or not np.isfinite(float(row["q_value_by_all_tests"])):
                        continue
                    if int(row["significant_q05"]) == 0:
                        continue
                    q = max(float(row["q_value_by_all_tests"]), 1e-300)
                    delta = float(row["cliffs_delta"])
                    matrix[i, j] = -math.log10(q) * (1 if delta >= 0 else -1)
            matrices.append(matrix)
            vmax = max(vmax, float(np.max(np.abs(matrix))) if matrix.size else 0.0)
        vmax = max(vmax, 1.0)
        for ax, label, matrix in zip(np.atleast_1d(axes), (0, 1), matrices):
            im = ax.imshow(matrix, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title(f"{dataset.upper()} label {label}")
            ax.set_xticks(np.arange(len(markers)), markers, rotation=45, ha="right")
            ax.set_yticks(np.arange(len(apcs)), apcs)
            for i in range(len(apcs)):
                for j in range(len(markers)):
                    value = matrix[i, j]
                    if value:
                        ax.text(j, i, f"{abs(value):.1f}", ha="center", va="center", fontsize=7)
        fig.suptitle(f"{dataset.upper()} {tcell_group}: signed -log10(BY q), exposed vs unexposed CPS")
        fig.colorbar(im, ax=np.atleast_1d(axes).ravel().tolist(), shrink=0.75)
        png = output_dir / f"{dataset}_{tcell_group}_tcell_style_heatmap.png"
        svg = output_dir / f"{dataset}_{tcell_group}_tcell_style_heatmap.svg"
        fig.savefig(png, dpi=240, bbox_inches="tight")
        fig.savefig(svg, bbox_inches="tight")
        plt.close(fig)
        written.extend([png, svg])
    return written


def write_manifest(path: Path, artifacts: list[Path]) -> None:
    rows = []
    for artifact in sorted(artifacts):
        if artifact.exists():
            rows.append(
                {
                    "path": str(artifact),
                    "relative_name": artifact.name,
                    "size_bytes": artifact.stat().st_size,
                    "sha256": sha256_file(artifact),
                }
            )
    write_csv(path, rows)


def graph_id_by_codex_patient(graph_paths: list[Path]) -> dict[int, str]:
    out: dict[int, str] = {}
    for path in graph_paths:
        match = re.fullmatch(r"patient_(\d+)_label_[01]", path.stem)
        if match:
            out[int(match.group(1))] = path.stem
    return out


def specs_from_args(args: argparse.Namespace) -> dict[str, DatasetSpec]:
    return {
        "imc": DatasetSpec(
            name="imc",
            graphs_dir=args.regenerated_root / "IMC/graphs",
            scores_npz=args.cps_root / "imc/attribution_weighted_idws_scores.npz",
            marker_data_key=args.imc_marker_data_key,
            marker_aliases={
                "B2M": "Cell_169Tm_B2M",
                "PDL1": "Cell_150Nd_PDL1",
                "PDL2": "Cell_172Yb_PDL2",
                "IDO1": "Cell_171Yb_IDO1",
                "VISTA": "Cell_165Ho_VISTA",
                "B7H3": "Cell_152Sm_B7H3",
                "B7H4": "Cell_158Gd_B7H4",
            },
            exposure_quantile=args.imc_exposure_quantile,
        ),
        "codex": DatasetSpec(
            name="codex",
            graphs_dir=args.regenerated_root / "CODEX/graphs",
            scores_npz=args.cps_root / "codex/attribution_weighted_idws_scores.npz",
            marker_data_key=args.codex_marker_data_key,
            marker_aliases={
                "HLA-DR": "HLA-DR",
                "PD-L1": "PD-L1",
                "IDO-1": "IDO-1",
                "VISTA": "VISTA",
                "ICOS": "ICOS",
            },
            exposure_quantile=args.codex_exposure_quantile,
        ),
    }


def run_dataset(
    spec: DatasetSpec,
    args: argparse.Namespace,
    annotations: dict[tuple[str, int], CellAnnotation],
    annotation_counts: Counter[str],
    annotation_meta: dict[str, object],
) -> tuple[dict[str, object], list[dict[str, object]], list[Path]]:
    graph_paths = sorted(spec.graphs_dir.glob(spec.graph_glob))
    if not graph_paths:
        raise FileNotFoundError(f"No graph files found for {spec.name}: {spec.graphs_dir}")
    scores, score_meta = load_cell_scores(spec.scores_npz, args.score_key)
    tcell_classifier = imc_tcell_groups if spec.name == "imc" else codex_tcell_groups
    apc_classifier = imc_apc_group if spec.name == "imc" else codex_apc_group
    events, event_counts = build_events(
        dataset=spec.name,
        graph_paths=graph_paths,
        marker_data_key=spec.marker_data_key,
        marker_aliases=spec.marker_aliases,
        annotations=annotations,
        scores=scores,
        tcell_classifier=tcell_classifier,
        apc_classifier=apc_classifier,
        neighborhood_hop=args.neighborhood_hop,
        expression_threshold=args.expression_threshold,
        exposure_quantile=spec.exposure_quantile,
        max_centers_per_graph=args.max_centers_per_graph,
    )
    tests = summarize_tests(
        events=events,
        min_group_size=args.min_group_size,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        ci_alpha=args.ci_alpha,
    )
    dataset_root = args.output_root / spec.name
    dataset_root.mkdir(parents=True, exist_ok=True)
    events_path = dataset_root / "tcell_style_events.csv"
    tests_path = dataset_root / "tcell_style_tests.csv"
    summary_path = dataset_root / "tcell_style_summary.json"
    write_csv(events_path, events)
    write_csv(tests_path, tests)
    figure_paths = plot_heatmaps(spec.name, tests, dataset_root / "figures")
    scored_annotation_keys = set(annotations).intersection(scores)
    tcell_event_counts = Counter(str(row["tcell_group"]) for row in events)
    apc_event_counts = Counter(str(row["apc_type"]) for row in events)
    summary = {
        "dataset": spec.name,
        "graphs": len(graph_paths),
        "graph_root": str(spec.graphs_dir),
        "scores_npz": str(spec.scores_npz),
        "marker_data_key": spec.marker_data_key,
        "marker_aliases": spec.marker_aliases,
        "score_meta": score_meta,
        "annotations": annotation_meta,
        "annotation_cell_type_counts": dict(annotation_counts),
        "scored_annotated_cells": int(len(scored_annotation_keys)),
        "event_counts": dict(event_counts),
        "tcell_group_event_counts": dict(tcell_event_counts),
        "apc_event_counts": dict(apc_event_counts),
        "tested_comparisons": int(sum(1 for row in tests if row["status"] == "tested")),
        "significant_q05": int(sum(int(row["significant_q05"]) for row in tests)),
        "parameters": {
            "neighborhood_hop": args.neighborhood_hop,
            "expression_threshold": args.expression_threshold,
            "exposure_quantile": spec.exposure_quantile,
            "min_group_size": args.min_group_size,
            "n_bootstrap": args.n_bootstrap,
            "ci_alpha": args.ci_alpha,
            "score_aggregation": "mean_per_physical_cell",
            "test": "two-sided Mann-Whitney U; Cliff's delta from U statistic; bootstrap median-difference CI",
            "fdr_family": "all tested T-cell/APC/marker/label comparisons within each dataset",
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    artifacts = [events_path, tests_path, summary_path, *figure_paths]
    write_manifest(dataset_root / "artifact_manifest.csv", artifacts)
    artifacts.append(dataset_root / "artifact_manifest.csv")
    return summary, tests, artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["imc", "codex"], default=["imc", "codex"])
    parser.add_argument("--regenerated-root", type=Path, default=DEFAULT_REGENERATED_ROOT)
    parser.add_argument("--cps-root", type=Path, default=DEFAULT_CPS_ROOT)
    parser.add_argument("--imc-metadata", type=Path, default=DEFAULT_IMC_METADATA)
    parser.add_argument("--codex-metadata", type=Path, default=DEFAULT_CODEX_METADATA)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--score-key", default="significance")
    parser.add_argument("--imc-marker-data-key", default="non_normalized")
    parser.add_argument("--codex-marker-data-key", default="non_normalized")
    parser.add_argument("--neighborhood-hop", type=int, default=3)
    parser.add_argument("--expression-threshold", type=float, default=0.0)
    parser.add_argument(
        "--imc-exposure-quantile",
        type=float,
        default=0.75,
        help="Use graph-wise marker quantiles for IMC marker-high exposure calls.",
    )
    parser.add_argument(
        "--codex-exposure-quantile",
        type=float,
        help="Use graph-wise marker quantiles for CODEX marker-high exposure calls; default keeps zero-threshold calls.",
    )
    parser.add_argument("--min-group-size", type=int, default=10)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260517)
    parser.add_argument("--ci-alpha", type=float, default=0.05)
    parser.add_argument("--max-centers-per-graph", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--write-summary-csv", type=Path)
    parser.add_argument("--write-tests-csv", type=Path)
    parser.add_argument("--write-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    specs = specs_from_args(args)
    print(f"Output root: {args.output_root}")
    for dataset in args.datasets:
        spec = specs[dataset]
        exposure_mode = (
            f"graph-wise q={spec.exposure_quantile}"
            if spec.exposure_quantile is not None
            else f"threshold>{args.expression_threshold}"
        )
        print(
            f"{dataset}: graphs={spec.graphs_dir} scores={spec.scores_npz} "
            f"marker_key={spec.marker_data_key} exposure={exposure_mode}"
        )
    if args.dry_run:
        print(f"IMC metadata: {args.imc_metadata}")
        print(f"CODEX metadata: {args.codex_metadata}")
        return 0
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing output root: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    all_summaries: list[dict[str, object]] = []
    all_tests: list[dict[str, object]] = []
    all_artifacts: list[Path] = []
    for dataset in args.datasets:
        spec = specs[dataset]
        graph_paths = sorted(spec.graphs_dir.glob(spec.graph_glob))
        graph_ids = {path.stem for path in graph_paths}
        if dataset == "imc":
            annotations, annotation_counts, annotation_meta = load_imc_annotations(args.imc_metadata, graph_ids)
        else:
            annotations, annotation_counts, annotation_meta = load_codex_annotations(
                args.codex_metadata,
                graph_id_by_codex_patient(graph_paths),
            )
        summary, tests, artifacts = run_dataset(
            spec=spec,
            args=args,
            annotations=annotations,
            annotation_counts=annotation_counts,
            annotation_meta=annotation_meta,
        )
        all_summaries.append(summary)
        all_tests.extend(tests)
        all_artifacts.extend(artifacts)

    summary_rows = [
        {
            "dataset": summary["dataset"],
            "graphs": summary["graphs"],
            "score_rows": summary["score_meta"]["rows"],
            "unique_scored_cells": summary["score_meta"]["unique_cells"],
            "scored_annotated_cells": summary["scored_annotated_cells"],
            "tcell_centers_processed": summary["event_counts"].get("tcell_centers_processed", 0),
            "event_rows": summary["event_counts"].get("events", 0),
            "tested_comparisons": summary["tested_comparisons"],
            "significant_q05": summary["significant_q05"],
            "output_root": str(args.output_root / str(summary["dataset"])),
        }
        for summary in all_summaries
    ]
    combined_summary_path = args.output_root / "tcell_style_summary.csv"
    combined_tests_path = args.output_root / "tcell_style_tests.csv"
    combined_manifest_path = args.output_root / "artifact_manifest.csv"
    write_csv(combined_summary_path, summary_rows)
    write_csv(combined_tests_path, all_tests)
    all_artifacts.extend([combined_summary_path, combined_tests_path])
    write_manifest(combined_manifest_path, all_artifacts)
    all_artifacts.append(combined_manifest_path)
    if args.write_summary_csv:
        write_csv(args.write_summary_csv, summary_rows)
    if args.write_tests_csv:
        write_csv(args.write_tests_csv, all_tests)
    if args.write_manifest:
        write_manifest(args.write_manifest, all_artifacts)
    print(json.dumps(all_summaries, indent=2, sort_keys=True))
    print("T-cell-style biology association run complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
