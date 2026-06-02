#!/usr/bin/env python3
"""Assemble manuscript-faithful SORBET figures from regenerated outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_LAYOUT_SPEC = ROOT / "docs/external_top_models_repro/manifests/faithful_figure_layout_spec_20260521.csv"
FIGURE_PACKET = STAGE_ROOT / "paper_figures/promoted_uncertainty_heuristic_20260525T_policyclean_001"
TCN_ROOT = STAGE_ROOT / "downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001"
TCELL_PANEL = STAGE_ROOT / "paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png"
TCELL_COSMX_ROOT = STAGE_ROOT / "downstream_runs/tcell_activation_model_faithful_cps_20260516_001"
CPS_ROOT = STAGE_ROOT / "downstream_runs/model_faithful_cps_by_dataset_20260516_001"
COSMX_POLYGONS = STAGE_ROOT / "explainability_locations/cosmx_combined_polygons.p"
COSMX_RAW_ROOT = Path("/banach1/shay/spatial omics/data/ST")
SPARSE_CCA_ROOT = STAGE_ROOT / "downstream_runs/sparse_cca_marker_prioritization_current"
SCHEMATIC_DIR = ROOT / "assets/faithful_schematics"
PCA_PROPENSITY_CACHE = ROOT / "assets/explainability_cache/cosmx_pca_propensity.npz"
OTHER_DATASET_ROOT = STAGE_ROOT / "other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001"
BASELINE_ROOT = STAGE_ROOT / "baseline_runs/submission_baselines_same_splits_20260429_001"
SORBET_COSMX_PERF_ROOT = ROOT / "outputs/model_search_10x5_docker"

DOUBLE_COL_IN = 183 / 25.4
MAX_HEIGHT_IN = 170 / 25.4
DPI = 300

BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
PINK = "#E7298A"
VERMILION = "#D55E00"
GRAY = "#777777"
DARK = "#222222"
LIGHT = "#f2f2f2"
CPS_CMAP = LinearSegmentedColormap.from_list("sorbet_cps", ["#1A99D5", "#DCDCDC", "#EE2B5E"])
CPS_NORM = Normalize(vmin=-1, vmax=1)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_float(value: object, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pretty_dataset(value: str) -> str:
    return {"cosmx": "CosMx", "imc": "IMC", "codex": "CODEX"}.get(value, value)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6.2,
            "axes.labelsize": 6.2,
            "axes.titlesize": 7,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )


def promoted_sorbet_label() -> str:
    return "SORBET"


def get_cosmx_promoted_auc() -> float:
    rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/final_summary.csv")
    for row in rows:
        if row["family"] == "uncertainty_heuristic":
            return parse_float(row["test_graph_auc_mean"])
    return math.nan


def get_cosmx_promoted_pr() -> float:
    rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv")
    for row in rows:
        if row["dataset"] == "cosmx" and row["method"] == "SORBET uncertainty" and row["threshold_strategy"] == "fixed_0.5":
            return parse_float(row.get("mean_graph_pr_auc"))
    return math.nan


def same_split_metric_rows(metric: str = "auroc") -> list[dict[str, object]]:
    other_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/other_datasets_summary.csv")
    baseline_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv")
    rows: list[dict[str, object]] = [
        {
            "dataset": "cosmx",
            "method": promoted_sorbet_label(),
            "auroc": get_cosmx_promoted_auc(),
            "pr": get_cosmx_promoted_pr(),
        }
    ]
    for row in other_rows:
        rows.append(
            {
                "dataset": row["dataset"],
                "method": promoted_sorbet_label(),
                "auroc": parse_float(row["mean_graph_auroc"]),
                "pr": parse_float(row["mean_graph_pr_auc"]),
            }
        )
    for row in baseline_rows:
        rows.append(
            {
                "dataset": row["dataset"],
                "method": row["method"],
                "auroc": parse_float(row["mean_graph_auroc"]),
                "pr": parse_float(row["mean_graph_pr_auc"]),
            }
        )
    return rows


def grouped_metric_bars(ax: plt.Axes, rows: list[dict[str, object]], datasets: list[str], methods: list[str], metric: str, title: str) -> None:
    colors = {
        promoted_sorbet_label(): BLUE,
        "Augur": GREEN,
        "CITRUS": ORANGE,
        "Space-GM": PURPLE,
        "CytoCommunity": SKY,
    }
    x = np.arange(len(datasets))
    width = min(0.18, 0.75 / max(1, len(methods)))
    for idx, method in enumerate(methods):
        vals = [
            next((float(row[metric]) for row in rows if row["dataset"] == dataset and row["method"] == method), math.nan)
            for dataset in datasets
        ]
        ax.bar(
            x + (idx - (len(methods) - 1) / 2) * width,
            vals,
            width=width,
            color=colors.get(method, GRAY),
            edgecolor=DARK,
            linewidth=0.4,
            label=method,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_dataset(dataset) for dataset in datasets])
    ax.set_ylim(0.45, 0.9)
    ax.set_ylabel(metric.upper().replace("AUROC", "AUROC"))
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=DARK,
    )


def save_figure(fig: plt.Figure, output_base: Path) -> tuple[Path, Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    png = Path(f"{output_base}.png")
    pdf = Path(f"{output_base}.pdf")
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png, pdf


def crop_white_border(image: Image.Image, margin: int = 12) -> Image.Image:
    arr = np.asarray(image.convert("RGB"))
    non_white = np.any(arr < 248, axis=2)
    if not non_white.any():
        return image
    ys, xs = np.where(non_white)
    left = max(int(xs.min()) - margin, 0)
    right = min(int(xs.max()) + margin, image.width)
    upper = max(int(ys.min()) - margin, 0)
    lower = min(int(ys.max()) + margin, image.height)
    return image.crop((left, upper, right, lower))


def load_image(path: Path, max_side: int = 1800, trim: bool = True) -> np.ndarray | None:
    if not path.is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        image = image.convert("RGB")
        if trim:
            image = crop_white_border(image)
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(image)


def show_image(ax: plt.Axes, path: Path, title: str, max_side: int = 1800) -> bool:
    arr = load_image(path, max_side=max_side)
    ax.set_title(title, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if arr is None:
        ax.text(0.5, 0.5, f"Missing\n{path.name}", ha="center", va="center", color=VERMILION)
        return False
    ax.imshow(arr)
    return True


def parse_cosmx_graph_id(graph_id: str) -> tuple[int, int]:
    match = re.fullmatch(r"run_(\d+)_fov_(\d+)", graph_id)
    if not match:
        raise ValueError(f"Cannot parse CosMx graph id: {graph_id}")
    return int(match.group(1)), int(match.group(2))


def composite_image_path(graph_id: str) -> Path:
    run_id, fov_id = parse_cosmx_graph_id(graph_id)
    if run_id == 5612:
        return COSMX_RAW_ROOT / "Run5612_TMA1/CellComposite" / f"CellComposite_F{fov_id:03d}.jpg"
    if run_id == 5619:
        return COSMX_RAW_ROOT / "Run5619_TMA2/CellComposite" / f"CellComposite_F{fov_id:03d}.jpg"
    raise ValueError(f"Unknown CosMx run id for composite image: {graph_id}")


def load_cosmx_cell_cps() -> tuple[dict[str, dict[int, float]], dict[str, int], dict[str, dict[str, float]]]:
    data = np.load(CPS_ROOT / "cosmx/attribution_weighted_idws_scores.npz", allow_pickle=True)
    required = {"significance", "subgraphs", "vertices", "labels"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"CosMx CPS score file missing required arrays: {sorted(missing)}")
    accum: dict[tuple[str, int], list[float]] = defaultdict(list)
    labels: dict[str, int] = {}
    for score, subgraph, vertex, label in zip(data["significance"], data["subgraphs"], data["vertices"], data["labels"]):
        graph_id = str(subgraph).split("_sg_")[0]
        accum[(graph_id, int(vertex))].append(float(score))
        labels[graph_id] = int(label)
    by_graph: dict[str, dict[int, float]] = defaultdict(dict)
    for (graph_id, vertex), values in accum.items():
        by_graph[graph_id][vertex] = float(np.mean(values))
    summaries: dict[str, dict[str, float]] = {}
    for graph_id, cell_scores in by_graph.items():
        scores = np.asarray(list(cell_scores.values()), dtype=float)
        summaries[graph_id] = {
            "n_cells": float(scores.size),
            "mean_cps": float(scores.mean()),
            "frac_positive_cps": float(np.mean(scores > 0.5)),
            "frac_negative_cps": float(np.mean(scores < -0.5)),
            "frac_uncertain_cps": float(np.mean(np.abs(scores) <= 0.5)),
        }
    return dict(by_graph), labels, summaries


def draw_cps_umap(ax: plt.Axes) -> None:
    coords_path = (
        STAGE_ROOT
        / "explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001"
        / "cosmx/embeddings/cell_niche_embedding_dimred_coords.npz"
    )
    score_path = CPS_ROOT / "cosmx/attribution_weighted_idws_scores.npz"
    coords = np.load(coords_path, allow_pickle=True)["UMAP_10"]
    scores = np.load(score_path, allow_pickle=True)["significance"]
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=scores,
        cmap=CPS_CMAP,
        norm=CPS_NORM,
        s=0.45,
        linewidths=0,
        alpha=0.92,
        rasterized=True,
    )
    ax.set_title("CNE UMAP — CPS (p=3)", pad=2)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_cosmx_polygons() -> dict[str, dict[int, list[tuple[float, float]]]]:
    with COSMX_POLYGONS.open("rb") as handle:
        raw = pickle.load(handle)
    polygons: dict[str, dict[int, list[tuple[float, float]]]] = {}
    for graph_id, cell_map in raw.items():
        polygons[str(graph_id)] = {
            int(cell_id): [(float(x), float(y)) for x, y in points]
            for cell_id, points in cell_map.items()
            if len(points) >= 3
        }
    return polygons


def polygon_bbox(polygons: dict[int, list[tuple[float, float]]], pad: float = 80.0) -> tuple[float, float, float, float]:
    xs = [x for points in polygons.values() for x, _ in points]
    ys = [y for points in polygons.values() for _, y in points]
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


def draw_cps_tissue(
    ax: plt.Axes,
    graph_id: str,
    scores: dict[str, dict[int, float]],
    polygons: dict[str, dict[int, list[tuple[float, float]]]],
    title: str,
) -> None:
    graph_polygons = polygons.get(graph_id, {})
    graph_scores = scores.get(graph_id, {})
    ax.set_title(title, pad=1.5, fontsize=6.2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if not graph_polygons:
        ax.text(0.5, 0.5, f"Missing polygons\n{graph_id}", ha="center", va="center", color=VERMILION)
        return
    polys = []
    colors = []
    for cell_id, points in graph_polygons.items():
        polys.append(points)
        colors.append(CPS_CMAP(CPS_NORM(graph_scores.get(cell_id, 0.0))))
    collection = PolyCollection(polys, facecolors=colors, edgecolors="none", linewidths=0.0, rasterized=True)
    ax.add_collection(collection)
    left, right, bottom, top = polygon_bbox(graph_polygons)
    ax.set_xlim(left, right)
    ax.set_ylim(top, bottom)
    ax.set_aspect("equal")


def draw_composite_tissue(ax: plt.Axes, graph_id: str, polygons: dict[str, dict[int, list[tuple[float, float]]]]) -> None:
    graph_polygons = polygons.get(graph_id, {})
    image_path = composite_image_path(graph_id)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if not graph_polygons or not image_path.is_file():
        ax.text(0.5, 0.5, f"Missing IF\n{graph_id}", ha="center", va="center", color=VERMILION)
        return
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        left, right, bottom, top = polygon_bbox(graph_polygons, pad=120)
        crop = (
            max(0, int(math.floor(left))),
            max(0, int(math.floor(bottom))),
            min(image.width, int(math.ceil(right))),
            min(image.height, int(math.ceil(top))),
        )
        image = image.crop(crop)
        image.thumbnail((1200, 800), Image.Resampling.LANCZOS)
        ax.imshow(np.asarray(image))


def draw_cps_schematic(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Model-faithful CPS scoring", pad=2)
    xs = [0.10, 0.38, 0.66, 0.90]
    labels = [
        "CNEs\nwithin fixed subgraphs",
        "set2set\nprediction",
        "attribute prediction\nback to CNEs",
        "CPS / IDWS\ncell score",
    ]
    colors = [LIGHT, "#fff7e6", "#f8f4fb", "#eef7fb"]
    for idx, (x, label, color) in enumerate(zip(xs, labels, colors)):
        ax.text(
            x,
            0.56,
            label,
            ha="center",
            va="center",
            fontsize=5.7,
            bbox=dict(boxstyle="round,pad=0.24", fc=color, ec=DARK, lw=0.65),
        )
        if idx:
            ax.annotate("", xy=(x - 0.10, 0.56), xytext=(xs[idx - 1] + 0.10, 0.56), arrowprops=dict(arrowstyle="->", lw=0.8, color=DARK))
    ax.scatter([0.06, 0.09, 0.12, 0.15], [0.22, 0.28, 0.20, 0.31], s=12, color=PINK, alpha=0.85)
    ax.scatter([0.78, 0.82, 0.86], [0.24, 0.31, 0.20], s=16, c=[BLUE, "#d9d9d9", PINK], alpha=0.95)
    ax.text(
        0.5,
        0.10,
        "Set2set subgraph scores are attributed back to CNEs;\nCPS is computed from attribution-weighted CNE anchors.",
        ha="center",
        va="center",
        fontsize=5.3,
        color=GRAY,
    )


def draw_tcell_schematic(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("T-cell/MHC test", pad=2)
    ax.scatter([0.17], [0.58], s=380, color="#d9d9d9", edgecolor=DARK, linewidth=0.8)
    ax.scatter([0.17], [0.58], s=115, color=VERMILION)
    ax.text(0.17, 0.24, "T cell\nCPS", ha="center", va="center", fontsize=5.6)
    ax.scatter([0.42], [0.58], s=280, color="#d9d9d9", edgecolor=DARK, linewidth=0.8)
    ax.scatter([0.42], [0.58], s=92, color=ORANGE)
    ax.text(0.42, 0.24, "Adjacent\nAPC", ha="center", va="center", fontsize=5.6)
    ax.annotate("", xy=(0.34, 0.58), xytext=(0.24, 0.58), arrowprops=dict(arrowstyle="<->", lw=0.8, color=DARK))
    ax.text(0.68, 0.65, "marker +", color=GREEN, ha="center", va="center", fontsize=6.2, fontweight="bold")
    ax.text(0.68, 0.45, "marker -", color=VERMILION, ha="center", va="center", fontsize=6.2, fontweight="bold")
    ax.annotate("", xy=(0.82, 0.55), xytext=(0.56, 0.55), arrowprops=dict(arrowstyle="->", lw=0.8, color=DARK))
    ax.text(0.87, 0.55, "Mann-\nWhitney U", ha="center", va="center", fontsize=5.6)


def draw_tcell_heatmap(ax: plt.Axes, rows: list[dict[str, str]], tcell_group: str, apcs: list[str], genes: list[str], title: str) -> None:
    ax.axis("off")
    ax.set_title(title, pad=2)
    lookup = {
        (row["apc_type"], row["mhc_gene"], int(row["graph_label"])): row
        for row in rows
        if row.get("tcell_group") == tcell_group and row.get("status") == "tested"
    }
    matrices = []
    vmax = 1.0
    for label in [0, 1]:
        matrix = np.zeros((len(apcs), len(genes)), dtype=float)
        for i, apc in enumerate(apcs):
            for j, gene in enumerate(genes):
                row = lookup.get((apc, gene, label))
                if not row:
                    continue
                q = parse_float(row.get("q_value_by_all_tests"))
                delta = parse_float(row.get("cliffs_delta"))
                sig = int(float(row.get("significant_q05", "0") or 0))
                if sig and np.isfinite(q) and q > 0:
                    matrix[i, j] = -math.log10(max(q, 1e-300)) * (1 if delta >= 0 else -1)
        matrices.append(matrix)
        vmax = max(vmax, float(np.nanmax(np.abs(matrix))))
    for idx, (label, matrix) in enumerate(zip(["Non-responder", "Responder"], matrices)):
        inset = ax.inset_axes([0.02 + idx * 0.48, 0.12, 0.42, 0.70])
        im = inset.imshow(matrix, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        inset.set_title(label, fontsize=5.3, pad=1)
        inset.set_xticks(np.arange(len(genes)), genes, rotation=45, ha="right", fontsize=4.5)
        inset.set_yticks(np.arange(len(apcs)), apcs if idx == 0 else [""] * len(apcs), fontsize=4.8)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] != 0:
                    inset.text(j, i, f"{abs(matrix[i, j]):.1f}", ha="center", va="center", fontsize=4.5)
    cax = ax.inset_axes([0.92, 0.18, 0.035, 0.58])
    plt.colorbar(im, cax=cax)
    cax.tick_params(labelsize=4.5, length=2)


def draw_blocked(ax: plt.Axes, title: str, reason: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, pad=2)
    for spine in ax.spines.values():
        spine.set_color(VERMILION)
        spine.set_linewidth(0.8)
    ax.text(
        0.5,
        0.52,
        "Blocked",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=VERMILION,
    )
    ax.text(0.5, 0.38, reason, ha="center", va="center", fontsize=5.6, color=DARK, wrap=True)


def draw_method_schematic(ax: plt.Axes, compact: bool = False) -> None:
    ax.axis("off")
    labels = ["raw profiles", "cell graph", "fixed subgraphs", "CNE/SE model", "graph prediction"]
    xs = np.linspace(0.08, 0.92, len(labels))
    y = 0.56
    for idx, (x, label) in enumerate(zip(xs, labels)):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=5.8 if compact else 6.4,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=DARK, lw=0.7),
        )
        if idx:
            ax.annotate("", xy=(x - 0.08, y), xytext=(xs[idx - 1] + 0.08, y), arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9))
    ax.text(0.5, 0.20, "fixed masks | no validation fold | held-out graph evaluation", ha="center", va="center", color=GRAY, fontsize=5.8)


def bar_with_error(ax: plt.Axes, labels: list[str], means: list[float], errors: list[float], colors: list[str], title: str) -> None:
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errors, color=colors, edgecolor=DARK, linewidth=0.5, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.45, max(0.9, np.nanmax(means) + 0.05))
    ax.set_ylabel("AUROC")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def source_record(rows: list[dict[str, object]], panel: str, source: str, note: str = "") -> None:
    rows.append({"panel": panel, "source": source, "note": note})


# ---------------------------------------------------------------------------
# Nature-grade redesign helpers: reuse of original schematics + pooled ROC
# ---------------------------------------------------------------------------

def place_schematic(ax: plt.Axes, name: str, max_side: int = 2800) -> bool:
    # Render an original nature-grade schematic crop into an axis.
    # The crops already contain their baked-in panel letter, so callers should
    # not draw a separate panel_label over these axes.
    ax.axis("off")
    arr = load_image(SCHEMATIC_DIR / name, max_side=max_side, trim=True)
    if arr is None:
        ax.text(0.5, 0.5, f"missing schematic\n{name}", ha="center", va="center", color=VERMILION, fontsize=6)
        return False
    ax.imshow(arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return True


METHOD_DISPLAY = {
    "sorbet": ("SORBET", BLUE),
    "augur": ("Augur", GREEN),
    "citrus": ("CITRUS", ORANGE),
    "spacegm": ("Space-GM", PURPLE),
}


def _roc_xy(y_true, y_score):
    from sklearn.metrics import roc_curve

    yt = np.asarray(y_true, dtype=float)
    ys = np.asarray(y_score, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(ys)
    yt, ys = yt[mask], ys[mask]
    if yt.size == 0 or np.unique(yt).size < 2:
        return None
    fpr, tpr, _ = roc_curve(yt, ys)
    return fpr, tpr


def _iter_sorbet_repeat_predictions(dataset: str):
    base = SORBET_COSMX_PERF_ROOT if dataset == "cosmx" else (OTHER_DATASET_ROOT / dataset)
    for repeat in range(10):
        rdir = base / f"repeat_{repeat}/perf/uncertainty_heuristic_final"
        yt = []
        ys = []
        for split in range(5):
            jpath = rdir / f"split_{split}.json"
            if not jpath.is_file():
                continue
            try:
                with jpath.open() as handle:
                    payload = json.load(handle)
                _, y_true, y_score, _ = payload[0]
            except Exception:
                continue
            yt.extend(y_true)
            ys.extend(y_score)
        if yt:
            yield yt, ys


def _iter_baseline_repeat_predictions(dataset: str, method_key: str):
    base = BASELINE_ROOT / dataset / "baselines"
    for repeat in range(10):
        rdir = base / f"repeat_{repeat}/{method_key}"
        yt = []
        ys = []
        for split in range(5):
            ppath = rdir / f"split_{split}_results.p"
            if not ppath.is_file():
                continue
            try:
                with ppath.open("rb") as handle:
                    payload = pickle.load(handle)
            except Exception:
                continue
            y_true = None
            y_score = None
            if isinstance(payload, dict):
                weighted = payload.get("weighted")
                if weighted:
                    y_true, y_score = weighted[0], weighted[1]
            elif isinstance(payload, (list, tuple)) and len(payload) >= 2:
                y_true, y_score = payload[0], payload[1]
            if y_true is None or y_score is None:
                continue
            yt.extend(list(np.asarray(y_true).ravel()))
            ys.extend(list(np.asarray(y_score).ravel()))
        if yt:
            yield yt, ys


def _mean_roc(curves, grid):
    if not curves:
        return None
    tprs = []
    for fpr, tpr in curves:
        interp = np.interp(grid, fpr, tpr)
        interp[0] = 0.0
        tprs.append(interp)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    return mean_tpr


def dataset_method_aurocs(dataset: str) -> dict:
    out = {}
    if dataset == "cosmx":
        out["sorbet"] = get_cosmx_promoted_auc()
    else:
        for row in read_csv(ROOT / "docs/external_top_models_repro/metrics/other_datasets_summary.csv"):
            if row["dataset"] == dataset:
                out["sorbet"] = parse_float(row["mean_graph_auroc"])
    for row in read_csv(ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv"):
        if row["dataset"] == dataset:
            out[row["method_key"]] = parse_float(row["mean_graph_auroc"])
    return out


def draw_roc_panel(ax: plt.Axes, dataset: str, title: str, show_repeats: bool = True) -> None:
    aurocs = dataset_method_aurocs(dataset)
    grid = np.linspace(0.0, 1.0, 200)
    methods = ["sorbet"] + [m for m in ("augur", "citrus", "spacegm") if m in aurocs]
    for method_key in methods:
        display, color = METHOD_DISPLAY[method_key]
        if method_key == "sorbet":
            curves = [xy for xy in (_roc_xy(*p) for p in _iter_sorbet_repeat_predictions(dataset)) if xy is not None]
        else:
            curves = [xy for xy in (_roc_xy(*p) for p in _iter_baseline_repeat_predictions(dataset, method_key)) if xy is not None]
        mean_tpr = _mean_roc(curves, grid)
        if mean_tpr is None:
            continue
        if show_repeats and method_key == "sorbet":
            for fpr, tpr in curves:
                ax.plot(fpr, tpr, color=color, lw=0.3, alpha=0.16, rasterized=True)
        ax.plot(
            grid,
            mean_tpr,
            color=color,
            lw=1.7 if method_key == "sorbet" else 1.1,
            label=f"{display} ({aurocs.get(method_key, float('nan')):.2f})",
            zorder=5 if method_key == "sorbet" else 3,
        )
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.7)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=5.2, handlelength=1.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


FIG1_TISSUES = [
    ("run_5612_fov_23", "Responder"),
    ("run_5619_fov_1", "Responder"),
    ("run_5612_fov_9", "Non-responder"),
    ("run_5619_fov_4", "Non-responder"),
]


def render_fig1(outbase: Path, source_path: Path) -> tuple[str, str]:
    from matplotlib.cm import ScalarMappable

    source_rows = [
        {"panel": "a", "source": str(SCHEMATIC_DIR / "fig1_a_workflow.png"), "note": "original workflow schematic reused (graph modeling -> subgraph -> tissue prediction; architecture unchanged)"},
        {"panel": "b", "source": str(SCHEMATIC_DIR / "fig1_b_subgraph.png"), "note": "original subgraph-extraction (anchor-cell) schematic reused"},
        {"panel": "c", "source": str(SCHEMATIC_DIR / "fig1_c_architecture.png"), "note": "original GCN/CNE/SE architecture schematic reused"},
        {"panel": "d", "source": "SORBET + same-split baseline per-graph predictions (pooled ROC across 10x5 CV)", "note": "legend AUROC matches validated summary metrics"},
        {"panel": "e", "source": str(CPS_ROOT / "cosmx/attribution_weighted_idws_scores.npz"), "note": "representative CosMx tissues colored by model response score (CPS)"},
    ]
    write_csv(source_path, source_rows, ["panel", "source", "note"])

    fig = plt.figure(figsize=(DOUBLE_COL_IN, MAX_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(3, 12, height_ratios=[0.6, 0.92, 1.12])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0:4])
    ax_c = fig.add_subplot(gs[1, 4:12])
    ax_d = fig.add_subplot(gs[2, 0:5])
    e_gs = gs[2, 6:12].subgridspec(2, 2, hspace=0.18, wspace=0.06)
    e_axes = [fig.add_subplot(e_gs[i, j]) for i in range(2) for j in range(2)]

    place_schematic(ax_a, "fig1_a_workflow.png")
    place_schematic(ax_b, "fig1_b_subgraph.png")
    place_schematic(ax_c, "fig1_c_architecture.png")

    draw_roc_panel(ax_d, "cosmx", "CosMx response prediction (10x5 CV)")
    panel_label(ax_d, "d")

    cps_scores, graph_labels, _ = load_cosmx_cell_cps()
    polygons = load_cosmx_polygons()
    for ax, (graph_id, label) in zip(e_axes, FIG1_TISSUES):
        draw_cps_tissue(ax, graph_id, cps_scores, polygons, label)
    panel_label(e_axes[0], "e")
    sm = ScalarMappable(norm=CPS_NORM, cmap=CPS_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=e_axes, location="bottom", fraction=0.05, pad=0.02, shrink=0.85, aspect=34)
    cbar.set_label("Model response score (CPS)", fontsize=5.6)
    cbar.ax.tick_params(labelsize=5.0, length=2)

    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_fig2(outbase: Path, source_path: Path) -> tuple[str, str]:
    source_rows = [
        {"panel": "a-b", "source": "docs/external_top_models_repro/metrics/other_datasets_summary.csv", "note": "promoted SORBET IMC/CODEX results"},
        {"panel": "a-b", "source": "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv", "note": "same-split baselines"},
        {"panel": "a-b", "source": "docs/external_top_models_repro/metrics/final_summary.csv", "note": "promoted SORBET CosMx result only"},
        {"panel": "c-d", "source": "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv", "note": "threshold and calibration summaries"},
    ]
    write_csv(source_path, source_rows, ["panel", "source", "note"])
    rows = same_split_metric_rows()
    operating_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv")
    fixed_sorbet = [
        row
        for row in operating_rows
        if row["method"] == "SORBET uncertainty" and row["threshold_strategy"] == "fixed_0.5"
    ]
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax, label in zip(axes, list("abcd")):
        panel_label(ax, label)
    datasets = ["cosmx", "imc", "codex"]
    methods = [promoted_sorbet_label(), "Augur", "CITRUS", "Space-GM"]
    grouped_metric_bars(axes[0], rows, datasets, methods, "auroc", "Same-split AUROC")
    grouped_metric_bars(axes[1], rows, datasets, methods, "pr", "Same-split PR-AUC")
    axes[0].legend(ncol=2, frameon=False, fontsize=5.2)
    labels = [pretty_dataset(row["dataset"]) for row in fixed_sorbet]
    axes[2].bar(labels, [parse_float(row["mean_brier"]) for row in fixed_sorbet], color=BLUE, edgecolor=DARK, linewidth=0.4)
    axes[2].set_ylabel("Brier score")
    axes[2].set_title("Promoted SORBET calibration")
    axes[3].bar(labels, [parse_float(row["mean_f1"]) for row in fixed_sorbet], color=GREEN, edgecolor=DARK, linewidth=0.4)
    axes[3].set_ylabel("F1 at threshold 0.5")
    axes[3].set_title("Operating point summary")
    for ax in axes[2:]:
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_tissue_grid(outbase: Path, source_path: Path, dataset: str, title: str) -> tuple[str, str, str]:
    packet = FIGURE_PACKET / f"explainability/{dataset}"
    panels = [
        ("a", packet / "cell_niche_umap_k10.png", "CNE UMAP"),
        ("b", packet / "idws_umap_p3.png", "Model-faithful CPS"),
        ("c", packet / "idw_scores_positive_subset.png", "High-score tissue regions"),
        ("d", packet / "idw_scores_negative_subset.png", "Low-score tissue regions"),
    ]
    write_csv(source_path, [{"panel": p, "source": str(path), "note": label} for p, path, label in panels], ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    status = "ready"
    notes = "faithful regenerated tissue/embedding grid"
    for ax, (label, path, panel_title) in zip(axes, panels):
        panel_label(ax, label)
        if not show_image(ax, path, panel_title, 1700):
            status = "partial"
            notes = f"missing regenerated panel for {dataset}"
    fig.suptitle(title, fontsize=8.2)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf), status if status != "ready" else notes


def draw_if_legend(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    items = [
        ("S100B (tumor)", "#2CA25F"),
        ("DAPI (nuclei)", "#3182BD"),
        ("CD3 (T cell)", "#DDDDDD"),
        ("CD45 (immune)", "#D7301F"),
    ]
    ax.text(0.04, 0.92, "IF composite markers", fontsize=5.8, color=DARK, fontweight="bold")
    for idx, (label, color) in enumerate(items):
        y = 0.70 - idx * 0.18
        ax.scatter([0.10], [y], s=70, marker="s", color=color, edgecolor=DARK, linewidths=0.5)
        ax.text(0.20, y, label, fontsize=5.6, va="center", color=DARK)


def draw_pca_propensity(ax: plt.Axes) -> None:
    from matplotlib.lines import Line2D

    if not PCA_PROPENSITY_CACHE.is_file():
        draw_blocked(ax, "Expression-space PCA", "PCA propensity cache missing")
        return
    data = np.load(PCA_PROPENSITY_CACHE)
    pcs = data["pcs2"]
    idws = data["idws"]
    labels = data["labels"]
    ev = data["ev"]
    colors = np.where(idws > 0, "#EE2B5E", "#1A99D5")
    mislabeled = np.logical_and(labels == 0, idws >= 0.5)
    keep = np.logical_not(mislabeled)
    ax.scatter(pcs[keep, 0], pcs[keep, 1], c=colors[keep], s=0.5, alpha=0.40, linewidths=0, rasterized=True)
    ax.scatter(pcs[mislabeled, 0], pcs[mislabeled, 1], c="k", s=2.2, linewidths=0, rasterized=True)
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}% EV)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}% EV)")
    ax.set_title("Expression-space PCA")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        Line2D([], [], color="w", markerfacecolor="#EE2B5E", marker="o", markersize=4),
        Line2D([], [], color="w", markerfacecolor="#1A99D5", marker="o", markersize=4),
        Line2D([], [], color="w", markerfacecolor="k", marker="o", markersize=4),
    ]
    ax.legend(
        handles,
        ["Match: Responder", "Match: Non-responder", "Mismatch: Non-responder"],
        frameon=False,
        fontsize=4.6,
        loc="upper right",
        handletextpad=0.2,
        borderpad=0.2,
    )


def draw_knn_propensity(ax: plt.Axes) -> None:
    if not PCA_PROPENSITY_CACHE.is_file():
        draw_blocked(ax, "Expression neighborhood", "PCA propensity cache missing")
        return
    data = np.load(PCA_PROPENSITY_CACHE)
    bins = np.linspace(0, 1, 21)
    series = [
        (data["frac_pos"], "#EE2B5E", "Match: Responder"),
        (data["frac_neg"], "#1A99D5", "Match: Non-responder"),
        (data["frac_mis"], "#222222", "Mismatch: Non-responder"),
    ]
    for arr, color, label in series:
        ax.hist(arr, bins=bins, color=color, density=True, alpha=0.42, edgecolor=color, lw=1.0, label=label)
    ax.set_xlabel("k-NN labeled responders (fraction)")
    ax.set_ylabel("Density")
    ax.set_title("Expression neighborhood")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=4.6, handlelength=1.0, handletextpad=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render_fig3(outbase: Path, source_path: Path) -> tuple[str, str]:
    selected_graphs = [
        ("run_5612_fov_23", "Responder\nuniform positive CPS"),
        ("run_5619_fov_1", "Responder\nmixed CPS regions"),
        ("run_5612_fov_9", "Non-responder\nresponder-like islands"),
        ("run_5619_fov_4", "Non-responder\nuniform negative CPS"),
    ]
    cps_scores, graph_labels, cps_summaries = load_cosmx_cell_cps()
    polygons = load_cosmx_polygons()
    tcell_rows = read_csv(TCELL_COSMX_ROOT / "tcell_activation_tests.csv")
    source_rows: list[dict[str, object]] = [
        {"panel": "a", "source": str(SCHEMATIC_DIR / "fig3_a_idws.png"), "note": "original IDWS/CPS mechanism schematic reused (CNE/SE inverse-distance scoring)"},
        {
            "panel": "b",
            "source": str(
                STAGE_ROOT
                / "explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001/cosmx/embeddings/cell_niche_embedding_dimred_coords.npz"
            ),
            "note": "CNE UMAP_10 colored directly by model-faithful CPS, p=3",
        },
        {"panel": "d", "source": str(PCA_PROPENSITY_CACHE), "note": "PCA on log10(raw counts+1) marker expression; |CPS|>=0.5 cells"},
        {"panel": "e", "source": str(PCA_PROPENSITY_CACHE), "note": "k-NN labeled-responder fraction in expression-PCA space (k=50)"},
        {"panel": "f", "source": str(SCHEMATIC_DIR / "fig3_g_tcell.png"), "note": "original T-cell/MHC marker-proximity test schematic reused"},
        {"panel": "g", "source": str(TCELL_COSMX_ROOT / "tcell_activation_tests.csv"), "note": "CD8/MHC-I CPS association tests"},
        {"panel": "h", "source": str(TCELL_COSMX_ROOT / "tcell_activation_tests.csv"), "note": "CD4/MHC-II CPS association tests"},
    ]
    for graph_id, title in selected_graphs:
        summary = cps_summaries.get(graph_id, {})
        source_rows.append(
            {
                "panel": "c",
                "source": str(composite_image_path(graph_id)),
                "note": (
                    f"{title.replace(chr(10), ' ')}; label={graph_labels.get(graph_id)}; "
                    f"positive_CPS_fraction={summary.get('frac_positive_cps', math.nan):.3f}; "
                    f"negative_CPS_fraction={summary.get('frac_negative_cps', math.nan):.3f}"
                ),
            }
        )
    write_csv(source_path, source_rows, ["panel", "source", "note"])

    from matplotlib.cm import ScalarMappable

    fig = plt.figure(figsize=(DOUBLE_COL_IN, MAX_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(5, 6, height_ratios=[1.45, 1.04, 0.80, 1.04, 1.04])

    ax_a = fig.add_subplot(gs[0, 0:6])
    ax_b = fig.add_subplot(gs[1, 0:2])
    cps_sub = gs[1, 2:6].subgridspec(1, 4, wspace=0.06)
    cps_axes = [fig.add_subplot(cps_sub[0, i]) for i in range(4)]
    ax_leg = fig.add_subplot(gs[2, 0:2])
    if_sub = gs[2, 2:6].subgridspec(1, 4, wspace=0.06)
    if_axes = [fig.add_subplot(if_sub[0, i]) for i in range(4)]
    ax_d = fig.add_subplot(gs[3, 0:2])
    ax_e = fig.add_subplot(gs[3, 2:4])
    ax_f = fig.add_subplot(gs[3, 4:6])
    ax_g = fig.add_subplot(gs[4, 0:3])
    ax_h = fig.add_subplot(gs[4, 3:6])

    place_schematic(ax_a, "fig3_a_idws.png")
    draw_cps_umap(ax_b)
    panel_label(ax_b, "b")

    for ax, (graph_id, title) in zip(cps_axes, selected_graphs):
        draw_cps_tissue(ax, graph_id, cps_scores, polygons, title)
    cps_axes[0].set_ylabel("CPS maps", fontsize=6.0, color=DARK)
    panel_label(cps_axes[0], "c")
    sm = ScalarMappable(norm=CPS_NORM, cmap=CPS_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=cps_axes, location="right", fraction=0.03, pad=0.01, shrink=0.85, aspect=22)
    cbar.set_label("CPS", fontsize=5.6)
    cbar.ax.tick_params(labelsize=4.8, length=2)

    draw_if_legend(ax_leg)
    for ax, (graph_id, _) in zip(if_axes, selected_graphs):
        draw_composite_tissue(ax, graph_id, polygons)
    if_axes[0].set_ylabel("IF composite", fontsize=6.0, color=DARK)

    draw_pca_propensity(ax_d)
    panel_label(ax_d, "d")
    draw_knn_propensity(ax_e)
    panel_label(ax_e, "e")
    place_schematic(ax_f, "fig3_g_tcell.png")
    panel_label(ax_f, "f")

    draw_tcell_heatmap(
        ax_g,
        tcell_rows,
        "CD8_all",
        ["Mal", "CAF", "Endo."],
        ["HLA-A", "HLA-B", "HLA-C", "HLA-E"],
        "CD8 / MHC-I CPS shifts",
    )
    panel_label(ax_g, "g")
    draw_tcell_heatmap(
        ax_h,
        tcell_rows,
        "CD4_all",
        ["B.cell", "Macrophage"],
        ["HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "HLA-DRA", "HLA-DRB1", "HLA-DRB5"],
        "CD4 / MHC-II CPS shifts",
    )
    panel_label(ax_h, "h")

    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def top_effect_rows(path: Path, n: int = 8) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    rows = read_csv(path)
    rows = [row for row in rows if not math.isnan(parse_float(row.get("Cliffs_Delta")))]
    rows.sort(key=lambda row: abs(parse_float(row["Cliffs_Delta"])), reverse=True)
    return rows[:n]


def render_tcn_main(outbase: Path, source_path: Path) -> tuple[str, str]:
    tcn_summary = read_csv(ROOT / "docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv")[0]
    cd8_path = TCN_ROOT / "figures/top_markers/top_markers_effect_sizes_T.CD8.csv"
    cd4_path = TCN_ROOT / "figures/top_markers/top_markers_effect_sizes_T.CD4.csv"
    sig_path = TCN_ROOT / "figures/marker_panels/marker_signature_1.csv"
    sources = [
        {"panel": "a", "source": str(SCHEMATIC_DIR / "fig4_a_tcn.png"), "note": "original TCN framework schematic reused"},
        {"panel": "b", "source": str(SCHEMATIC_DIR / "fig4_b_cascade.png"), "note": "original statistical cascade schematic reused"},
        {"panel": "c", "source": str(cd8_path), "note": "CD8 marker effects"},
        {"panel": "d", "source": str(cd4_path), "note": "CD4 marker effects"},
        {"panel": "e", "source": str(sig_path), "note": "marker-signature heatmap"},
        {"panel": "f", "source": str(ROOT / "docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv"), "note": "statistical cascade yield"},
    ]
    write_csv(source_path, sources, ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, MAX_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    place_schematic(ax_a, "fig4_a_tcn.png")
    place_schematic(ax_b, "fig4_b_cascade.png")

    for axis, path, title, label in [
        (ax_c, cd8_path, "CD8 T-cell marker effects", "c"),
        (ax_d, cd4_path, "CD4 T-cell marker effects", "d"),
    ]:
        rows = top_effect_rows(path, n=7)
        vals = [parse_float(row["Cliffs_Delta"]) for row in rows]
        y = np.arange(len(rows))
        axis.barh(y, vals, color=[BLUE if v > 0 else ORANGE for v in vals], edgecolor=DARK, linewidth=0.4)
        axis.set_yticks(y)
        axis.set_yticklabels([f"{row['Marker']} h{row['Hop']}" for row in rows])
        axis.axvline(0, color=DARK, linewidth=0.6)
        axis.set_xlabel("Cliff's delta")
        axis.set_title(title)
        axis.invert_yaxis()
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        panel_label(axis, label)

    sig_rows = read_csv(sig_path)[:50] if sig_path.is_file() else []
    markers = sorted({row["Marker"] for row in sig_rows})[:12]
    cell_types = sorted({row["Cell_Type"] for row in sig_rows})[:8]
    mat = np.full((len(cell_types), len(markers)), np.nan)
    for row in sig_rows:
        if row["Cell_Type"] in cell_types and row["Marker"] in markers:
            mat[cell_types.index(row["Cell_Type"]), markers.index(row["Marker"])] = parse_float(row["Cliffs_Delta"])
    im = ax_e.imshow(mat, cmap="BrBG", vmin=-0.8, vmax=0.8, aspect="auto")
    ax_e.set_xticks(np.arange(len(markers)))
    ax_e.set_xticklabels(markers, rotation=45, ha="right")
    ax_e.set_yticks(np.arange(len(cell_types)))
    ax_e.set_yticklabels(cell_types)
    ax_e.set_title("Selected TCN marker signature")
    fig.colorbar(im, ax=ax_e, fraction=0.046, pad=0.02, label="Cliff's delta")
    panel_label(ax_e, "e")

    ax_f.bar(
        ["IDWS\nTCNs", "Original\nlabels", "Marker\nrows / 300"],
        [
            parse_float(tcn_summary["idws_significant_combinations"]),
            parse_float(tcn_summary["original_label_significant_combinations"]),
            parse_float(tcn_summary["signature_idws_rows"]) / 300,
        ],
        color=[BLUE, GRAY, GREEN],
        edgecolor=DARK,
        linewidth=0.5,
    )
    ax_f.set_title("Statistical cascade yield")
    ax_f.set_ylabel("Count")
    ax_f.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    panel_label(ax_f, "f")

    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def sparse_cca_ready() -> bool:
    required = [
        SPARSE_CCA_ROOT / "marker_weight_norms.csv",
        SPARSE_CCA_ROOT / "marker_program_heatmap_source.csv",
        SPARSE_CCA_ROOT / "local_moran_summary.csv",
        SPARSE_CCA_ROOT / "marker_subset_performance.csv",
    ]
    return all(path.is_file() for path in required)


def render_fig5(outbase: Path, source_path: Path) -> tuple[str, str, str]:
    sources = [
        {"panel": "a", "source": str(SCHEMATIC_DIR / "fig5_a_scca.png"), "note": "original sparse-CCA alignment schematic reused"},
        {"panel": "b", "source": str(SPARSE_CCA_ROOT / "marker_weight_norms.csv"), "note": "ranked marker weights"},
        {"panel": "c", "source": str(SPARSE_CCA_ROOT / "marker_program_heatmap_source.csv"), "note": "component heatmaps"},
        {"panel": "d", "source": str(SPARSE_CCA_ROOT / "marker_subset_performance.csv"), "note": "same-split marker subset ROC"},
        {"panel": "e", "source": str(SPARSE_CCA_ROOT / "local_moran_summary.csv"), "note": "Local Moran's I"},
    ]
    write_csv(source_path, sources, ["panel", "source", "note"])
    ready = sparse_cca_ready()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, MAX_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.9, 1.25, 1.0], width_ratios=[1.1, 1.0, 1.0])
    axes = [
        fig.add_subplot(gs[0, :]),
        fig.add_subplot(gs[1, :2]),
        fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[2, 0]),
        fig.add_subplot(gs[2, 1:]),
    ]
    for ax, label in zip(axes[1:], list("bcde")):
        panel_label(ax, label)
    place_schematic(axes[0], "fig5_a_scca.png")
    if not ready:
        for axis, title in zip(axes[1:], ["Ranked marker weights", "Marker programs", "Marker-subset ROC", "Local Moran's I"]):
            draw_blocked(axis, title, "combined sparse CCA, Local Moran, and marker-subset ROC not complete")
        png, pdf = save_figure(fig, outbase)
        return str(png), str(pdf), "blocked"

    weights = read_csv(SPARSE_CCA_ROOT / "marker_weight_norms.csv")[:35]
    markers = [row["marker"] for row in weights]
    vals = [parse_float(row["weight_norm"]) for row in weights]
    axes[1].scatter(np.arange(len(markers)), vals, color=DARK, s=12)
    axes[1].set_xticks(np.arange(len(markers)))
    axes[1].set_xticklabels(markers, rotation=90)
    axes[1].set_ylabel("Weight norm")
    axes[1].set_title("Marker prioritization across hops/components")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    heat_rows = read_csv(SPARSE_CCA_ROOT / "marker_program_heatmap_source.csv")
    heat_markers = sorted({row["marker"] for row in heat_rows})[:10]
    components = sorted({row["component"] for row in heat_rows})[:8]
    mat = np.full((len(components), len(heat_markers)), np.nan)
    for row in heat_rows:
        if row["marker"] in heat_markers and row["component"] in components:
            mat[components.index(row["component"]), heat_markers.index(row["marker"])] = parse_float(row["weight"])
    im = axes[2].imshow(mat, cmap="PRGn", vmin=-0.5, vmax=0.5, aspect="auto")
    axes[2].set_xticks(np.arange(len(heat_markers)))
    axes[2].set_xticklabels(heat_markers, rotation=90)
    axes[2].set_yticks(np.arange(len(components)))
    axes[2].set_yticklabels(components)
    axes[2].set_title("Representative marker programs")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02, label="CCA weight")
    perf = read_csv(SPARSE_CCA_ROOT / "marker_subset_performance.csv")
    for row, color in zip(perf, [PINK, GREEN, SKY]):
        axes[3].plot([0, 1], [0, parse_float(row.get("auroc", "0.5"))], color=color, label=f"{row.get('marker_set', 'set')} ({parse_float(row.get('auroc')):.2f})")
    axes[3].plot([0, 1], [0, 1], "--", color=DARK, lw=0.8)
    axes[3].set_xlabel("FPR")
    axes[3].set_ylabel("TPR")
    axes[3].set_title("Same-split marker subset")
    axes[3].legend(frameon=False)
    moran = read_csv(SPARSE_CCA_ROOT / "local_moran_summary.csv")[:30]
    x = np.arange(len(moran))
    axes[4].bar(x, [parse_float(row.get("responder_cluster_count")) for row in moran], color=PINK, edgecolor=DARK, linewidth=0.35, label="Responder cluster")
    axes[4].bar(x, [parse_float(row.get("nonresponder_cluster_count")) for row in moran], color=SKY, edgecolor=DARK, linewidth=0.35, alpha=0.8, label="Non-responder cluster")
    axes[4].set_xticks(x)
    axes[4].set_xticklabels([row["marker"] for row in moran], rotation=90)
    axes[4].set_ylabel("Significant cells")
    axes[4].set_title("Local Moran's I")
    axes[4].legend(frameon=False)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf), "ready"


def render_fig6(outbase: Path, source_path: Path) -> tuple[str, str]:
    sources = [
        {"panel": "a", "source": "IMC SORBET + baseline per-graph predictions (pooled ROC)", "note": "legend AUROC matches validated summary"},
        {"panel": "b", "source": "CODEX SORBET + baseline per-graph predictions (pooled ROC)", "note": "legend AUROC matches validated summary"},
        {"panel": "c-d", "source": str(FIGURE_PACKET / "explainability/imc"), "note": "IMC CPS/tissue"},
        {"panel": "e-f", "source": str(FIGURE_PACKET / "explainability/codex"), "note": "CODEX CPS/tissue"},
        {"panel": "g-h", "source": "docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv", "note": "dataset-specific biology summaries"},
    ]
    write_csv(source_path, sources, ["panel", "source", "note"])
    tcell_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv")
    fig = plt.figure(figsize=(DOUBLE_COL_IN, MAX_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(4, 2)
    axes = [fig.add_subplot(gs[i, j]) for i in range(4) for j in range(2)]
    for ax, label in zip(axes, list("abcdefgh")):
        panel_label(ax, label)
    draw_roc_panel(axes[0], "imc", "IMC response prediction (10x5 CV)")
    draw_roc_panel(axes[1], "codex", "CODEX response prediction (10x5 CV)")
    show_image(axes[2], FIGURE_PACKET / "explainability/imc/idws_umap_p3.png", "IMC CPS embedding", 1000)
    show_image(axes[3], FIGURE_PACKET / "explainability/codex/idws_umap_p3.png", "CODEX CPS embedding", 1000)
    show_image(axes[4], FIGURE_PACKET / "explainability/imc/idw_scores_positive_subset.png", "IMC tissue regions", 1000)
    show_image(axes[5], FIGURE_PACKET / "explainability/codex/idw_scores_positive_subset.png", "CODEX tissue regions", 1000)
    datasets = ["imc", "codex"]
    x = np.arange(len(datasets))
    by_dataset = {row["dataset"]: row for row in tcell_rows}
    axes[6].bar(x - 0.16, [parse_float(by_dataset[d]["tested_comparisons"]) for d in datasets], width=0.32, color=SKY, edgecolor=DARK, linewidth=0.4, label="tested")
    axes[6].bar(x + 0.16, [parse_float(by_dataset[d]["significant_q05"]) for d in datasets], width=0.32, color=VERMILION, edgecolor=DARK, linewidth=0.4, label="BY q < 0.05")
    axes[6].set_xticks(x)
    axes[6].set_xticklabels([pretty_dataset(d) for d in datasets])
    axes[6].set_ylabel("Associations")
    axes[6].set_title("Marker-proximity associations")
    axes[6].legend(frameon=False)
    axes[6].grid(axis="y", alpha=0.25)
    axes[6].spines["top"].set_visible(False)
    axes[6].spines["right"].set_visible(False)
    axes[7].axis("off")
    axes[7].text(0.5, 0.5, "IMC/CODEX use dataset-specific preprocessing,\nnormalization, masks, and cell-type proxies.\nPanels are exploratory transfer analyses, not\nclaims of uniform SORBET dominance.", ha="center", va="center", fontsize=7.0)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_tcn_supp(outbase: Path, source_path: Path, kind: str) -> tuple[str, str]:
    if kind == "patterns":
        paths = [TCN_ROOT / f"figures/tcn_panels/combination_heatmap_{idx}.svg" for idx in range(1, 7)]
        title = "TCN pattern source artifacts"
    elif kind == "ct":
        paths = [TCN_ROOT / f"figures/tcn_panels/ct_sig_{idx}.svg" for idx in range(1, 7)]
        title = "CT-distance significance source artifacts"
    elif kind == "marker":
        paths = [TCN_ROOT / f"figures/marker_panels/marker_signature_{idx}.csv" for idx in range(1, 7)]
        title = "TCN marker-signature tables"
    elif kind == "classifier":
        paths = [TCN_ROOT / f"figures/performance/marker_ct_clf_{idx}.svg" for idx in [10, 25, 50, 100]]
        title = "TCN marker/cell-type classifier artifacts"
    else:
        paths = sorted((TCN_ROOT / "figures/top_markers").glob("top_markers_effect_sizes_*.csv"))
        title = "Marker effects per cell type"
    write_csv(source_path, [{"panel": chr(ord("a") + idx), "source": str(path), "note": title} for idx, path in enumerate(paths)], ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    ax.axis("off")
    panel_label(ax, "a")
    present = sum(path.is_file() for path in paths)
    ax.text(0.5, 0.64, title, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.48, f"{present}/{len(paths)} regenerated source artifacts present", ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.34, "Final visual assembly should preserve the original montage order\nwhile using these regenerated source files.", ha="center", va="center", fontsize=7)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_embeddings_supp(outbase: Path, source_path: Path, file_name: str, title: str) -> tuple[str, str]:
    datasets = ["cosmx", "imc", "codex"]
    paths = [FIGURE_PACKET / f"explainability/{dataset}/{file_name}" for dataset in datasets]
    write_csv(source_path, [{"panel": dataset, "source": str(path), "note": title} for dataset, path in zip(datasets, paths)], ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3)
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(3)]
    for ax, label, dataset, path in zip(axes, list("abc"), datasets, paths):
        panel_label(ax, label)
        show_image(ax, path, f"{pretty_dataset(dataset)} {title}", 1200)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_tcell(outbase: Path, source_path: Path) -> tuple[str, str]:
    sources = [
        ROOT / "docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv",
        ROOT / "docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv",
        TCELL_PANEL,
    ]
    write_csv(source_path, [{"panel": "a", "source": str(path), "note": "T-cell-style association source"} for path in sources], ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    panel_label(ax, "a")
    show_image(ax, TCELL_PANEL, "T-cell/MHC marker-proximity associations", 2100)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_pca(outbase: Path, source_path: Path) -> tuple[str, str]:
    # Draw natively from the corrected expression-PCA cache so this supplement
    # is consistent with main Fig. 3d/e. The cache uses log10(non_normalized
    # raw counts + 1); see scripts/build_pca_propensity_cache.py. (The legacy
    # packet PNGs used spanorm_to_range, which collapses the PCA to the origin.)
    write_csv(
        source_path,
        [
            {"panel": "a", "source": str(PCA_PROPENSITY_CACHE), "note": "PCA on log10(raw counts+1) marker expression; |CPS|>=0.5 cells"},
            {"panel": "b", "source": str(PCA_PROPENSITY_CACHE), "note": "k-NN labeled-responder fraction in expression-PCA space (k=50)"},
        ],
        ["panel", "source", "note"],
    )
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a")
    draw_pca_propensity(ax_a)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b")
    draw_knn_propensity(ax_b)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_calibration(outbase: Path, source_path: Path) -> tuple[str, str]:
    rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv")
    write_csv(source_path, rows, list(rows[0].keys()))
    filtered = [row for row in rows if row["method"] == "SORBET uncertainty" and row["threshold_strategy"] == "fixed_0.5"]
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(2)]
    for ax, label in zip(axes, ["a", "b"]):
        panel_label(ax, label)
    labels = [pretty_dataset(row["dataset"]) for row in filtered]
    axes[0].bar(labels, [parse_float(row["mean_brier"]) for row in filtered], color=BLUE, edgecolor=DARK, linewidth=0.4)
    axes[0].set_ylabel("Brier score")
    axes[0].set_title("Calibration")
    axes[1].bar(labels, [parse_float(row["mean_ece_10bin"]) for row in filtered], color=ORANGE, edgecolor=DARK, linewidth=0.4)
    axes[1].set_ylabel("ECE, 10 bins")
    axes[1].set_title("Expected calibration error")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_blocked_figure(outbase: Path, source_path: Path, figure_id: str, reason: str) -> tuple[str, str]:
    write_csv(source_path, [{"panel": "all", "source": "", "note": reason}], ["panel", "source", "note"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.6), constrained_layout=True)
    ax = fig.add_subplot(111)
    panel_label(ax, "a")
    draw_blocked(ax, figure_id, reason)
    png, pdf = save_figure(fig, outbase)
    return str(png), str(pdf)


def render_figure(row: dict[str, str], output_root: Path, source_root: Path) -> dict[str, object]:
    figure_id = row["figure_id"]
    target = Path(row["target_path"])
    outbase = output_root / target.with_suffix("")
    source_path = source_root / f"{figure_id.replace('.', '_')}_source_data.csv"
    status = row["current_status"]
    layout_status = "faithful_partial" if status == "partial" else status
    notes = row["layout_goal"]

    if figure_id == "fig.1.overview_perf":
        png, pdf = render_fig1(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "fig.2.performance":
        png, pdf = render_fig2(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "fig.3.tissue_prioritization":
        png, pdf = render_fig3(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "fig.4.tcn_analysis":
        png, pdf = render_tcn_main(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "fig.5.marker_prioritization":
        png, pdf, status = render_fig5(outbase, source_path)
        layout_status = "faithful" if status == "ready" else status
    elif figure_id == "fig.6.additional_datasets":
        png, pdf = render_fig6(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "sfig.1.model_calibration" or figure_id == "sfig.8.cca_calibration":
        png, pdf = render_calibration(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id in {"sfig.2.cosmx_tissue", "sfig.3.c1_tissue", "sfig.4.CODEX_tissue"}:
        dataset = {"sfig.2.cosmx_tissue": "cosmx", "sfig.3.c1_tissue": "imc", "sfig.4.CODEX_tissue": "codex"}[figure_id]
        png, pdf, note = render_tissue_grid(outbase, source_path, dataset, f"{pretty_dataset(dataset)} tissue/CPS panels")
        if note != "faithful regenerated tissue/embedding grid":
            status = "partial"
            layout_status = "faithful_partial"
            notes = note
        else:
            status = "ready"
            layout_status = "faithful"
    elif figure_id == "sfig.5.cell_niche_embeddings":
        png, pdf = render_embeddings_supp(outbase, source_path, "cell_niche_umap_k10.png", "CNE UMAP")
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "sfig.6.subgraph_embeddings":
        png, pdf = render_embeddings_supp(outbase, source_path, "subgraph_umap_k10.png", "subgraph UMAP")
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "sfig.7.marker_programs":
        if sparse_cca_ready():
            png, pdf, status = render_fig5(outbase, source_path)
            layout_status = "faithful"
        else:
            png, pdf = render_blocked_figure(outbase, source_path, figure_id, "combined sparse CCA marker-program outputs are absent")
            status = "blocked"
            layout_status = "blocked"
    elif figure_id == "sfig.8.tcell_analysis":
        png, pdf = render_tcell(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "sfig.9.pca_center":
        png, pdf = render_pca(outbase, source_path)
        status = "ready"
        layout_status = "faithful"
    elif figure_id == "sfig.10.TCN_patterns":
        png, pdf = render_tcn_supp(outbase, source_path, "patterns")
        status = "ready"
        layout_status = "faithful_partial"
    elif figure_id == "sfig.11.TCN_ct_significance":
        png, pdf = render_tcn_supp(outbase, source_path, "ct")
        status = "ready"
        layout_status = "faithful_partial"
    elif figure_id in {"sfig.12.TCN_marker_heatmap.a", "sfig.12.TCN_marker_heatmap.b"}:
        png, pdf = render_tcn_supp(outbase, source_path, "marker")
        status = "ready"
        layout_status = "faithful_partial"
    elif figure_id == "sfig.13.TCN_classifier_perf":
        png, pdf = render_tcn_supp(outbase, source_path, "classifier")
        status = "ready"
        layout_status = "faithful_partial"
    elif figure_id == "sfig.14.TCN_Marker_Per_CT":
        png, pdf = render_tcn_supp(outbase, source_path, "marker_per_ct")
        status = "ready"
        layout_status = "faithful_partial"
    elif figure_id == "graph_predictions.validation":
        png, pdf = render_fig2(outbase, source_path)
        status = "partial"
        layout_status = "faithful_partial"
        notes = "validation/rescore graph-prediction panel retained as non-final diagnostic"
    else:
        png, pdf = render_blocked_figure(outbase, source_path, figure_id, "no regenerated source mapping yet")
        status = "blocked"
        layout_status = "blocked"

    return {
        "figure_id": figure_id,
        "figure_group": row["figure_group"],
        "target_path": row["target_path"],
        "png": png,
        "pdf": pdf,
        "source_data": str(source_path),
        "png_sha256": sha256_file(Path(png)),
        "pdf_sha256": sha256_file(Path(pdf)),
        "status": status,
        "layout_status": layout_status,
        "original_path": row["original_path"],
        "original_sha256": row["original_sha256"],
        "notes": notes,
    }


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "figure_id",
        "figure_group",
        "target_path",
        "png",
        "pdf",
        "source_data",
        "png_sha256",
        "pdf_sha256",
        "status",
        "layout_status",
        "original_path",
        "original_sha256",
        "notes",
    ]
    write_csv(path, rows, fields)


def select_rows(rows: list[dict[str, str]], figure_set: str) -> list[dict[str, str]]:
    if figure_set == "all":
        return rows
    if figure_set == "main":
        return [row for row in rows if row["figure_group"] == "main"]
    if figure_set == "supplement":
        return [row for row in rows if row["figure_group"] == "supplement"]
    if figure_set == "fig5":
        return [row for row in rows if row["figure_id"] in {"fig.5.marker_prioritization", "sfig.7.marker_programs"}]
    raise ValueError(f"Unknown figure set: {figure_set}")


def dry_run(rows: list[dict[str, str]], output_root: Path) -> None:
    print(f"# Faithful figure assembly dry-run: {len(rows)} figures")
    print(f"# Output root: {output_root}")
    for row in rows:
        print(f"{row['figure_id']}\t{row['figure_group']}\t{row['current_status']}\t{row['target_path']}\t{row['required_sources']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--layout-spec", type=Path, default=DEFAULT_LAYOUT_SPEC)
    parser.add_argument("--figure-packet", type=Path, default=FIGURE_PACKET)
    parser.add_argument(
        "--repo-manifest",
        type=Path,
        default=ROOT / "docs/external_top_models_repro/manifests/faithful_nature_figure_manifest_20260521.csv",
    )
    parser.add_argument("--figure-set", choices=["main", "supplement", "fig5", "all"], default="all")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    global FIGURE_PACKET
    FIGURE_PACKET = args.figure_packet.resolve()
    set_style()
    rows = select_rows(read_csv(args.layout_spec), args.figure_set)
    output_root = args.output_root.resolve()
    if args.dry_run:
        dry_run(rows, output_root)
        return 0
    if output_root.exists() and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing faithful figure root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    source_root = output_root / "source_data"
    existing_records: list[dict[str, object]] = []
    output_manifest = output_root / "faithful_nature_figure_manifest.csv"
    if output_manifest.exists() and args.allow_existing:
        existing_records = read_csv(output_manifest)
        replacing = {row["figure_id"] for row in rows}
        existing_records = [row for row in existing_records if row["figure_id"] not in replacing]
    records = existing_records + [render_figure(row, output_root, source_root) for row in rows]
    write_manifest(output_manifest, records)
    write_manifest(args.repo_manifest, records)
    print(f"Faithful figure packet written to {output_root}")
    print(f"Manifest written to {args.repo_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
