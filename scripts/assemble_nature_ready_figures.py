#!/usr/bin/env python3
"""Assemble Nature-sized manuscript figures from regenerated SORBET outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import shutil
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
FIGURE_PACKET = STAGE_ROOT / "paper_figures/promoted_uncertainty_heuristic_20260520T_figpacket"
TCELL_PANEL = STAGE_ROOT / "paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png"
TCN_ROOT = STAGE_ROOT / "downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001"
SPARSE_CCA_ROOT = STAGE_ROOT / "downstream_runs/sparse_cca_marker_prioritization_current"

DOUBLE_COL_IN = 183 / 25.4
MAX_HEIGHT_IN = 170 / 25.4
DPI = 300
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
VERMILION = "#D55E00"
GRAY = "#6f6f6f"
DARK = "#222222"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def copy_source(path: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, out)


def parse_float(value: object, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pretty_dataset(dataset: str) -> str:
    return {"cosmx": "CosMx", "imc": "IMC", "codex": "CODEX"}.get(dataset, dataset)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.05,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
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


def load_image(path: Path, max_side: int = 1700, trim: bool = True) -> np.ndarray | None:
    if not path.is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        image = image.convert("RGB")
        if trim:
            image = crop_white_border(image)
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(image)


def show_image(ax: plt.Axes, path: Path, title: str, max_side: int = 1700) -> bool:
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


def bar_with_errors(ax: plt.Axes, labels: list[str], means: list[float], errors: list[float], colors: list[str]) -> None:
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errors, color=colors, edgecolor=DARK, linewidth=0.5, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def figure_1(output_root: Path, source_root: Path) -> dict[str, object]:
    final_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/final_summary.csv")
    batch_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv")
    source_rows: list[dict[str, object]] = []
    for row in final_rows:
        source_rows.append(
            {
                "panel": "b",
                "metric": "cosmx_10x5_auroc",
                "model": row["family"],
                "mean": row["test_graph_auc_mean"],
                "std": row["test_graph_auc_std"],
                "n_splits": row["n_splits"],
            }
        )
    for row in batch_rows:
        source_rows.append(
            {
                "panel": "c",
                "metric": "batch_holdout_auroc",
                "model": row["family"],
                "mean": row["graph_auroc"],
                "std": "",
                "n_splits": "1",
            }
        )
    source_data = source_root / "fig1_overview_perf_source_data.csv"
    write_csv(source_data, source_rows, ["panel", "metric", "model", "mean", "std", "n_splits"])

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.05])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_label(ax_a, "a")
    ax_a.axis("off")
    steps = [
        ("Raw spatial\nprofiles", 0.08),
        ("Graphs", 0.28),
        ("Fixed\nsubgraphs", 0.48),
        ("Uncertainty\nheuristic", 0.68),
        ("Graph-level\nprediction", 0.88),
    ]
    for text, x in steps:
        ax_a.text(
            x,
            0.58,
            text,
            ha="center",
            va="center",
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f4f4f4", ec="#555555", lw=0.6),
        )
    for x0, x1 in zip([0.16, 0.36, 0.56, 0.76], [0.22, 0.42, 0.62, 0.82]):
        ax_a.annotate("", xy=(x1, 0.58), xytext=(x0, 0.58), arrowprops=dict(arrowstyle="->", lw=0.8, color=DARK))
    ax_a.text(
        0.5,
        0.18,
        "Final benchmark: fixed masks, no validation fold, graph-level held-out evaluation",
        ha="center",
        va="center",
        fontsize=6,
        color=DARK,
    )

    panel_label(ax_b, "b")
    model_order = ["subgraph_attention", "uncertainty_heuristic", "dispersion_shrinkage"]
    label_map = {
        "subgraph_attention": "Subgraph\nattention",
        "uncertainty_heuristic": "Uncertainty\nheuristic",
        "dispersion_shrinkage": "Dispersion\nshrinkage",
    }
    by_model = {row["family"]: row for row in final_rows}
    labels = [label_map[m] for m in model_order]
    means = [parse_float(by_model[m]["test_graph_auc_mean"]) for m in model_order]
    errors = [
        1.96 * parse_float(by_model[m]["test_graph_auc_std"]) / math.sqrt(parse_float(by_model[m]["n_splits"], 50.0))
        for m in model_order
    ]
    colors = [SKY, BLUE, ORANGE]
    bar_with_errors(ax_b, labels, means, errors, colors)
    ax_b.set_ylabel("AUROC")
    ax_b.set_ylim(0.68, 0.86)
    ax_b.set_title("CosMx 10 x 5 held-out CV")
    ax_b.text(
        1,
        means[1] - 0.012,
        "promoted",
        ha="center",
        va="top",
        color="white",
        fontsize=6.5,
        fontweight="bold",
    )

    panel_label(ax_c, "c")
    by_model_batch = {row["family"]: row for row in batch_rows}
    means_b = [parse_float(by_model_batch[m]["graph_auroc"]) for m in model_order]
    ax_c.bar(np.arange(len(model_order)), means_b, color=colors, edgecolor=DARK, linewidth=0.5)
    ax_c.set_xticks(np.arange(len(model_order)))
    ax_c.set_xticklabels(labels, rotation=25, ha="right")
    ax_c.set_ylabel("AUROC")
    ax_c.set_ylim(0.55, 0.85)
    ax_c.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax_c.set_title("CosMx sequencing-run holdout")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    panel_label(ax_d, "d")
    ax_d.axis("off")
    table_rows = [
        ["Model", "CV", "Batch"],
        ["Uncertainty", f"{means[1]:.3f}", f"{means_b[1]:.3f}"],
        ["Subgraph attn.", f"{means[0]:.3f}", f"{means_b[0]:.3f}"],
        ["Dispersion", f"{means[2]:.3f}", f"{means_b[2]:.3f}"],
    ]
    table = ax_d.table(cellText=table_rows, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1.0, 1.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(fontweight="bold")
    ax_d.set_title("Promotion balances CV and robustness")

    png, pdf = save_figure(fig, output_root / "images/fig.1.overview_perf")
    return figure_record("fig.1.overview_perf", png, pdf, source_data, "ready", "Promoted uncertainty model with CV and batch-holdout tension explicit.")


def figure_3(output_root: Path, source_root: Path) -> dict[str, object]:
    packet = FIGURE_PACKET / "explainability/cosmx"
    paths = {
        "cell_niche_umap": packet / "cell_niche_umap_k10.png",
        "subgraph_umap": packet / "subgraph_umap_k10.png",
        "idws_umap": packet / "idws_umap_p3.png",
        "positive_tissue": packet / "idw_scores_positive_subset.png",
        "negative_tissue": packet / "idw_scores_negative_subset.png",
    }
    source_data = source_root / "fig3_tissue_prioritization_sources.csv"
    write_csv(source_data, [{"panel": key, "path": value} for key, value in paths.items()], ["panel", "path"])

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax, label in zip(axes, list("abcd")):
        panel_label(ax, label)
    show_image(axes[0], paths["cell_niche_umap"], "Cell-niche embedding", 1700)
    show_image(axes[1], paths["idws_umap"], "Model-faithful CPS, p=3", 1700)
    show_image(axes[2], paths["positive_tissue"], "High-score tissue regions", 1700)
    show_image(axes[3], paths["negative_tissue"], "Low-score tissue regions", 1700)
    png, pdf = save_figure(fig, output_root / "images/fig.3.tissue_prioritization")
    return figure_record("fig.3.tissue_prioritization", png, pdf, source_data, "ready", "Uses regenerated model-faithful CPS/IDWS inputs.")


def top_effect_rows(path: Path, n: int = 8) -> list[dict[str, str]]:
    rows = read_csv(path)
    rows = [row for row in rows if not math.isnan(parse_float(row.get("Cliffs_Delta")))]
    rows.sort(key=lambda row: abs(parse_float(row["Cliffs_Delta"])), reverse=True)
    return rows[:n]


def figure_4(output_root: Path, source_root: Path) -> dict[str, object]:
    tcn_summary = read_csv(ROOT / "docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv")[0]
    cd8_path = TCN_ROOT / "figures/top_markers/top_markers_effect_sizes_T.CD8.csv"
    cd4_path = TCN_ROOT / "figures/top_markers/top_markers_effect_sizes_T.CD4.csv"
    sig_path = TCN_ROOT / "figures/marker_panels/marker_signature_1.csv"
    source_data = source_root / "fig4_tcn_source_data.csv"
    rows: list[dict[str, object]] = []
    rows.append({"panel": "a", "measure": "idws_significant_combinations", "value": tcn_summary["idws_significant_combinations"], "source": "tcn summary"})
    rows.append({"panel": "a", "measure": "signature_idws_rows", "value": tcn_summary["signature_idws_rows"], "source": "tcn summary"})
    for cell_type, path in [("T.CD8", cd8_path), ("T.CD4", cd4_path)]:
        for row in top_effect_rows(path, n=8):
            rows.append(
                {
                    "panel": "b/c",
                    "measure": "marker_effect",
                    "value": row["Cliffs_Delta"],
                    "source": str(path),
                    "cell_type": cell_type,
                    "marker": row["Marker"],
                    "q_value": row["P_Adj_BY"],
                }
            )
    write_csv(source_data, rows, ["panel", "measure", "value", "source", "cell_type", "marker", "q_value"])

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    for ax, label in zip([ax_a, ax_b, ax_c, ax_d], list("abcd")):
        panel_label(ax, label)

    labels = ["IDWS\nTCNs", "Original-label\nTCNs", "IDWS\nsignatures"]
    values = [
        parse_float(tcn_summary["idws_significant_combinations"]),
        parse_float(tcn_summary["original_label_significant_combinations"]),
        parse_float(tcn_summary["signature_idws_rows"]) / 300,
    ]
    ax_a.bar(labels, values, color=[BLUE, GRAY, GREEN], edgecolor=DARK, linewidth=0.5)
    ax_a.set_ylabel("Count; signatures scaled x1/300")
    ax_a.set_title("Model-faithful TCN yield")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    cd8 = top_effect_rows(cd8_path, n=8)
    y = np.arange(len(cd8))
    vals = [parse_float(row["Cliffs_Delta"]) for row in cd8]
    ax_b.barh(y, vals, color=[BLUE if v > 0 else ORANGE for v in vals], edgecolor=DARK, linewidth=0.4)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([f"{row['Marker']} h{row['Hop']}" for row in cd8])
    ax_b.axvline(0, color=DARK, linewidth=0.6)
    ax_b.set_xlabel("Cliff's delta")
    ax_b.set_title("CD8-associated marker effects")
    ax_b.invert_yaxis()

    cd4 = top_effect_rows(cd4_path, n=8)
    y = np.arange(len(cd4))
    vals = [parse_float(row["Cliffs_Delta"]) for row in cd4]
    ax_c.barh(y, vals, color=[BLUE if v > 0 else ORANGE for v in vals], edgecolor=DARK, linewidth=0.4)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([f"{row['Marker']} h{row['Hop']}" for row in cd4])
    ax_c.axvline(0, color=DARK, linewidth=0.6)
    ax_c.set_xlabel("Cliff's delta")
    ax_c.set_title("CD4-associated marker effects")
    ax_c.invert_yaxis()

    sig_rows = read_csv(sig_path)
    heat_rows = sig_rows[:40]
    markers = sorted({row["Marker"] for row in heat_rows})[:10]
    cell_types = sorted({row["Cell_Type"] for row in heat_rows})[:8]
    mat = np.full((len(cell_types), len(markers)), np.nan)
    for row in heat_rows:
        if row["Cell_Type"] in cell_types and row["Marker"] in markers:
            mat[cell_types.index(row["Cell_Type"]), markers.index(row["Marker"])] = parse_float(row["Cliffs_Delta"])
    im = ax_d.imshow(mat, cmap="BrBG", vmin=-0.8, vmax=0.8, aspect="auto")
    ax_d.set_xticks(np.arange(len(markers)))
    ax_d.set_xticklabels(markers, rotation=45, ha="right")
    ax_d.set_yticks(np.arange(len(cell_types)))
    ax_d.set_yticklabels(cell_types)
    ax_d.set_title("Selected TCN marker signature")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02, label="Cliff's delta")

    png, pdf = save_figure(fig, output_root / "images/fig.4.tcn_analysis")
    return figure_record("fig.4.tcn_analysis", png, pdf, source_data, "ready", "TCN figure regenerated from model-faithful CPS summary/effect tables.")


def figure_5(output_root: Path, source_root: Path) -> dict[str, object]:
    source_data = source_root / "fig5_marker_prioritization_source_data.csv"
    required = [
        SPARSE_CCA_ROOT / "marker_weight_norms.csv",
        SPARSE_CCA_ROOT / "marker_program_heatmap_source.csv",
        SPARSE_CCA_ROOT / "local_moran_summary.csv",
        SPARSE_CCA_ROOT / "marker_subset_performance.csv",
    ]
    write_csv(
        source_data,
        [{"artifact": path.name, "path": str(path), "exists": int(path.is_file())} for path in required],
        ["artifact", "path", "exists"],
    )
    ready = all(path.is_file() for path in required)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.9, 1.25, 1.0], width_ratios=[1.1, 1.0, 1.0])
    axes = [
        fig.add_subplot(gs[0, :]),
        fig.add_subplot(gs[1, :2]),
        fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[2, 0]),
        fig.add_subplot(gs[2, 1:]),
    ]
    for ax, label in zip(axes, list("abcde")):
        panel_label(ax, label)
    axes[0].axis("off")
    axes[0].set_title("Sparse CCA marker-prioritization framework")
    axes[0].text(0.10, 0.62, "marker\nspace", ha="center", va="center", color=ORANGE, fontsize=7)
    axes[0].text(0.33, 0.62, "CNE\nspace", ha="center", va="center", color=PURPLE, fontsize=7)
    axes[0].annotate("", xy=(0.27, 0.62), xytext=(0.16, 0.62), arrowprops=dict(arrowstyle="->", color=DARK))
    axes[0].text(0.55, 0.62, "sparse CCA\nprograms", ha="center", va="center", fontsize=7, bbox=dict(fc="white", ec=DARK, lw=0.7))
    axes[0].annotate("", xy=(0.47, 0.62), xytext=(0.39, 0.62), arrowprops=dict(arrowstyle="->", color=DARK))
    axes[0].text(0.80, 0.62, "same-split ROC\n+ Local Moran's I", ha="center", va="center", fontsize=7)
    axes[0].annotate("", xy=(0.72, 0.62), xytext=(0.63, 0.62), arrowprops=dict(arrowstyle="->", color=DARK))
    if not ready:
        for axis, title in zip(axes[1:], ["Ranked marker weights", "Marker programs", "Marker-subset ROC", "Local Moran's I"]):
            axis.axis("off")
            axis.text(0.5, 0.5, f"{title}\nblocked until sparse CCA marker-prioritization packet is complete", ha="center", va="center", fontsize=7)
        png, pdf = save_figure(fig, output_root / "images/fig.5.marker_prioritization")
        return figure_record("fig.5.marker_prioritization", png, pdf, source_data, "blocked", "Sparse CCA marker-prioritization packet incomplete.")

    weights = [row for row in read_csv(SPARSE_CCA_ROOT / "marker_weight_norms.csv") if row["dataset"] == "cosmx"][:35]
    markers = [row["marker"] for row in weights]
    vals = [parse_float(row["weight_norm"]) for row in weights]
    axes[1].scatter(np.arange(len(markers)), vals, color=DARK, s=12)
    axes[1].set_xticks(np.arange(len(markers)))
    axes[1].set_xticklabels(markers, rotation=90)
    axes[1].set_ylabel("Weight norm")
    axes[1].set_title("Ranked CosMx marker weights")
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
    axes[2].set_title("Marker programs")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02, label="CCA weight")
    for row, color in zip(read_csv(SPARSE_CCA_ROOT / "marker_subset_performance.csv"), [PURPLE, GREEN, SKY]):
        axes[3].plot([0, 1], [0, parse_float(row.get("auroc", "0.5"))], color=color, label=f"{row.get('marker_set', 'set')} ({parse_float(row.get('auroc')):.2f})")
    axes[3].plot([0, 1], [0, 1], "--", color=DARK, lw=0.8)
    axes[3].set_xlabel("FPR")
    axes[3].set_ylabel("TPR")
    axes[3].set_title("Same-split marker subset")
    axes[3].legend(frameon=False)
    moran = [row for row in read_csv(SPARSE_CCA_ROOT / "local_moran_summary.csv") if row["dataset"] == "cosmx"][:30]
    x = np.arange(len(moran))
    axes[4].bar(x, [parse_float(row.get("responder_cluster_count")) for row in moran], color=PURPLE, edgecolor=DARK, linewidth=0.35, label="Responder cluster")
    axes[4].bar(x, [parse_float(row.get("nonresponder_cluster_count")) for row in moran], color=SKY, edgecolor=DARK, linewidth=0.35, alpha=0.8, label="Non-responder cluster")
    axes[4].set_xticks(x)
    axes[4].set_xticklabels([row["marker"] for row in moran], rotation=90)
    axes[4].set_ylabel("Significant cells")
    axes[4].set_title("Local Moran's I")
    axes[4].legend(frameon=False)
    png, pdf = save_figure(fig, output_root / "images/fig.5.marker_prioritization")
    return figure_record("fig.5.marker_prioritization", png, pdf, source_data, "ready", "Regenerated from current sparse CCA marker-prioritization packet.")


def figure_6(output_root: Path, source_root: Path) -> dict[str, object]:
    final_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/final_summary.csv")
    other_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/other_datasets_summary.csv")
    baseline_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv")
    op_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv")
    ablation_rows_all = read_csv(ROOT / "docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv")
    source_data = source_root / "fig6_additional_datasets_source_data.csv"
    combined: list[dict[str, object]] = []
    for row in final_rows:
        if row["family"] == "uncertainty_heuristic":
            combined.append({"dataset": "cosmx", "method": "SORBET uncertainty", "metric": "AUROC", "value": row["test_graph_auc_mean"], "source": "final_summary"})
    for row in other_rows:
        combined.append({"dataset": row["dataset"], "method": "SORBET uncertainty", "metric": "AUROC", "value": row["mean_graph_auroc"], "source": "other_datasets_summary"})
        combined.append({"dataset": row["dataset"], "method": "SORBET uncertainty", "metric": "PR-AUC", "value": row["mean_graph_pr_auc"], "source": "other_datasets_summary"})
    for row in baseline_rows:
        combined.append({"dataset": row["dataset"], "method": row["method"], "metric": "AUROC", "value": row["mean_graph_auroc"], "source": "baseline_same_splits_summary"})
        combined.append({"dataset": row["dataset"], "method": row["method"], "metric": "PR-AUC", "value": row["mean_graph_pr_auc"], "source": "baseline_same_splits_summary"})
    for row in ablation_rows_all:
        if row["protocol"] == "full_10x5":
            combined.append(
                {
                    "dataset": row["dataset"],
                    "method": row["model"],
                    "metric": "AUROC",
                    "value": row["mean_graph_auroc"],
                    "source": "reviewer_ablation_summary",
                }
            )
    write_csv(source_data, combined, ["dataset", "method", "metric", "value", "source"])

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.3), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    for ax, label in zip([ax_a, ax_b, ax_c, ax_d], list("abcd")):
        panel_label(ax, label)

    datasets = ["cosmx", "imc", "codex"]
    methods = ["SORBET uncertainty", "Augur", "CITRUS", "Space-GM"]
    colors = {"SORBET uncertainty": BLUE, "Augur": GREEN, "CITRUS": ORANGE, "Space-GM": PURPLE}
    width = 0.18
    x = np.arange(len(datasets))
    auroc_lookup = {(row["dataset"], row["method"]): parse_float(row["value"]) for row in combined if row["metric"] == "AUROC"}
    for idx, method in enumerate(methods):
        vals = [auroc_lookup.get((dataset, method), np.nan) for dataset in datasets]
        ax_a.bar(x + (idx - 1.5) * width, vals, width, label=method, color=colors[method], edgecolor=DARK, linewidth=0.35)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([pretty_dataset(d) for d in datasets])
    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.45, 0.9)
    ax_a.set_title("Same-split classifier comparison")
    ax_a.legend(ncol=2, frameon=False, fontsize=5.5)
    ax_a.grid(axis="y", alpha=0.2)

    pr_lookup = {(row["dataset"], row["method"]): parse_float(row["value"]) for row in combined if row["metric"] == "PR-AUC"}
    for idx, method in enumerate(methods):
        vals = [pr_lookup.get((dataset, method), np.nan) for dataset in datasets]
        ax_b.bar(x + (idx - 1.5) * width, vals, width, color=colors[method], edgecolor=DARK, linewidth=0.35)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([pretty_dataset(d) for d in datasets])
    ax_b.set_ylabel("PR-AUC")
    ax_b.set_ylim(0.45, 0.9)
    ax_b.set_title("Precision-recall performance")
    ax_b.grid(axis="y", alpha=0.2)

    op = [row for row in op_rows if row["threshold_strategy"] == "youden_test_descriptive" and row["method"] == "SORBET uncertainty"]
    op_datasets = [pretty_dataset(row["dataset"]) for row in op]
    sens = [parse_float(row["mean_sensitivity"]) for row in op]
    spec = [parse_float(row["mean_specificity"]) for row in op]
    x2 = np.arange(len(op_datasets))
    ax_c.bar(x2 - 0.14, sens, 0.28, label="Sensitivity", color=SKY, edgecolor=DARK, linewidth=0.35)
    ax_c.bar(x2 + 0.14, spec, 0.28, label="Specificity", color=ORANGE, edgecolor=DARK, linewidth=0.35)
    ax_c.set_xticks(x2)
    ax_c.set_xticklabels(op_datasets)
    ax_c.set_ylim(0, 1)
    ax_c.set_ylabel("Rate")
    ax_c.set_title("SORBET operating-point summary")
    ax_c.legend(frameon=False)
    ax_c.grid(axis="y", alpha=0.2)

    ablation_rows = [
        row
        for row in ablation_rows_all
        if row["protocol"] == "full_10x5" and row["dataset"] in {"imc", "codex"}
    ]
    condition_order = [
        ("default", "Default"),
        ("k5", "k=5"),
        ("k15", "k=15"),
        ("ms25", "MS=25"),
        ("ms100", "MS=100"),
        ("overlap2", "SO=2"),
        ("marker_alt", "Alt\nmarker"),
        ("whole_graph", "Whole\ngraph"),
        ("readout_global_mean", "Mean\nreadout"),
        ("readout_global_max", "Max\nreadout"),
        ("permuted_labels", "Perm.\nlabels"),
    ]
    default_lookup = {row["dataset"]: parse_float(row["mean_graph_auroc"]) for row in other_rows}
    heat = np.full((2, len(condition_order)), np.nan)
    row_labels = ["IMC", "CODEX"]
    dataset_order = ["imc", "codex"]
    for row_idx, dataset in enumerate(dataset_order):
        heat[row_idx, 0] = default_lookup.get(dataset, np.nan)
    for row in ablation_rows:
        model = row["model"].replace("uncertainty_heuristic_", "")
        condition_idx = {key: idx for idx, (key, _) in enumerate(condition_order)}.get(model)
        if condition_idx is not None:
            heat[dataset_order.index(row["dataset"]), condition_idx] = parse_float(row["mean_graph_auroc"])
    im = ax_d.imshow(heat, cmap="viridis", vmin=0.45, vmax=0.82, aspect="auto")
    ax_d.set_xticks(np.arange(len(condition_order)))
    ax_d.set_xticklabels([label for _, label in condition_order], rotation=45, ha="right")
    ax_d.set_yticks(np.arange(len(row_labels)))
    ax_d.set_yticklabels(row_labels)
    ax_d.set_title("Full 10 x 5 sensitivity and ablations")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02, label="AUROC")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            if not math.isnan(heat[i, j]):
                ax_d.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if heat[i, j] < 0.68 else "black")
    for ax in [ax_a, ax_b, ax_c]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    png, pdf = save_figure(fig, output_root / "images/fig.6.additional_datasets")
    return figure_record("fig.6.additional_datasets", png, pdf, source_data, "ready", "Additional datasets and full 10 x 5 reviewer sensitivity/ablation sweep.")


def supp_tcell(output_root: Path, source_root: Path) -> dict[str, object]:
    summary_paths = [
        ROOT / "docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv",
        ROOT / "docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv",
    ]
    source_data = source_root / "sfig8_tcell_analysis_sources.csv"
    write_csv(source_data, [{"path": str(path)} for path in summary_paths + [TCELL_PANEL]], ["path"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    panel_label(ax, "a")
    show_image(ax, TCELL_PANEL, "T-cell/MHC marker-proximity associations across datasets", max_side=2100)
    png, pdf = save_figure(fig, output_root / "images/sfig.8.tcell_analysis")
    return figure_record("sfig.8.tcell_analysis", png, pdf, source_data, "ready", "Association-only T-cell-style panel.")


def supp_mislabeling(output_root: Path, source_root: Path) -> dict[str, object]:
    packet = FIGURE_PACKET / "explainability/cosmx"
    paths = [
        packet / "pca_mislabeling_propensity.png",
        packet / "pca_mislabeling_top5_biplot.png",
    ]
    source_data = source_root / "sfig9_pca_mislabeling_sources.csv"
    write_csv(source_data, [{"panel": chr(ord("a") + idx), "path": str(path)} for idx, path in enumerate(paths)], ["panel", "path"])
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(2)]
    for ax, label, path, title in zip(axes, ["a", "b"], paths, ["Propensity PCA", "Top-marker biplot"]):
        panel_label(ax, label)
        show_image(ax, path, title, max_side=1600)
    png, pdf = save_figure(fig, output_root / "images/sfig.9.pca_center")
    return figure_record("sfig.9.pca_center", png, pdf, source_data, "ready", "CosMx PCA/mislabeling outputs from model-faithful CPS packet.")


def supp_calibration(output_root: Path, source_root: Path) -> dict[str, object]:
    op_rows = read_csv(ROOT / "docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv")
    source_data = source_root / "sfig1_model_calibration_source_data.csv"
    write_csv(source_data, op_rows, list(op_rows[0].keys()))
    rows = [row for row in op_rows if row["threshold_strategy"] == "fixed_0.5"]
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    labels = [f"{pretty_dataset(row['dataset'])}\n{row['method']}" for row in rows if row["method"] == "SORBET uncertainty"]
    brier = [parse_float(row["mean_brier"]) for row in rows if row["method"] == "SORBET uncertainty"]
    ece = [parse_float(row["mean_ece_10bin"]) for row in rows if row["method"] == "SORBET uncertainty"]
    ax_a.bar(labels, brier, color=BLUE, edgecolor=DARK, linewidth=0.4)
    ax_a.set_xticks(np.arange(len(labels)))
    ax_a.set_ylabel("Brier score")
    ax_a.set_title("SORBET calibration")
    ax_a.set_xticklabels(labels, rotation=25, ha="right")
    ax_b.bar(labels, ece, color=ORANGE, edgecolor=DARK, linewidth=0.4)
    ax_b.set_xticks(np.arange(len(labels)))
    ax_b.set_ylabel("ECE, 10 bins")
    ax_b.set_title("Expected calibration error")
    ax_b.set_xticklabels(labels, rotation=25, ha="right")
    for ax in [ax_a, ax_b]:
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    png, pdf = save_figure(fig, output_root / "images/sfig.1.model_calibration")
    return figure_record("sfig.1.model_calibration", png, pdf, source_data, "ready", "Calibration summary from operating-point metrics.")


def figure_record(figure_id: str, png: Path, pdf: Path, source_data: Path, status: str, notes: str) -> dict[str, object]:
    return {
        "figure_id": figure_id,
        "png": str(png),
        "pdf": str(pdf),
        "source_data": str(source_data),
        "png_sha256": sha256_file(png),
        "pdf_sha256": sha256_file(pdf),
        "status": status,
        "notes": notes,
    }


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = ["figure_id", "png", "pdf", "source_data", "png_sha256", "pdf_sha256", "status", "notes"]
    write_csv(path, rows, fieldnames)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--repo-manifest",
        default=ROOT / "docs/external_top_models_repro/manifests/nature_ready_figure_manifest_20260521.csv",
        type=Path,
    )
    parser.add_argument("--allow-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_style()
    output_root = args.output_root.resolve()
    if output_root.exists() and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing Nature-ready figure root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    source_root = output_root / "source_data"
    records = [
        figure_1(output_root, source_root),
        figure_3(output_root, source_root),
        figure_4(output_root, source_root),
        figure_5(output_root, source_root),
        figure_6(output_root, source_root),
        supp_calibration(output_root, source_root),
        supp_tcell(output_root, source_root),
        supp_mislabeling(output_root, source_root),
    ]
    write_manifest(output_root / "nature_ready_figure_manifest.csv", records)
    write_manifest(args.repo_manifest, records)
    print(f"Nature-ready figure packet written to {output_root}")
    print(f"Manifest written to {args.repo_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
