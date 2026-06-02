#!/usr/bin/env python3
"""Assemble submission figure inputs for the promoted uncertainty model.

The historical plotting scripts save PNG bytes without filename extensions.
This script creates a clean, manuscript-facing figure packet with explicit
`.png` filenames, performance summary plots, and a checksum manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_EXPLAINABILITY_ROOT = (
    DEFAULT_STAGE_ROOT / "explainability_runs" / "promoted_uncertainty_heuristic_dataset_norm_001"
)
DEFAULT_MODEL_FAITHFUL_EXPLAINABILITY_ROOT = (
    DEFAULT_STAGE_ROOT / "explainability_runs" / "promoted_uncertainty_heuristic_model_faithful_idws_20260516_001"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["artifact_id", "role", "source", "output", "sha256", "status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record_artifact(rows: list[dict[str, str]], artifact_id: str, role: str, source: Path, output: Path) -> None:
    rows.append(
        {
            "artifact_id": artifact_id,
            "role": role,
            "source": str(source),
            "output": str(output),
            "sha256": sha256_file(output),
            "status": "generated",
        }
    )


def copy_png_like(rows: list[dict[str, str]], artifact_id: str, role: str, source: Path, output: Path) -> None:
    if not source.is_file():
        rows.append(
            {
                "artifact_id": artifact_id,
                "role": role,
                "source": str(source),
                "output": str(output),
                "sha256": "",
                "status": "missing_source",
            }
        )
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    record_artifact(rows, artifact_id, role, source, output)


def plot_cosmx_promoted_vs_baselines(rows: list[dict[str, str]], output_root: Path) -> None:
    sorbet_source = ROOT / "docs/external_top_models_repro/metrics/final_summary.csv"
    baseline_source = ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv"
    labels = ["SORBET"]
    values: list[float] = []
    for row in read_csv(sorbet_source):
        if row["family"] == "uncertainty_heuristic":
            values.append(float(row["test_graph_auc_mean"]))
            break
    for row in read_csv(baseline_source):
        if row["dataset"] == "cosmx":
            labels.append(row["method"])
            values.append(float(row["mean_graph_auroc"]))
    colors = ["#0072B2", "#009E73", "#E69F00", "#CC79A7"][: len(labels)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(labels, values, color=colors, edgecolor="#222222", linewidth=0.6)
    ax.set_ylim(0.55, 0.86)
    ax.set_ylabel("Mean held-out graph AUROC")
    ax.set_title("CosMx promoted SORBET and same-split baselines")
    ax.tick_params(axis="x", rotation=20)
    for idx, value in enumerate(values):
        ax.text(idx, value + 0.003, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.text(0, values[0] - 0.018, "promoted", ha="center", va="top", fontsize=9, color="white")
    fig.tight_layout()
    output = output_root / "performance" / "cosmx_promoted_sorbet_vs_baselines.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    record_artifact(rows, "cosmx_promoted_sorbet_vs_baselines", "performance", baseline_source, output)


def plot_dataset_baseline_summary(rows: list[dict[str, str]], output_root: Path) -> None:
    sorbet_source = ROOT / "docs/external_top_models_repro/metrics/other_datasets_summary.csv"
    baseline_source = ROOT / "docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv"
    final_source = ROOT / "docs/external_top_models_repro/metrics/final_summary.csv"

    values: dict[str, dict[str, float]] = {"cosmx": {}, "imc": {}, "codex": {}}
    for row in read_csv(final_source):
        if row["family"] == "uncertainty_heuristic":
            values["cosmx"]["SORBET"] = float(row["test_graph_auc_mean"])
    for row in read_csv(sorbet_source):
        values[row["dataset"]]["SORBET"] = float(row["mean_graph_auroc"])
    for row in read_csv(baseline_source):
        values[row["dataset"]][row["method"]] = float(row["mean_graph_auroc"])

    methods = ["SORBET", "Augur", "CITRUS", "Space-GM"]
    colors = {
        "SORBET": "#0072B2",
        "Augur": "#4c956c",
        "CITRUS": "#d08c60",
        "Space-GM": "#7a6f9b",
    }
    datasets = ["cosmx", "imc", "codex"]
    width = 0.18
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x_positions = list(range(len(datasets)))
    for method_idx, method in enumerate(methods):
        offsets = [x + (method_idx - 1.5) * width for x in x_positions]
        method_values = [values[dataset].get(method, float("nan")) for dataset in datasets]
        ax.bar(offsets, method_values, width=width, color=colors[method], label=method, edgecolor="#222222", linewidth=0.4)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([dataset.upper() if dataset != "cosmx" else "CosMx" for dataset in datasets])
    ax.set_ylim(0.55, 0.88)
    ax.set_ylabel("Mean graph AUROC")
    ax.set_title("Promoted SORBET model and same-split baselines")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    output = output_root / "performance" / "promoted_sorbet_vs_same_split_baselines.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    record_artifact(rows, "promoted_sorbet_vs_same_split_baselines", "performance", baseline_source, output)


def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.is_file():
            return path
    return paths[0]


def copy_explainability_outputs(
    rows: list[dict[str, str]],
    explainability_root: Path,
    output_root: Path,
    embedding_plot_root: Path | None = None,
) -> None:
    if embedding_plot_root is None:
        embedding_plot_root = explainability_root
    named_plots = {
        "cell_niche_umap_k_10": "cell_niche_umap_k10.png",
        "subgraph_umap_k_10": "subgraph_umap_k10.png",
        "idws_umap_3.0": "idws_umap_p3.png",
        "idw_scores_positive_subset": "idw_scores_positive_subset.png",
        "idw_scores_negative_subset": "idw_scores_negative_subset.png",
    }
    for dataset in ("cosmx", "imc", "codex"):
        plot_dir = explainability_root / dataset / "plots"
        for source_name, output_name in named_plots.items():
            source_root = embedding_plot_root if source_name.startswith(("cell_niche_", "subgraph_")) else explainability_root
            source = first_existing(
                [
                    source_root / dataset / "plots" / source_name,
                    explainability_root / dataset / "plots" / source_name,
                    embedding_plot_root / dataset / "plots" / source_name,
                ]
            )
            copy_png_like(
                rows,
                f"{dataset}_{source_name}",
                f"{dataset}_explainability",
                source,
                output_root / "explainability" / dataset / output_name,
            )
        per_graph_dir = plot_dir / "per_graph"
        if per_graph_dir.is_dir():
            for source in sorted(path for path in per_graph_dir.iterdir() if path.is_file()):
                copy_png_like(
                    rows,
                    f"{dataset}_per_graph_{source.name}",
                    f"{dataset}_per_graph",
                    source,
                    output_root / "explainability" / dataset / "per_graph" / f"{source.name}.png",
                )

    cosmx_downstream = {
        "idws_nonmatched_center_cell_pca12_propensity.png": "pca_mislabeling_propensity.png",
        "idws_nonmatched_center_cell_pca12_propensity.svg": "pca_mislabeling_propensity.svg",
        "idws_nonmatched_center_cell_top_5_pca_biplot.png": "pca_mislabeling_top5_biplot.png",
        "idws_nonmatched_center_cell_top_5_pca_biplot.svg": "pca_mislabeling_top5_biplot.svg",
    }
    cosmx_plot_dir = explainability_root / "cosmx" / "plots"
    for source_name, output_name in cosmx_downstream.items():
        copy_png_like(
            rows,
            f"cosmx_{source_name}",
            "cosmx_mislabeling_pca",
            cosmx_plot_dir / source_name,
            output_root / "explainability" / "cosmx" / output_name,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explainability-root", default=str(DEFAULT_MODEL_FAITHFUL_EXPLAINABILITY_ROOT))
    parser.add_argument("--embedding-plot-root", default=str(DEFAULT_EXPLAINABILITY_ROOT))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--repo-manifest",
        default=str(ROOT / "docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv"),
    )
    parser.add_argument("--allow-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    if output_root.exists() and not args.allow_existing:
        raise SystemExit(f"Refusing to overwrite existing figure packet: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    plot_cosmx_promoted_vs_baselines(rows, output_root)
    plot_dataset_baseline_summary(rows, output_root)
    copy_explainability_outputs(rows, Path(args.explainability_root), output_root, Path(args.embedding_plot_root))

    write_manifest(output_root / "figure_packet_manifest.csv", rows)
    write_manifest(Path(args.repo_manifest), rows)
    print(f"Figure packet written to {output_root}")
    print(f"Manifest written to {args.repo_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
