#!/usr/bin/env python3
"""Print safe, non-overwriting submission command templates."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Iterable, List


FAMILIES = ("subgraph_attention", "uncertainty_heuristic", "dispersion_shrinkage")
OTHER_DATASETS = {
    "imc": {
        "graphs_dir": "/workspace/data/IMC/graphs",
        "subgraph_masks": "/workspace/data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "normalization_key": "spanorm_to_range",
    },
    "codex": {
        "graphs_dir": "/workspace/data/CODEX/graphs",
        "subgraph_masks": "/workspace/data/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p",
        "normalization_key": "spanorm_to_range",
    },
}


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def docker_prefix(repo_root: Path, image: str) -> List[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=16g",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        "-e",
        "NUMBA_CACHE_DIR=/tmp/numba-cache",
        "-v",
        f"{repo_root}:/workspace",
        "-w",
        "/workspace",
        image,
    ]


def shell_join(parts: Iterable[str]) -> str:
    escaped = []
    for part in parts:
        if part.replace("/", "").replace(".", "").replace("_", "").replace("-", "").replace(":", "").isalnum():
            escaped.append(part)
        else:
            escaped.append("'" + part.replace("'", "'\"'\"'") + "'")
    return " ".join(escaped)


def reproduce_top_models(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing output root: {output_root}")
    repo_root = Path(args.repo_root).resolve()
    print(f"# Reproduce top models into a new output root: {output_root}")
    print("# These commands are intentionally printed, not executed, by this target.")
    print("# Create/copy repeat_* split JSONs from docs/external_top_models_repro/splits before running.")
    print()
    print(f"mkdir -p {shell_join([str(output_root)])}")
    print(f"cp -R docs/external_top_models_repro/splits/repeat_* {shell_join([str(output_root)])}/")
    for family in FAMILIES:
        for repeat in range(10):
            cmd = docker_prefix(repo_root, args.docker_image) + [
                "python",
                "scripts/run_baseline_export_perf.py",
                "--graphs_dir",
                "/workspace/data/CosMx/graphs",
                "--output_dir",
                f"/workspace/{output_root}",
                "--subgraph_masks",
                "/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p",
                "--normalization_key",
                "spanorm_to_range",
                "--params_file",
                f"/workspace/docs/external_top_models_repro/search_spaces/final/{family}.json",
                "--output_dirname",
                f"{family}_final",
                "--repeat",
                str(repeat),
                "--splits",
                "0,1,2,3,4",
                "--stage2_readout",
                "none",
                "--fixed_config",
                f"/workspace/docs/external_top_models_repro/selected_configs/{family}.json",
                "--no_validation",
            ]
            print(shell_join(cmd))


def generate_paper_figures(args: argparse.Namespace) -> None:
    output_root = Path(args.figure_output_root)
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing figure output root: {output_root}")
    print(f"# Paper figure command surface. Suggested output root: {output_root}")
    print("# Figure generation is not executed here because several manuscript inputs are not in this repo.")
    print("# See docs/FIGURE_DELIVERABLES_STATUS.md for status and blockers.")
    commands = [
        "python scripts/1_2_plot_cv_summary.py",
        "python scripts/2_2_plot_cell_subgraph_embeddings.py",
        "python scripts/3_1_plot_idws_embeddings.py",
        "python scripts/3_2_plot_idws_cell_plots.py",
        "python scripts/3_3_sub_pca_mislabelling.py",
        "python scripts/3_3_sub_tcell_analysis.py",
        "python scripts/5_1_fit_sparse_cca_cv.py",
        "python scripts/5_2_fit_sparse_cca_combined.py",
        "python scripts/4_tcn_analysis_combined_script.py",
    ]
    for command in commands:
        print(command)


def run_other_datasets(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing output root: {output_root}")
    repo_root = Path(args.repo_root).resolve()
    family = args.family
    print(f"# Other-dataset command surface for promoted family: {family}")
    print(f"# Suggested non-overwriting output root: {output_root}")
    print("# These commands are intentionally printed, not executed, by this target.")
    print("# They require dataset graph files and dataset-specific masks to exist first.")
    print()
    for dataset, cfg in OTHER_DATASETS.items():
        print(f"# {dataset.upper()}")
        print(f"mkdir -p {shell_join([str(output_root / dataset)])}")
        for repeat in range(10):
            cmd = docker_prefix(repo_root, args.docker_image) + [
                "python",
                "scripts/run_baseline_export_perf.py",
                "--graphs_dir",
                cfg["graphs_dir"],
                "--output_dir",
                f"/workspace/{output_root}/{dataset}",
                "--subgraph_masks",
                cfg["subgraph_masks"],
                "--normalization_key",
                cfg["normalization_key"],
                "--params_file",
                f"/workspace/docs/external_top_models_repro/search_spaces/final/{family}.json",
                "--output_dirname",
                f"{family}_final",
                "--repeat",
                str(repeat),
                "--splits",
                "0,1,2,3,4",
                "--stage2_readout",
                "none",
                "--fixed_config",
                f"/workspace/docs/external_top_models_repro/selected_configs/{family}.json",
                "--no_validation",
            ]
            print(shell_join(cmd))


def submission_audit(args: argparse.Namespace) -> None:
    print("Submission audit entry points:")
    print("- make validate-submission-artifacts")
    print("- make summarize-top-models")
    print("- make run-other-datasets")
    print("- make run-promoted-other-datasets")
    print("- make summarize-other-datasets")
    print("- make summarize-promoted-other-datasets")
    print("- make inventory-shared-assets")
    print("- make regenerate-figures")
    print("- make reviewer-ablation-status")
    print("- docs/SUBMISSION_REQUIREMENTS.md")
    print("- docs/SOURCE_OF_TRUTH_MODEL_SEARCH_10X5_DOCKER.md")
    print("- docs/MODEL_PROMOTION_DECISION.md")
    print("- docs/SHARED_STORAGE_ASSET_INVENTORY.md")
    print("- docs/ARTIFACT_STORAGE_POLICY.md")
    print("- docs/OTHER_DATASETS_RUN_PLAN.md")
    print("- docs/OTHER_DATASETS_RESULTS.md")
    print("- docs/LEAKAGE_AND_PROTOCOL_AUDIT.md")
    print("- docs/MANUSCRIPT_PROTOCOL_CORRECTIONS.md")
    print("- docs/REVIEWER_ABLATION_STATUS.md")
    print("- docs/FIGURE_DELIVERABLES_STATUS.md")
    print("- docs/SUBMISSION_READY_AUDIT_REPORT.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--docker-image", default="sorbet:latest")
    subparsers = parser.add_subparsers(dest="command", required=True)

    reproduce = subparsers.add_parser("reproduce-top-models")
    reproduce.add_argument("--output-root", default=f"outputs/model_search_10x5_docker_repro_{timestamp()}")
    reproduce.set_defaults(func=reproduce_top_models)

    figures = subparsers.add_parser("generate-paper-figures")
    figures.add_argument("--figure-output-root", default=f"submission_artifacts/paper_figures_{timestamp()}")
    figures.set_defaults(func=generate_paper_figures)

    other = subparsers.add_parser("run-other-datasets")
    other.add_argument("--output-root", default=f"outputs/submission_uncertainty_heuristic_other_datasets_{timestamp()}")
    other.add_argument("--family", default="uncertainty_heuristic", choices=FAMILIES)
    other.set_defaults(func=run_other_datasets)

    audit = subparsers.add_parser("submission-audit")
    audit.set_defaults(func=submission_audit)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
