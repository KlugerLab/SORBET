#!/usr/bin/env python3
"""Print safe, non-overwriting submission command templates."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
from typing import Iterable, List


FAMILIES = ("subgraph_attention", "uncertainty_heuristic", "dispersion_shrinkage")
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_REGENERATED_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
OTHER_DATASETS = {
    "imc": {
        "display_name": "IMC",
        "raw_dir": "/banach1/joe/projects/SORBET/data/IMC/raw_data",
        "graphs_rel": "IMC/graphs",
        "masks_rel": "IMC/subgraph_masks",
        "mask_name": "microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "normalization_key": "z-normalize",
        "marker": "Cell_148Nd_PANCK",
        "preprocess_script": "scripts/0_preprocess_imc_nsclc.py",
    },
    "codex": {
        "display_name": "CODEX",
        "raw_dir": "/banach1/joe/projects/SORBET/data/CODEX/raw_data",
        "graphs_rel": "CODEX/graphs",
        "masks_rel": "CODEX/subgraph_masks",
        "mask_name": "microenvironment_Cytokeratin_10_50_0.p",
        "normalization_key": "to-range",
        "marker": "Cytokeratin",
        "preprocess_script": "scripts/0_preprocess_codex_crc.py",
    },
}


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def docker_prefix(
    repo_root: Path,
    image: str,
    stage_root: Path | None = None,
    extra_mounts: Iterable[tuple[Path, str, str | None]] = (),
) -> List[str]:
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=16g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "PYTHONPATH=/workspace",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        "-e",
        "NUMBA_CACHE_DIR=/tmp/numba-cache",
        "-v",
        f"{repo_root}:/workspace",
        "-v",
        "/banach1:/banach1",
        "-w",
        "/workspace",
    ]
    if stage_root is not None:
        cmd.extend(["-v", f"{stage_root}:/submission_ready_20260428"])
    for host_path, container_path, mode in extra_mounts:
        mount = f"{host_path}:{container_path}"
        if mode:
            mount = f"{mount}:{mode}"
        cmd.extend(["-v", mount])
    cmd.append(image)
    return cmd


def container_stage_path(path: Path, stage_root: Path) -> str:
    return "/submission_ready_20260428/" + str(path.resolve().relative_to(stage_root.resolve()))


def shell_join(parts: Iterable[str]) -> str:
    escaped = []
    for part in parts:
        if part.replace("/", "").replace(".", "").replace("_", "").replace("-", "").replace(":", "").replace("=", "").isalnum():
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


def regenerate_dataset_artifacts(args: argparse.Namespace) -> None:
    artifact_root = Path(args.artifact_root)
    if artifact_root.exists() and not args.allow_existing:
        print(f"# Regenerated artifact root already exists: {artifact_root}")
        print("# Dry-run commands are still printed. Do not execute them against an existing root unless intentionally resuming.")
        print()
    print(f"# Regenerate dataset artifacts from raw inputs into: {artifact_root}")
    print("# These commands are intentionally printed, not executed, by this target.")
    print("# Reference graphs/masks under /banach1/joe/projects/SORBET are comparison targets only.")
    print()
    repo_root = Path(args.repo_root).resolve()
    stage_root = artifact_root.resolve().parent
    reference_data_root = Path("/banach1/joe/projects/SORBET/data")
    docker_base = docker_prefix(
        repo_root,
        args.docker_image,
        stage_root=stage_root,
        extra_mounts=((reference_data_root, "/reference_data", "ro"),),
    )
    docker_workspace_only = docker_prefix(repo_root, args.docker_image, stage_root=stage_root)
    for cfg in OTHER_DATASETS.values():
        graphs_dir = artifact_root / cfg["graphs_rel"]
        masks_dir = artifact_root / cfg["masks_rel"]
        print(f"mkdir -p {shell_join([str(graphs_dir), str(masks_dir)])}")
        print(shell_join(docker_base + [
            "python",
            cfg["preprocess_script"],
            "--processed_data_dir",
            f"/reference_data/{'IMC' if cfg['display_name'] == 'IMC' else 'CODEX'}/raw_data",
            "--output_data_dir",
            container_stage_path(graphs_dir, stage_root),
        ]))
        print()
    print(shell_join(docker_workspace_only + [
        "python",
        "scripts/0_1_preprocess_subgraph_extraction.py",
        "--skip_cosmx",
        "--imc_graphs_dir",
        container_stage_path(artifact_root / OTHER_DATASETS["imc"]["graphs_rel"], stage_root),
        "--imc_masks_dir",
        container_stage_path(artifact_root / OTHER_DATASETS["imc"]["masks_rel"], stage_root),
        "--codex_graphs_dir",
        container_stage_path(artifact_root / OTHER_DATASETS["codex"]["graphs_rel"], stage_root),
        "--codex_masks_dir",
        container_stage_path(artifact_root / OTHER_DATASETS["codex"]["masks_rel"], stage_root),
    ]))
    print(shell_join(docker_workspace_only + [
        "python",
        "scripts/0_1_preprocess_subgraph_extraction.py",
        "--skip_imc",
        "--skip_codex",
        "--cosmx_graphs_dir",
        "data/CosMx/graphs",
        "--cosmx_masks_dir",
        container_stage_path(artifact_root / "CosMx" / "subgraph_masks", stage_root),
    ]))
    print(shell_join([
        "python",
        "scripts/validate_other_dataset_inputs.py",
        "--scope",
        "regenerated",
        "--artifact-root",
        str(artifact_root),
        "--write-manifest",
        "docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv",
    ]))
    print("# Compare regenerated CosMx fixed mask with official source-of-truth SHA256:")
    print(shell_join([
        "sha256sum",
        str(artifact_root / "CosMx" / "subgraph_masks" / "microenvironment_Mean.S100B_10_50_0.p"),
    ]))


def generate_paper_figures(args: argparse.Namespace) -> None:
    output_root = Path(args.figure_output_root)
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing figure output root: {output_root}")
    print(f"# Paper figure command surface. Suggested output root: {output_root}")
    print("# Figure generation is not executed here. Use regenerated artifacts as inputs once validators pass.")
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
    artifact_root = Path(args.artifact_root).resolve()
    stage_root = Path(args.stage_root).resolve()
    family = args.family
    print(f"# Other-dataset command surface for promoted family: {family}")
    print(f"# Suggested non-overwriting output root: {output_root}")
    print("# These commands are intentionally printed, not executed, by this target.")
    print("# They require regenerated dataset graph files and dataset-specific masks to exist first.")
    print()
    print(shell_join([
        "python",
        "scripts/validate_other_dataset_inputs.py",
        "--scope",
        "regenerated",
        "--artifact-root",
        str(artifact_root),
    ]))
    for dataset, cfg in OTHER_DATASETS.items():
        print(f"# {dataset.upper()}")
        repeat_range = range(1) if args.smoke else range(10)
        splits = "0" if args.smoke else "0,1,2,3,4"
        print(f"mkdir -p {shell_join([str(output_root / dataset)])}")
        print(shell_join([
            "python",
            "scripts/create_dataset_splits.py",
            "--graphs-dir",
            str(artifact_root / cfg["graphs_rel"]),
            "--output-dir",
            str(output_root / dataset),
            "--n-repeats",
            str(len(repeat_range)),
            "--n-folds",
            "5",
            "--seed-base",
            "42",
        ]))
        for repeat in repeat_range:
            graphs_dir = artifact_root / cfg["graphs_rel"]
            mask_path = artifact_root / cfg["masks_rel"] / cfg["mask_name"]
            cmd = docker_prefix(repo_root, args.docker_image, stage_root=stage_root) + [
                "python",
                "scripts/run_baseline_export_perf.py",
                "--graphs_dir",
                container_stage_path(graphs_dir, stage_root),
                "--output_dir",
                container_stage_path(output_root / dataset, stage_root),
                "--subgraph_masks",
                container_stage_path(mask_path, stage_root),
                "--normalization_key",
                cfg["normalization_key"],
                "--params_file",
                f"/workspace/docs/external_top_models_repro/search_spaces/final/{family}.json",
                "--output_dirname",
                f"{family}_final",
                "--repeat",
                str(repeat),
                "--splits",
                splits,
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
    print("- make run-promoted-other-datasets-smoke")
    print("- make run-promoted-other-datasets-full")
    print("- make summarize-other-datasets")
    print("- make summarize-promoted-other-datasets")
    print("- make run-promoted-explainability")
    print("- make run-model-faithful-explainability-smoke")
    print("- make run-model-faithful-explainability")
    print("- make validate-cell-typing-inputs")
    print("- make select-idws-p")
    print("- make run-tcn-analysis")
    print("- make summarize-tcn-analysis")
    print("- make create-reviewer-ablation-masks")
    print("- make run-reviewer-ablation-smoke")
    print("- make run-reviewer-ablation-full")
    print("- make run-reviewer-ablation-whole-graph-smoke")
    print("- make run-reviewer-ablation-permutation-smoke")
    print("- make run-reviewer-ablation-readout-mean-smoke")
    print("- make run-reviewer-ablation-readout-max-smoke")
    print("- make summarize-reviewer-ablations")
    print("- make inventory-shared-assets")
    print("- make inventory-all-references")
    print("- make regenerate-dataset-artifacts")
    print("- make validate-regenerated-artifacts")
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
    print("- docs/MODEL_FAITHFUL_EXPLAINABILITY_RERUN_20260516.md")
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
    figures.add_argument("--figure-output-root", default=str(DEFAULT_STAGE_ROOT / "paper_figures" / timestamp()))
    figures.set_defaults(func=generate_paper_figures)

    regenerate = subparsers.add_parser("regenerate-dataset-artifacts")
    regenerate.add_argument("--artifact-root", default=str(DEFAULT_REGENERATED_ARTIFACT_ROOT))
    regenerate.add_argument("--allow-existing", action="store_true")
    regenerate.set_defaults(func=regenerate_dataset_artifacts)

    other = subparsers.add_parser("run-other-datasets")
    other.add_argument(
        "--output-root",
        default=str(DEFAULT_STAGE_ROOT / "other_dataset_runs" / f"submission_uncertainty_heuristic_other_datasets_{timestamp()}"),
    )
    other.add_argument("--artifact-root", default=str(DEFAULT_REGENERATED_ARTIFACT_ROOT))
    other.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    other.add_argument("--family", default="uncertainty_heuristic", choices=FAMILIES)
    other.add_argument("--smoke", action="store_true")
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
