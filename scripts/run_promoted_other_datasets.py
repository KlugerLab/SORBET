#!/usr/bin/env python3
"""Run promoted SORBET model on regenerated IMC/CODEX artifacts.

Default behavior is dry-run. Use --execute to create splits and launch Docker
jobs. Outputs are non-overwriting unless --resume is supplied.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
FAMILIES = ("subgraph_attention", "uncertainty_heuristic", "dispersion_shrinkage")
DATASETS = {
    "imc": {
        "graphs_rel": "IMC/graphs",
        "masks_rel": "IMC/subgraph_masks",
        "mask_name": "microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "normalization_key": "z-normalize",
        "marker": "Cell_148Nd_PANCK",
    },
    "codex": {
        "graphs_rel": "CODEX/graphs",
        "masks_rel": "CODEX/subgraph_masks",
        "mask_name": "microenvironment_Cytokeratin_10_50_0.p",
        "normalization_key": "to-range",
        "marker": "Cytokeratin",
    },
}


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def quote(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def stage_path(path: Path, stage_root: Path) -> str:
    return "/submission_ready_20260428/" + str(path.resolve().relative_to(stage_root.resolve()))


def split_command(dataset: str, graphs_dir: Path, output_dir: Path, n_repeats: int, resume: bool) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/create_dataset_splits.py",
        "--graphs-dir",
        str(graphs_dir),
        "--output-dir",
        str(output_dir / dataset),
        "--n-repeats",
        str(n_repeats),
        "--n-folds",
        "5",
        "--seed-base",
        "42",
    ]
    if resume:
        cmd.append("--allow-existing")
    return cmd


def copy_splits(args: argparse.Namespace, dataset: str, repeat: int) -> None:
    src = Path(args.split_source_root) / dataset / f"repeat_{repeat}"
    dst = Path(args.output_root) / dataset / f"repeat_{repeat}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("data_split.json", "data_split_no_val.json"):
        src_path = src / name
        dst_path = dst / name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing split source: {src_path}")
        if dst_path.exists():
            if dst_path.read_bytes() != src_path.read_bytes():
                raise FileExistsError(f"Existing split differs from source: {dst_path}")
            continue
        shutil.copy2(src_path, dst_path)


def docker_command(
    args: argparse.Namespace,
    dataset: str,
    repeat: int,
    splits: str,
    gpu: str,
) -> list[str]:
    stage_root = Path(args.stage_root).resolve()
    artifact_root = Path(args.artifact_root).resolve()
    output_root = Path(args.output_root).resolve()
    cfg = DATASETS[dataset]
    graphs_dir = artifact_root / cfg["graphs_rel"]
    mask_overrides = parse_dataset_paths(args.mask_override)
    mask_path = mask_overrides.get(dataset, artifact_root / cfg["masks_rel"] / cfg["mask_name"])
    output_dirname = args.output_dirname
    if output_dirname is None:
        suffix = "stochastic" if args.stochastic_anchors else "final"
        output_dirname = f"{args.family}_{suffix}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"CUDA_VISIBLE_DEVICES={gpu}",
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
        f"{ROOT}:/workspace",
        "-v",
        f"{stage_root}:/submission_ready_20260428",
        "-w",
        "/workspace",
        args.docker_image,
        "python",
        "scripts/run_baseline_export_perf.py",
        "--graphs_dir",
        stage_path(graphs_dir, stage_root),
        "--output_dir",
        stage_path(output_root / dataset, stage_root),
        "--normalization_key",
        cfg["normalization_key"],
        "--params_file",
        f"/workspace/docs/external_top_models_repro/search_spaces/final/{args.family}.json",
        "--output_dirname",
        f"{args.family}_final",
        "--repeat",
        str(repeat),
        "--splits",
        splits,
        "--stage2_readout",
        "none",
        "--fixed_config",
        f"/workspace/docs/external_top_models_repro/selected_configs/{args.family}.json",
        "--no_validation",
        "--num_workers",
        "0",
    ]
    if args.stochastic_anchors:
        cmd.extend(
            [
                "--stochastic_anchors",
                "--marker",
                cfg["marker"],
                "--n_subgraphs",
                str(args.n_subgraphs),
            ]
        )
        if args.stochastic_unrestricted:
            cmd.append("--stochastic_unrestricted")
    else:
        cmd.extend(["--subgraph_masks", stage_path(mask_path, stage_root)])
    if args.pooling_fn:
        cmd.extend(["--pooling_fn", args.pooling_fn])
    if args.permute_labels != "none":
        cmd.extend(["--permute_labels", args.permute_labels])
    cmd[cmd.index("--output_dirname") + 1] = output_dirname
    return cmd


def resolved_output_dirname(args: argparse.Namespace) -> str:
    if args.output_dirname is not None:
        return str(args.output_dirname)
    suffix = "stochastic" if args.stochastic_anchors else "final"
    return f"{args.family}_{suffix}"


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + quote(cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def execute_jobs(args: argparse.Namespace, jobs: list[tuple[str, int, str, list[str]]]) -> int:
    max_parallel = max(1, int(args.max_parallel))
    running: list[tuple[subprocess.Popen, Path, str, int]] = []
    failures: list[str] = []
    pending = list(jobs)

    while pending or running:
        while pending and len(running) < max_parallel:
            dataset, repeat, gpu, cmd = pending.pop(0)
            log_name = f"{dataset}_{resolved_output_dirname(args)}_repeat_{repeat}.log"
            log_path = Path(args.output_root) / "experiment_logs" / log_name
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
            handle.write("Command: " + quote(cmd) + "\n\n")
            handle.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            proc._sorbet_log_handle = handle  # type: ignore[attr-defined]
            running.append((proc, log_path, dataset, repeat))
            print(f"Started {dataset} repeat {repeat} on GPU {gpu}; log={log_path}")
        still_running: list[tuple[subprocess.Popen, Path, str, int]] = []
        for proc, log_path, dataset, repeat in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((proc, log_path, dataset, repeat))
                continue
            handle = getattr(proc, "_sorbet_log_handle", None)
            if handle is not None:
                handle.close()
            if rc != 0:
                failures.append(f"{dataset} repeat {repeat} failed with exit {rc}; log={log_path}")
            else:
                print(f"Finished {dataset} repeat {repeat}; log={log_path}")
        running = still_running
        if running:
            try:
                subprocess.run(["sleep", "10"], check=False)
            except KeyboardInterrupt:
                for proc, *_ in running:
                    proc.terminate()
                raise
    if failures:
        print("\n".join(failures))
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument(
        "--split-source-root",
        default=None,
        help=(
            "Optional existing result root containing dataset/repeat_*/data_split*.json. "
            "When set, splits are copied instead of regenerated."
        ),
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_STAGE_ROOT / "other_dataset_runs" / f"submission_uncertainty_heuristic_other_datasets_{timestamp()}"),
    )
    parser.add_argument("--family", default="uncertainty_heuristic", choices=FAMILIES)
    parser.add_argument("--docker-image", default="sorbet:latest")
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS))
    parser.add_argument("--gpus", default="0", help="Comma-separated visible GPU IDs to assign repeat jobs")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--repeats", default=None, help="Comma-separated repeats; default: 0 for smoke, 0-9 otherwise")
    parser.add_argument(
        "--dataset-repeats",
        action="append",
        default=[],
        metavar="DATASET=REPEATS",
        help="Override repeats for one dataset, e.g. imc=1,7. Can be supplied multiple times.",
    )
    parser.add_argument("--splits", default=None, help="Comma-separated splits; default: 0 for smoke, 0-4 otherwise")
    parser.add_argument("--output-dirname", default=None, help="Model directory under repeat_*/perf/.")
    parser.add_argument("--mask-override", action="append", default=[], metavar="DATASET=PATH", help="Use a dataset-specific mask pickle instead of the final fixed mask.")
    parser.add_argument("--pooling-fn", default=None, help="Override fixed-config pooling_fn for readout ablations.")
    parser.add_argument("--permute-labels", default="none", choices=("none", "graph"), help="Reviewer null-control label permutation passed through to run_baseline_export_perf.py.")
    parser.add_argument("--stochastic-anchors", action="store_true", help="Sample marker-weighted subgraph anchors per split.")
    parser.add_argument("--stochastic-unrestricted", action="store_true", help="Allow unrestricted/with-replacement stochastic sampling.")
    parser.add_argument("--n-subgraphs", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="Run repeat 0 split 0 only")
    parser.add_argument("--execute", action="store_true", help="Actually launch commands; default is dry-run")
    parser.add_argument("--resume", action="store_true", help="Allow an existing output root and skip existing split files")
    return parser.parse_args()


def parse_indices(value: str | None, default: list[int]) -> list[int]:
    if value is None or value.strip() == "":
        return default
    return [int(item) for item in value.split(",") if item.strip()]


def parse_dataset_repeats(items: list[str]) -> dict[str, list[int]]:
    parsed: dict[str, list[int]] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--dataset-repeats must be DATASET=REPEATS, got {item!r}")
        dataset, repeats = item.split("=", 1)
        if dataset not in DATASETS:
            raise SystemExit(f"Unsupported dataset in --dataset-repeats: {dataset!r}")
        parsed[dataset] = parse_indices(repeats, [])
    return parsed


def parse_dataset_paths(items: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"Path overrides must be DATASET=PATH, got {item!r}")
        dataset, value = item.split("=", 1)
        if dataset not in DATASETS:
            raise SystemExit(f"Unsupported dataset in path override: {dataset!r}")
        parsed[dataset] = Path(value).resolve()
    return parsed


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    if output_root.exists() and not args.resume:
        raise SystemExit(f"Refusing to write into existing output root: {output_root}")
    stage_root = Path(args.stage_root).resolve()
    artifact_root = Path(args.artifact_root).resolve()
    repeats = parse_indices(args.repeats, [0] if args.smoke else list(range(10)))
    dataset_repeats = parse_dataset_repeats(args.dataset_repeats)
    split_indices = parse_indices(args.splits, [0] if args.smoke else list(range(5)))
    splits = ",".join(str(idx) for idx in split_indices)
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one GPU id")

    print(f"# Output root: {output_root}")
    print(f"# Artifact root: {artifact_root}")
    if args.split_source_root:
        print(f"# Split source root: {Path(args.split_source_root).resolve()}")
    print(f"# Family: {args.family}")
    print(f"# Output dirname: {args.output_dirname or (args.family + ('_stochastic' if args.stochastic_anchors else '_final'))}")
    if args.mask_override:
        print(f"# Mask overrides: {'; '.join(args.mask_override)}")
    if args.pooling_fn:
        print(f"# Pooling override: {args.pooling_fn}")
    if args.permute_labels != "none":
        print(f"# Label permutation: {args.permute_labels}")
    print(f"# Repeats: {','.join(str(idx) for idx in repeats)}")
    for dataset, repeat_list in sorted(dataset_repeats.items()):
        print(f"# Dataset repeats override: {dataset}={','.join(str(idx) for idx in repeat_list)}")
    print(f"# Splits: {splits}")
    if args.stochastic_anchors:
        print(f"# Stochastic anchors: n_subgraphs={args.n_subgraphs}, unrestricted={args.stochastic_unrestricted}")
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}")

    split_cmds = []
    jobs: list[tuple[str, int, str, list[str]]] = []
    for dataset in args.datasets:
        cfg = DATASETS[dataset]
        graphs_dir = artifact_root / cfg["graphs_rel"]
        selected_repeats = dataset_repeats.get(dataset, repeats)
        if not args.split_source_root:
            n_repeats = max(selected_repeats) + 1
            split_cmds.append(split_command(dataset, graphs_dir, output_root, n_repeats, args.resume))
        for repeat in selected_repeats:
            gpu = gpus[len(jobs) % len(gpus)]
            jobs.append((dataset, repeat, gpu, docker_command(args, dataset, repeat, splits, gpu)))

    if args.split_source_root:
        for dataset in args.datasets:
            for repeat in dataset_repeats.get(dataset, repeats):
                print(f"# copy splits: {Path(args.split_source_root) / dataset / f'repeat_{repeat}'} -> {output_root / dataset / f'repeat_{repeat}'}")
    else:
        for cmd in split_cmds:
            print(quote(cmd))
    for _, _, _, cmd in jobs:
        print(quote(cmd))
    if not args.execute:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    if args.split_source_root:
        for dataset in args.datasets:
            for repeat in dataset_repeats.get(dataset, repeats):
                copy_splits(args, dataset, repeat)
    else:
        for cmd in split_cmds:
            rc = run_logged(cmd, output_root / "experiment_logs" / f"splits_{Path(cmd[cmd.index('--output-dir') + 1]).name}.log")
            if rc != 0:
                return rc
    return execute_jobs(args, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
