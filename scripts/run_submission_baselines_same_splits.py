#!/usr/bin/env python3
"""Run submission baselines on the exact promoted-model split files."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = Path("/banach1/shay/submission_ready_20260428")
DEFAULT_ARTIFACT_ROOT = DEFAULT_STAGE_ROOT / "regenerated"
DEFAULT_PROMOTED_ROOT = (
    DEFAULT_STAGE_ROOT
    / "other_dataset_runs"
    / "submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001"
)
DEFAULT_OUTPUT_ROOT = (
    DEFAULT_STAGE_ROOT
    / "baseline_runs"
    / "submission_baselines_same_splits_20260429_001"
)

DATASETS = {
    "cosmx": {
        "graphs_dir": ROOT / "data" / "CosMx" / "graphs",
        "split_source": ROOT / "docs" / "external_top_models_repro" / "splits",
        "data_key": "spanorm_to_range",
    },
    "imc": {
        "graphs_dir": DEFAULT_ARTIFACT_ROOT / "IMC" / "graphs",
        "split_source": DEFAULT_PROMOTED_ROOT / "imc",
        "data_key": "z-normalize",
    },
    "codex": {
        "graphs_dir": DEFAULT_ARTIFACT_ROOT / "CODEX" / "graphs",
        "split_source": DEFAULT_PROMOTED_ROOT / "codex",
        "data_key": "to-range",
    },
}

METHODS = ("citrus", "augur", "spacegm", "cytocommunity")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def copy_split_packet(split_source: Path, output_dir: Path, smoke: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    repeat_dirs = [split_source / "repeat_0"] if smoke else sorted(split_source.glob("repeat_*"))
    if not repeat_dirs:
        raise FileNotFoundError(f"No repeat_* split directories found in {split_source}")
    for repeat_dir in repeat_dirs:
        if not repeat_dir.is_dir():
            continue
        target_repeat = output_dir / repeat_dir.name
        target_repeat.mkdir(parents=True, exist_ok=True)
        for name in ("data_split.json", "data_split_no_val.json"):
            source = repeat_dir / name
            if not source.exists():
                raise FileNotFoundError(f"Missing split file: {source}")
            target = target_repeat / name
            if smoke and name == "data_split.json":
                payload = json.loads(source.read_text())
                payload = payload[:1]
                target.write_text(json.dumps(payload, indent=2) + "\n")
            elif smoke and name == "data_split_no_val.json":
                payload = json.loads(source.read_text())
                payload = payload[:1]
                target.write_text(json.dumps(payload, indent=2) + "\n")
            else:
                shutil.copy2(source, target)
            rows.append({
                "repeat": repeat_dir.name,
                "file": name,
                "source": str(source),
                "source_sha256": sha256_file(source),
                "copied": str(target),
                "copied_sha256": sha256_file(target),
                "smoke_subset": smoke,
            })
    return rows


def result_count(baselines_dir: Path, method: str) -> int:
    return sum(1 for _ in baselines_dir.glob(f"repeat_*/{method}/split_*_results.p"))


def expected_splits(output_dir: Path) -> int:
    total = 0
    for split_path in output_dir.glob("repeat_*/data_split.json"):
        total += len(json.loads(split_path.read_text()))
    return total


def expected_splits_from_source(split_source: Path, smoke: bool) -> int:
    repeat_dirs = [split_source / "repeat_0"] if smoke else sorted(split_source.glob("repeat_*"))
    total = 0
    for repeat_dir in repeat_dirs:
        split_path = repeat_dir / "data_split.json"
        if split_path.exists():
            total += min(1, len(json.loads(split_path.read_text()))) if smoke else len(json.loads(split_path.read_text()))
    return total


def run_logged(cmd: list[str], log_path: Path, execute: bool) -> int:
    print(" ".join(str(part) for part in cmd))
    if not execute:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command: " + " ".join(str(part) for part in cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return int(proc.returncode)


def run_dataset(args: argparse.Namespace, dataset: str) -> dict[str, Any]:
    cfg = dict(DATASETS[dataset])
    if args.artifact_root:
        artifact_root = Path(args.artifact_root)
        if dataset == "imc":
            cfg["graphs_dir"] = artifact_root / "IMC" / "graphs"
        elif dataset == "codex":
            cfg["graphs_dir"] = artifact_root / "CODEX" / "graphs"
    if args.promoted_root and dataset in {"imc", "codex"}:
        cfg["split_source"] = Path(args.promoted_root) / dataset

    graphs_dir = Path(cfg["graphs_dir"]).resolve()
    split_source = Path(cfg["split_source"]).resolve()
    output_dir = Path(args.output_root).resolve() / dataset
    baselines_dir = output_dir / "baselines"
    logs_dir = Path(args.output_root).resolve() / "logs" / dataset

    if output_dir.exists() and not args.resume and args.execute:
        raise SystemExit(f"Refusing to overwrite existing baseline output dir: {output_dir}")
    if not graphs_dir.is_dir():
        raise FileNotFoundError(f"{dataset} graph directory is missing: {graphs_dir}")
    if not split_source.is_dir():
        raise FileNotFoundError(f"{dataset} split source is missing: {split_source}")

    if args.execute:
        output_dir.mkdir(parents=True, exist_ok=True)
        baselines_dir.mkdir(parents=True, exist_ok=True)
        split_rows = copy_split_packet(split_source, output_dir, smoke=args.smoke)
        n_expected = expected_splits(output_dir)
    else:
        split_rows = []
        n_expected = expected_splits_from_source(split_source, args.smoke)

    manifest: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": timestamp(),
        "graphs_dir": str(graphs_dir),
        "graph_count": len(list(graphs_dir.glob("*.h5py"))),
        "split_source": str(split_source),
        "output_dir": str(output_dir),
        "baselines_dir": str(baselines_dir),
        "data_key": cfg["data_key"],
        "seed_base": args.seed_base,
        "augur_subsample_size": args.augur_subsample_size,
        "augur_n_subsamples": args.augur_n_subsamples,
        "augur_n_trees": args.augur_n_trees,
        "spacegm_num_iterations": args.spacegm_num_iterations,
        "spacegm_num_eval_iterations": args.spacegm_num_eval_iterations,
        "smoke": args.smoke,
        "expected_splits": n_expected,
        "split_files": split_rows,
        "methods": list(args.methods),
        "commands": [],
    }

    cell_types_path = baselines_dir / "cell_types.p"
    needs_cell_types = bool({"augur", "spacegm"} & set(args.methods))
    if needs_cell_types and not (args.resume and cell_types_path.exists()):
        cmd = [
            sys.executable,
            "-m",
            "SORBET.baselines.preprocess",
            str(graphs_dir),
            "-k",
            cfg["data_key"],
            "-f",
            str(cell_types_path),
            "--random_seed",
            str(args.seed_base),
        ]
        manifest["commands"].append(cmd)
        rc = run_logged(cmd, logs_dir / "preprocess_cell_types.log", args.execute)
        if rc != 0:
            raise SystemExit(f"{dataset} cell-type preprocessing failed; see {logs_dir / 'preprocess_cell_types.log'}")

    method_commands = {
        "citrus": [
            sys.executable,
            str(ROOT / "scripts" / "run_baselines_citrus.py"),
            str(graphs_dir),
            str(output_dir),
            str(baselines_dir),
            "--data_key",
            cfg["data_key"],
            "--seed-base",
            str(args.seed_base),
        ],
        "augur": [
            sys.executable,
            str(ROOT / "scripts" / "run_baselines_augur.py"),
            str(graphs_dir),
            str(output_dir),
            str(cell_types_path),
            str(baselines_dir),
            "--data_key",
            cfg["data_key"],
            "--seed-base",
            str(args.seed_base),
            "--subsample-size",
            str(args.augur_subsample_size),
            "--n-subsamples",
            str(args.augur_n_subsamples),
            "--n-trees",
            str(args.augur_n_trees),
            "--n_workers",
            str(args.augur_workers),
        ],
        "spacegm": [
            sys.executable,
            str(ROOT / "scripts" / "run_baselines_spacegm.py"),
            str(graphs_dir),
            str(output_dir),
            str(cell_types_path),
            str(baselines_dir),
            "--data_key",
            cfg["data_key"],
            "--seed-base",
            str(args.seed_base),
            "--num-iterations",
            str(args.spacegm_num_iterations),
            "--num-eval-iterations",
            str(args.spacegm_num_eval_iterations),
        ],
        "cytocommunity": [
            sys.executable,
            str(ROOT / "scripts" / "run_baselines_cytocommunity.py"),
            str(graphs_dir),
            str(output_dir),
            str(baselines_dir),
            "--data_key",
            cfg["data_key"],
            "--seed-base",
            str(args.seed_base),
            "--epochs",
            str(args.cytocommunity_epochs),
        ],
    }
    method_counts: dict[str, int] = {}
    for method in args.methods:
        if method not in method_commands:
            raise SystemExit(f"Unsupported method {method!r}; expected one of {METHODS}")
        if args.resume and result_count(baselines_dir, method) >= n_expected:
            print(f"# {dataset} {method}: already has {n_expected} results, skipping")
            method_counts[method] = result_count(baselines_dir, method)
            continue
        cmd = method_commands[method]
        manifest["commands"].append(cmd)
        rc = run_logged(cmd, logs_dir / f"{method}.log", args.execute)
        if rc != 0:
            raise SystemExit(f"{dataset} {method} failed; see {logs_dir / f'{method}.log'}")
        method_counts[method] = result_count(baselines_dir, method)

    manifest["method_result_counts"] = method_counts
    manifest_path = output_dir / "baseline_run_manifest.json"
    if args.execute:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"# Wrote {manifest_path}")
    else:
        print(f"# Would write {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["imc", "codex"], choices=sorted(DATASETS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--promoted-root", default=str(DEFAULT_PROMOTED_ROOT))
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--augur-workers", type=int, default=1)
    parser.add_argument("--augur-subsample-size", type=int, default=20)
    parser.add_argument("--augur-n-subsamples", type=int, default=50)
    parser.add_argument("--augur-n-trees", type=int, default=1000)
    parser.add_argument("--spacegm-num-iterations", type=int, default=50)
    parser.add_argument("--spacegm-num-eval-iterations", type=int, default=10)
    parser.add_argument("--cytocommunity-epochs", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    print(f"# Output root: {output_root}")
    print(f"# Mode: {'execute' if args.execute else 'dry-run'}")
    print(f"# Datasets: {' '.join(args.datasets)}")
    print(f"# Methods: {' '.join(args.methods)}")
    manifests = [run_dataset(args, dataset) for dataset in args.datasets]
    if args.execute:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "baseline_run_manifest.json").write_text(
            json.dumps({"generated_at_utc": timestamp(), "datasets": manifests}, indent=2, sort_keys=True) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
