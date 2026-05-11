#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from SORBET.revision.config import load_revision_paths
from SORBET.revision.cosmx_search import (
    DEFAULT_FINAL_REPEATS,
    DEFAULT_SCREEN_BATCH_WEIGHT,
    DEFAULT_SCREEN_CV_WEIGHT,
    DEFAULT_THRESHOLD_STRATEGY,
    candidate_batch_holdout_dir,
    candidate_ids_for_worker,
    candidate_learning_dir,
    candidate_repeat_dir,
    compute_search_score,
    load_batch_holdout_metrics,
    summarize_cv_metrics,
    write_rows_csv,
)
from SORBET.revision.external_repro_top_models import (
    CURRENT_PHASE2_REFERENCE,
    EXTERNAL_FIXED_SUBGRAPH_MASK,
    EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256,
    TRACK_A,
    TRACK_A_FIXED_MASKS,
    TRACK_B,
    TRACKS,
)


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _python_bin() -> Path:
    return REPO_ROOT / ".venv" / "bin" / "python"


def _track_root(search_root: Path, track: str) -> Path:
    if track not in TRACKS:
        raise ValueError(f"Unknown track: {track}")
    return search_root / track


def _registry_path(search_root: Path) -> Path:
    return search_root / "provenance" / "candidate_registry.json"


def _commands_log(search_root: Path) -> Path:
    return search_root / "provenance" / "commands.log"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _external_fixed_mask_path() -> Path:
    return Path(os.environ.get("SORBET_EXTERNAL_FIXED_MASK", EXTERNAL_FIXED_SUBGRAPH_MASK)).resolve()


def _validated_external_fixed_mask() -> str:
    mask_path = _external_fixed_mask_path()
    if not mask_path.exists():
        raise FileNotFoundError(
            f"Missing external fixed subgraph mask: {mask_path}. "
            "Set SORBET_EXTERNAL_FIXED_MASK to the exact file copied from the external run."
        )
    observed = _sha256_file(mask_path)
    if observed != EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256:
        raise ValueError(
            f"External fixed subgraph mask checksum mismatch for {mask_path}: "
            f"observed {observed}, expected {EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256}. "
            "Do not run fixed-mask Track A until the exact external mask is copied here."
        )
    return str(mask_path)


def _append_command_log(search_root: Path, stage: str, cmd: Sequence[object]) -> None:
    line = f"[{datetime.now(timezone.utc).isoformat()}] stage={stage} :: {shlex.join([str(part) for part in cmd])}\n"
    log_path = _commands_log(search_root)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line)


def _run_logged_command(search_root: Path, stage: str, cmd: Sequence[object], *, dry_run: bool = False) -> None:
    _append_command_log(search_root, stage, cmd)
    if dry_run:
        return
    subprocess.run([str(part) for part in cmd], cwd=str(REPO_ROOT), check=True)


def _load_registry(search_root: Path) -> Dict[str, Any]:
    payload = _load_json(_registry_path(search_root))
    candidates = {candidate["candidate_id"]: candidate for candidate in payload["candidates"]}
    return {"payload": payload, "candidates": candidates}


def _candidate_common_paths(entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "parameters_file": str(entry["parameter_space_file"]),
        "hyperparameters_file": str(entry["hyperparameters_file"]),
        "graphs_dirpath": str(entry["graphs_dirpath"]),
        "normalization_key": str(entry["normalization_key"]),
        "marker": str(entry["marker"]),
        "graph_aggregation": str(entry["graph_aggregation"]),
        "n_subgraphs_full_cv": int(entry["n_subgraphs_full_cv"]),
        "n_subgraphs_graph_level": int(entry["n_subgraphs_graph_level"]),
        "n_hops_per_subgraph": int(entry["n_hops_per_subgraph"]),
        "training_seed": int(entry["training_seed"]),
        "use_absolute_expression": bool(entry.get("use_absolute_expression", False)),
        "train_selector": str(entry.get("train_selector", "run_5612")),
        "test_selector": str(entry.get("test_selector", "run_5619")),
        "subgraphs_masks_fpath": entry.get("subgraphs_masks_fpath"),
        "no_validation": bool(entry.get("no_validation", True)),
    }


def _repeat_perf_count(track_root: Path, candidate_id: str, repeat_idx: int) -> int:
    return len(list((candidate_repeat_dir(track_root, candidate_id, repeat_idx) / "perf" / "default").glob("split_*.json")))


def _repeat_is_complete(track_root: Path, candidate_id: str, repeat_idx: int) -> bool:
    return _repeat_perf_count(track_root, candidate_id, repeat_idx) >= 5


def _batch_holdout_is_complete(track_root: Path, candidate_id: str) -> bool:
    return (candidate_batch_holdout_dir(track_root, candidate_id) / "perf" / "split_0.json").exists()


def _fit_cv_command(
    config_path: Path,
    track_root: Path,
    entry: Mapping[str, Any],
    repeat_idx: int,
    *,
    track: str,
) -> Sequence[str]:
    paths = _candidate_common_paths(entry)
    subgraphs_masks_fpath = paths["subgraphs_masks_fpath"]
    if track == TRACK_A_FIXED_MASKS:
        subgraphs_masks_fpath = _validated_external_fixed_mask()
    cmd = [
        str(_python_bin()),
        "scripts/revision/run_pipeline.py",
        "--config",
        str(config_path),
        "fit-cv",
        "--dataset",
        "CosMx",
        "--repeat",
        str(int(repeat_idx)),
        "--split-record",
        str(candidate_repeat_dir(track_root, entry["candidate_id"], repeat_idx)),
        "--parameters-file",
        paths["parameters_file"],
        "--hyperparameters-file",
        paths["hyperparameters_file"],
        "--graphs-dirpath",
        paths["graphs_dirpath"],
        "--normalization-key",
        paths["normalization_key"],
        "--output-dirname",
        "default",
        "--marker",
        paths["marker"],
        "--graph-aggregation",
        paths["graph_aggregation"],
        "--n-subgraphs-per-graph",
        str(paths["n_subgraphs_full_cv"]),
        "--n-hops-per-subgraph",
        str(paths["n_hops_per_subgraph"]),
        "--random-seed",
        str(paths["training_seed"]),
    ]
    if paths["use_absolute_expression"]:
        cmd.append("--use-absolute-expression")
    if subgraphs_masks_fpath:
        cmd.extend(["--subgraphs-masks-fpath", str(subgraphs_masks_fpath)])
    if paths["no_validation"]:
        cmd.append("--no-validation")
    return cmd


def _batch_holdout_command(config_path: Path, track_root: Path, entry: Mapping[str, Any]) -> Sequence[str]:
    paths = _candidate_common_paths(entry)
    cmd = [
        str(_python_bin()),
        "scripts/revision/run_pipeline.py",
        "--config",
        str(config_path),
        "batch-holdout",
        "--dataset",
        "CosMx",
        "--parameters-file",
        paths["parameters_file"],
        "--hyperparameters-file",
        paths["hyperparameters_file"],
        "--graphs-dirpath",
        paths["graphs_dirpath"],
        "--normalization-key",
        paths["normalization_key"],
        "--output-dirpath",
        str(candidate_batch_holdout_dir(track_root, entry["candidate_id"])),
        "--train-selector",
        paths["train_selector"],
        "--test-selector",
        paths["test_selector"],
        "--marker",
        paths["marker"],
        "--graph-aggregation",
        paths["graph_aggregation"],
        "--n-subgraphs-per-graph",
        str(paths["n_subgraphs_graph_level"]),
        "--n-hops-per-subgraph",
        str(paths["n_hops_per_subgraph"]),
        "--random-seed",
        str(paths["training_seed"]),
    ]
    if paths["use_absolute_expression"]:
        cmd.append("--use-absolute-expression")
    if paths["subgraphs_masks_fpath"]:
        cmd.extend(["--subgraphs-masks-fpath", str(paths["subgraphs_masks_fpath"])])
    if paths["no_validation"]:
        cmd.append("--no-validation")
    return cmd


def _run_candidate(config_path: Path, search_root: Path, entry: Mapping[str, Any], *, track: str, dry_run: bool) -> None:
    track_root = _track_root(search_root, track)
    candidate_id = str(entry["candidate_id"])
    for repeat_idx in DEFAULT_FINAL_REPEATS:
        if _repeat_is_complete(track_root, candidate_id, int(repeat_idx)):
            continue
        _run_logged_command(
            search_root,
            f"{track}-cv",
            _fit_cv_command(config_path, track_root, entry, int(repeat_idx), track=track),
            dry_run=dry_run,
        )

    if track != TRACK_B:
        return

    if _batch_holdout_is_complete(track_root, candidate_id):
        return
    batch_dir = candidate_batch_holdout_dir(track_root, candidate_id)
    if batch_dir.exists() and not dry_run:
        raise FileExistsError(
            f"Batch-holdout directory exists without a completed perf file: {batch_dir}. "
            "Remove the incomplete directory before retrying."
        )
    _run_logged_command(
        search_root,
        f"{track}-batch-holdout",
        _batch_holdout_command(config_path, track_root, entry),
        dry_run=dry_run,
    )


def _current_phase2_reference(search_root: Path) -> Dict[str, float]:
    final_csv = (
        search_root.parent
        / "revision_outputs_repro_cosmx_pdcd1_variant_search"
        / "leaderboards"
        / "final.csv"
    )
    if final_csv.exists():
        rows = list(csv.DictReader(open(final_csv, "r", encoding="utf-8")))
        for row in rows:
            if row.get("candidate_id") == CURRENT_PHASE2_REFERENCE["candidate_id"]:
                return {
                    "cv_auroc_mean": float(row["final_cv_auroc_mean"]),
                    "batch_holdout_auroc": float(row["final_batch_holdout_auroc"]),
                    "final_score": float(row["final_score"]),
                }
    return {
        "cv_auroc_mean": float(CURRENT_PHASE2_REFERENCE["cv_auroc_mean"]),
        "batch_holdout_auroc": float(CURRENT_PHASE2_REFERENCE["batch_holdout_auroc"]),
        "final_score": float(CURRENT_PHASE2_REFERENCE["final_score"]),
    }


def _candidate_summary_row(search_root: Path, track_root: Path, entry: Mapping[str, Any], *, track: str) -> Dict[str, Any]:
    candidate_id = str(entry["candidate_id"])
    learning_dir = candidate_learning_dir(track_root, candidate_id)
    expected_cv_count = len(DEFAULT_FINAL_REPEATS) * 5
    row: Dict[str, Any] = {
        "track": track,
        "candidate_id": candidate_id,
        "family_id": str(entry["family_id"]),
        "model_family": str(entry["model_family"]),
        "normalization_key": str(entry["normalization_key"]),
        "graph_aggregation": str(entry["graph_aggregation"]),
        "status": "ok",
        "submission_eligible": track == TRACK_B,
    }

    try:
        cv_summary = summarize_cv_metrics(learning_dir, DEFAULT_FINAL_REPEATS, threshold_strategy=DEFAULT_THRESHOLD_STRATEGY)
        row["cv_result_count"] = int(cv_summary["count"])
    except FileNotFoundError as exc:
        row["status"] = "missing_cv"
        row["error"] = str(exc)
        return row

    if int(cv_summary["count"]) != expected_cv_count:
        row["status"] = "incomplete_cv"
        row["error"] = f"Expected {expected_cv_count} CV perf files but found {int(cv_summary['count'])}"
        return row

    row.update(
        {
            "cv_auroc_mean": float(cv_summary["auroc_mean"]),
            "cv_pr_auc_mean": float(cv_summary["pr_auc_mean"]),
            "cv_brier_mean": float(cv_summary["brier_mean"]),
            "cv_ece_mean": float(cv_summary["ece_mean"]),
        }
    )

    if track in {TRACK_A, TRACK_A_FIXED_MASKS}:
        row["external_mean_auroc"] = float(entry["external_mean_auroc"])
        row["external_mean_pr_auc"] = float(entry["external_mean_pr_auc"])
        row["delta_vs_external_auroc"] = row["cv_auroc_mean"] - float(entry["external_mean_auroc"])
        row["delta_vs_external_pr_auc"] = row["cv_pr_auc_mean"] - float(entry["external_mean_pr_auc"])
        row["within_0p02_external_auroc"] = abs(row["delta_vs_external_auroc"]) <= 0.02
        row["external_fixed_subgraph_mask"] = str(_external_fixed_mask_path()) if track == TRACK_A_FIXED_MASKS else ""
        row["external_fixed_subgraph_mask_expected_sha256"] = (
            EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256 if track == TRACK_A_FIXED_MASKS else ""
        )
        return row

    try:
        batch_metrics = load_batch_holdout_metrics(
            candidate_batch_holdout_dir(track_root, candidate_id),
            threshold_strategy=DEFAULT_THRESHOLD_STRATEGY,
        )
    except FileNotFoundError as exc:
        row["status"] = "missing_batch_holdout"
        row["error"] = str(exc)
        return row

    row.update(
        {
            "batch_holdout_auroc": float(batch_metrics["auroc"]),
            "batch_holdout_pr_auc": float(batch_metrics["pr_auc"]),
            "batch_holdout_brier": float(batch_metrics["brier"]),
            "batch_holdout_ece": float(batch_metrics["ece"]),
        }
    )
    row["final_score"] = compute_search_score(
        row["cv_auroc_mean"],
        row["batch_holdout_auroc"],
        cv_weight=DEFAULT_SCREEN_CV_WEIGHT,
        batch_weight=DEFAULT_SCREEN_BATCH_WEIGHT,
    )
    reference = _current_phase2_reference(search_root)
    row["delta_vs_current_phase2_cv_auroc_mean"] = row["cv_auroc_mean"] - reference["cv_auroc_mean"]
    row["delta_vs_current_phase2_batch_holdout_auroc"] = row["batch_holdout_auroc"] - reference["batch_holdout_auroc"]
    row["delta_vs_current_phase2_final_score"] = row["final_score"] - reference["final_score"]
    return row


def _summarize_track(search_root: Path, *, track: str) -> Sequence[Mapping[str, Any]]:
    registry = _load_registry(search_root)
    track_root = _track_root(search_root, track)
    rows = [
        _candidate_summary_row(search_root, track_root, entry, track=track)
        for entry in registry["payload"]["candidates"]
    ]
    leaderboard_dir = search_root / "leaderboards"
    leaderboard_dir.mkdir(parents=True, exist_ok=True)
    output_csv = leaderboard_dir / f"{track}.csv"
    write_rows_csv(rows, output_csv)

    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if track == TRACK_B and ok_rows:
        ranked = sorted(
            ok_rows,
            key=lambda row: (
                -float(row["final_score"]),
                -float(row["cv_auroc_mean"]),
                -float(row["batch_holdout_auroc"]),
                str(row["candidate_id"]),
            ),
        )
        winner = dict(ranked[0])
        reference = _current_phase2_reference(search_root)
        winner["promoted_over_current_phase2"] = float(winner["final_score"]) > float(reference["final_score"])
        _write_json(leaderboard_dir / "track_b_winner_decision.json", winner)

    return rows


def _status(search_root: Path) -> Sequence[Mapping[str, Any]]:
    registry = _load_registry(search_root)
    rows = []
    for track in TRACKS:
        track_root = _track_root(search_root, track)
        for entry in registry["payload"]["candidates"]:
            candidate_id = str(entry["candidate_id"])
            cv_count = sum(_repeat_perf_count(track_root, candidate_id, int(repeat_idx)) for repeat_idx in DEFAULT_FINAL_REPEATS)
            row = {
                "track": track,
                "candidate_id": candidate_id,
                "cv_perf_files": cv_count,
                "cv_expected": len(DEFAULT_FINAL_REPEATS) * 5,
                "batch_holdout_complete": _batch_holdout_is_complete(track_root, candidate_id) if track == TRACK_B else "",
            }
            rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run external_repro_top_models_v1 tracks.")
    parser.add_argument("--config", default="configs/revision_external_repro_top_models_v1.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_candidate_parser = subparsers.add_parser("run-candidate")
    run_candidate_parser.add_argument("--track", choices=TRACKS, required=True)
    run_candidate_parser.add_argument("--candidate-id", required=True)
    run_candidate_parser.add_argument("--dry-run", action="store_true")

    run_slice_parser = subparsers.add_parser("run-track-slice")
    run_slice_parser.add_argument("--track", choices=TRACKS, required=True)
    run_slice_parser.add_argument("--worker-index", type=int, required=True)
    run_slice_parser.add_argument("--num-workers", type=int, default=3)
    run_slice_parser.add_argument("--dry-run", action="store_true")

    summarize_parser = subparsers.add_parser("summarize-track")
    summarize_parser.add_argument("--track", choices=TRACKS, required=True)

    subparsers.add_parser("status")

    args = parser.parse_args(argv)
    paths = load_revision_paths(args.config)
    search_root = paths.revision_outputs_root.resolve()
    config_path = (paths.config_path or Path(args.config).resolve()).resolve()

    registry = _load_registry(search_root)

    if args.command == "run-candidate":
        entry = registry["candidates"][args.candidate_id]
        _run_candidate(config_path, search_root, entry, track=args.track, dry_run=args.dry_run)
        return 0

    if args.command == "run-track-slice":
        candidate_ids = candidate_ids_for_worker(
            list(registry["candidates"].keys()),
            worker_index=args.worker_index,
            num_workers=args.num_workers,
        )
        for candidate_id in candidate_ids:
            _run_candidate(
                config_path,
                search_root,
                registry["candidates"][candidate_id],
                track=args.track,
                dry_run=args.dry_run,
            )
        return 0

    if args.command == "summarize-track":
        rows = _summarize_track(search_root, track=args.track)
        print(search_root / "leaderboards" / f"{args.track}.csv")
        for row in rows:
            print(row)
        return 0

    if args.command == "status":
        rows = _status(search_root)
        write_rows_csv(rows, search_root / "leaderboards" / "status.csv")
        for row in rows:
            print(row)
        return 0

    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
