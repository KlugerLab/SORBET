#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from SORBET.revision.config import load_revision_paths
from SORBET.revision.cosmx_search import (
    DEFAULT_CCA_SEED,
    DEFAULT_FINAL_REPEATS,
    DEFAULT_FULL_CV_SUBGRAPHS,
    DEFAULT_GRAPH_LEVEL_SUBGRAPHS,
    DEFAULT_MARKER,
    DEFAULT_N_HOPS,
    DEFAULT_REASONING_SAMPLING_SEED,
    DEFAULT_SCREEN_BATCH_WEIGHT,
    DEFAULT_SCREEN_CV_WEIGHT,
    write_rows_csv,
)
from SORBET.revision.external_repro_top_models import (
    CURRENT_PHASE2_REFERENCE,
    EXPERIMENT_FAMILY,
    EXTERNAL_FIXED_SUBGRAPH_MASK,
    EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256,
    TRACK_A,
    TRACK_A_FIXED_MASKS,
    TRACK_B,
    external_candidate_specs,
)

EXTERNAL_BUNDLE_DEFAULT = REPO_ROOT / "assets" / "reproduction_bundle"
CANONICAL_SPLIT_REFERENCE_DEFAULT = (
    REPO_ROOT
    / "revision_outputs_repro_cosmx_pdcd1_variant_search"
    / "candidates"
    / CURRENT_PHASE2_REFERENCE["candidate_id"]
    / "CosMx"
    / "learning"
)


def _write_text(path: Path, text: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: object, *, overwrite: bool) -> None:
    _write_text(path, json.dumps(payload, indent=2) + "\n", overwrite=overwrite)


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _layer_channels(config: Dict[str, Any], prefix: str) -> List[int]:
    if prefix in config and isinstance(config[prefix], list):
        return [int(value) for value in config[prefix]]
    n_layers = int(config[f"{prefix}_n_layers"])
    return [int(config[f"{prefix}_{idx}"]) for idx in range(n_layers)]


def _parameter_payload(config: Dict[str, Any]) -> Dict[str, Any]:
    keys = {
        "dropout",
        "l1_penalty",
        "topk_pooling",
        "pooling_fn",
        "graph_loss_weight",
        "uncertainty_weighting",
        "aggregation_mode",
        "dispersion_scale",
        "subgraph_attention",
    }
    payload = {
        "input_dims": int(config.get("input_dims", 960)),
        "in_linear_channels": _layer_channels(config, "in_linear_channels"),
        "conv_channels": _layer_channels(config, "conv_channels"),
        "embedding_linear_channels": _layer_channels(config, "embedding_linear_channels"),
        "out_linear_channels": _layer_channels(config, "out_linear_channels"),
        "block": str(config.get("block", "dense")),
        "use_soft_labels": False,
    }
    for key in sorted(keys):
        if key in config:
            payload[key] = config[key]
    payload.setdefault("l1_penalty", 0.0)
    payload.setdefault("topk_pooling", 0.0)
    payload.setdefault("pooling_fn", "set2set")
    payload.setdefault("graph_loss_weight", 0.0)
    payload.setdefault("uncertainty_weighting", "none")
    return payload


def _hyperparameters_payload(config: Dict[str, Any], *, random_seed: int) -> Dict[str, Any]:
    return {
        "epochs": int(config["epochs"]),
        "learning_rate": float(config["learning_rate"]),
        "batch_size": int(config.get("batch_size", 64)),
        "restarts": int(config.get("restarts", 1)),
        "random_seed": int(random_seed),
    }


def _copy_split_as_three_way(source: Path, target: Path, *, overwrite: bool) -> None:
    split = _load_json(source)
    normalized = []
    for entry in split:
        if len(entry) == 2:
            train_ids, test_ids = entry
            normalized.append([train_ids, [], test_ids])
        elif len(entry) == 3:
            normalized.append(entry)
        else:
            raise ValueError(f"Unhandled split entry length in {source}: {len(entry)}")
    _write_json(target, normalized, overwrite=overwrite)


def _track_root(search_root: Path, track: str) -> Path:
    return search_root / track


def _candidate_config_dir(search_root: Path, candidate_id: str) -> Path:
    return search_root / "candidates" / candidate_id / "configs"


def _candidate_repeat_dir(track_root: Path, candidate_id: str, repeat_idx: int) -> Path:
    return track_root / "candidates" / candidate_id / "CosMx" / "learning" / f"repeat_{int(repeat_idx)}"


def _common_env_lines() -> str:
    return dedent(
        """\
        export OMP_NUM_THREADS=4
        export MKL_NUM_THREADS=4
        export OPENBLAS_NUM_THREADS=4
        export VECLIB_MAXIMUM_THREADS=4
        export NUMEXPR_NUM_THREADS=4
        export MPLBACKEND=Agg
        """
    )


def _render_worker_launcher(config_path: Path, *, track: str, worker_index: int, num_workers: int, default_gpu: int) -> str:
    return dedent(
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail

        cd {REPO_ROOT}
        export CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-{int(default_gpu)}}}"
        {_common_env_lines().rstrip()}

        ./.venv/bin/python scripts/revision/run_external_repro_top_models_v1.py --config "{config_path}" run-track-slice \\
          --track {track} \\
          --worker-index {int(worker_index)} \\
          --num-workers {int(num_workers)}
        """
    )


def _render_collect_launcher(config_path: Path, *, track: str) -> str:
    return dedent(
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail

        cd {REPO_ROOT}
        {_common_env_lines().rstrip()}

        ./.venv/bin/python scripts/revision/run_external_repro_top_models_v1.py --config "{config_path}" summarize-track \\
          --track {track}
        """
    )


def _render_nohup_plan(launchers_dir: Path, logs_dir: Path) -> str:
    return dedent(
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail

        cd {REPO_ROOT}
        LOGS="{logs_dir}"
        LAUNCHERS="{launchers_dir}"
        mkdir -p "$LOGS"

        # Track A: external split reproduction.
        for worker in $(seq 0 2); do
          nohup setsid bash "$LAUNCHERS/track_a_worker_${{worker}}.sh" > "$LOGS/track_a_worker_${{worker}}.log" 2>&1 < /dev/null &
        done

        # After Track A workers finish:
        # bash "$LAUNCHERS/track_a_collect.sh"

        # Track A fixed masks: external split reproduction with the exact external fixed subgraph mask.
        # for worker in $(seq 0 2); do
        #   nohup setsid bash "$LAUNCHERS/track_a_fixed_masks_worker_${{worker}}.sh" > "$LOGS/track_a_fixed_masks_worker_${{worker}}.log" 2>&1 < /dev/null &
        # done

        # After Track A fixed-mask workers finish:
        # bash "$LAUNCHERS/track_a_fixed_masks_collect.sh"

        # Track B: canonical splits plus batch holdout.
        # for worker in $(seq 0 2); do
        #   nohup setsid bash "$LAUNCHERS/track_b_worker_${{worker}}.sh" > "$LOGS/track_b_worker_${{worker}}.log" 2>&1 < /dev/null &
        # done

        # After Track B workers finish:
        # bash "$LAUNCHERS/track_b_collect.sh"
        """
    )


def _chmod_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare external_repro_top_models_v1 configs, splits, and launchers.")
    parser.add_argument("--config", default="configs/revision_external_repro_top_models_v1.yaml")
    parser.add_argument("--bundle-root", default=str(EXTERNAL_BUNDLE_DEFAULT))
    parser.add_argument("--canonical-split-reference-root", default=str(CANONICAL_SPLIT_REFERENCE_DEFAULT))
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    paths = load_revision_paths(args.config)
    search_root = paths.revision_outputs_root.resolve()
    config_path = (paths.config_path or Path(args.config).resolve()).resolve()
    bundle_root = Path(args.bundle_root).resolve()
    canonical_split_root = Path(args.canonical_split_reference_root).resolve()
    overwrite = bool(args.force)

    if not bundle_root.exists():
        raise FileNotFoundError(f"Missing reproduction bundle: {bundle_root}")
    if not canonical_split_root.exists():
        raise FileNotFoundError(f"Missing canonical split reference root: {canonical_split_root}")

    launchers_dir = search_root / "provenance" / "launchers"
    logs_dir = search_root / "provenance" / "logs"
    for path in [search_root / "provenance", search_root / "leaderboards", launchers_dir, logs_dir]:
        path.mkdir(parents=True, exist_ok=True)

    registry_rows = []
    for spec in external_candidate_specs():
        selected_config_path = bundle_root / "configs" / "selected_configs" / spec.selected_config
        selected_config = _load_json(selected_config_path)
        parameter_payload = _parameter_payload(selected_config)
        hyperparameters_payload = _hyperparameters_payload(selected_config, random_seed=args.training_seed)

        config_dir = _candidate_config_dir(search_root, spec.candidate_id)
        parameter_path = config_dir / "parameter_space.json"
        hyperparameter_path = config_dir / "hyperparameters.json"
        _write_json(parameter_path, parameter_payload, overwrite=overwrite)
        _write_json(hyperparameter_path, hyperparameters_payload, overwrite=overwrite)

        manifest_paths = {
            "graphs_dirpath": str(paths.graphs_dir("CosMx")),
            "training_seed": int(args.training_seed),
        }
        registry_rows.append(
            spec.to_manifest_dict(
                parameter_space_file=parameter_path,
                hyperparameters_file=hyperparameter_path,
                parameter_payload=parameter_payload,
                hyperparameters_payload=hyperparameters_payload,
                paths=manifest_paths,
            )
        )

        for repeat_idx in DEFAULT_FINAL_REPEATS:
            source_external = bundle_root / "splits" / f"repeat_{int(repeat_idx)}" / "data_split_no_val.json"
            target_external = _candidate_repeat_dir(_track_root(search_root, TRACK_A), spec.candidate_id, int(repeat_idx)) / "data_split.json"
            _copy_split_as_three_way(source_external, target_external, overwrite=overwrite)
            target_external_fixed = _candidate_repeat_dir(
                _track_root(search_root, TRACK_A_FIXED_MASKS), spec.candidate_id, int(repeat_idx)
            ) / "data_split.json"
            _copy_split_as_three_way(source_external, target_external_fixed, overwrite=overwrite)

            source_canonical = canonical_split_root / f"repeat_{int(repeat_idx)}" / "data_split.json"
            target_canonical = _candidate_repeat_dir(_track_root(search_root, TRACK_B), spec.candidate_id, int(repeat_idx)) / "data_split.json"
            _copy_split_as_three_way(source_canonical, target_canonical, overwrite=overwrite)

    registry_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_family": EXPERIMENT_FAMILY,
        "search_root": str(search_root),
        "bundle_root": str(bundle_root),
        "canonical_split_reference_root": str(canonical_split_root),
        "candidate_count": len(registry_rows),
        "candidates": registry_rows,
    }
    _write_json(search_root / "provenance" / "candidate_registry.json", registry_payload, overwrite=overwrite)
    write_rows_csv(registry_rows, search_root / "provenance" / "candidate_registry.csv")

    manifest_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_family": EXPERIMENT_FAMILY,
        "config": str(config_path),
        "search_root": str(search_root),
        "bundle_root": str(bundle_root),
        "canonical_split_reference_root": str(canonical_split_root),
        "tracks": {
            TRACK_A: {
                "purpose": "Reproduce external numbers using copied external split JSONs.",
                "eligible_for_submission_leaderboard": False,
                "batch_holdout": False,
            },
            TRACK_A_FIXED_MASKS: {
                "purpose": "Reproduce external numbers using copied external split JSONs and exact external fixed subgraph masks.",
                "eligible_for_submission_leaderboard": False,
                "batch_holdout": False,
                "subgraphs_masks_fpath": EXTERNAL_FIXED_SUBGRAPH_MASK,
                "subgraphs_masks_expected_sha256": EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256,
            },
            TRACK_B: {
                "purpose": "Benchmark the same external models on canonical splits plus CosMx batch holdout.",
                "eligible_for_submission_leaderboard": True,
                "batch_holdout": True,
            },
        },
        "dataset": {
            "name": "CosMx",
            "graphs_dirpath": str(paths.graphs_dir("CosMx")),
            "normalization_key": "spanorm_to_range",
            "marker": DEFAULT_MARKER,
            "train_selector": "run_5612",
            "test_selector": "run_5619",
            "n_subgraphs_full_cv": DEFAULT_FULL_CV_SUBGRAPHS,
            "n_subgraphs_graph_level": DEFAULT_GRAPH_LEVEL_SUBGRAPHS,
            "n_hops_per_subgraph": DEFAULT_N_HOPS,
            "external_fixed_subgraph_mask": EXTERNAL_FIXED_SUBGRAPH_MASK,
            "external_fixed_subgraph_mask_expected_sha256": EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256,
        },
        "score_weights": {
            "cv_auroc_mean": DEFAULT_SCREEN_CV_WEIGHT,
            "batch_holdout_auroc": DEFAULT_SCREEN_BATCH_WEIGHT,
        },
        "stage_repeats": {"final": list(DEFAULT_FINAL_REPEATS)},
        "seeds": {
            "training_seed": int(args.training_seed),
            "reasoning_sampling_seed": DEFAULT_REASONING_SAMPLING_SEED,
            "cca_seed": DEFAULT_CCA_SEED,
        },
        "current_phase2_reference": CURRENT_PHASE2_REFERENCE,
    }
    _write_json(search_root / "provenance" / "search_manifest.json", manifest_payload, overwrite=overwrite)

    for worker_index in range(3):
        track_a_launcher = launchers_dir / f"track_a_worker_{worker_index}.sh"
        track_a_fixed_launcher = launchers_dir / f"track_a_fixed_masks_worker_{worker_index}.sh"
        track_b_launcher = launchers_dir / f"track_b_worker_{worker_index}.sh"
        _write_text(
            track_a_launcher,
            _render_worker_launcher(config_path, track=TRACK_A, worker_index=worker_index, num_workers=3, default_gpu=worker_index),
            overwrite=overwrite,
        )
        _write_text(
            track_a_fixed_launcher,
            _render_worker_launcher(
                config_path,
                track=TRACK_A_FIXED_MASKS,
                worker_index=worker_index,
                num_workers=3,
                default_gpu=worker_index,
            ),
            overwrite=overwrite,
        )
        _write_text(
            track_b_launcher,
            _render_worker_launcher(config_path, track=TRACK_B, worker_index=worker_index, num_workers=3, default_gpu=worker_index),
            overwrite=overwrite,
        )
        _chmod_executable(track_a_launcher)
        _chmod_executable(track_a_fixed_launcher)
        _chmod_executable(track_b_launcher)

    _write_text(launchers_dir / "track_a_collect.sh", _render_collect_launcher(config_path, track=TRACK_A), overwrite=overwrite)
    _write_text(
        launchers_dir / "track_a_fixed_masks_collect.sh",
        _render_collect_launcher(config_path, track=TRACK_A_FIXED_MASKS),
        overwrite=overwrite,
    )
    _write_text(launchers_dir / "track_b_collect.sh", _render_collect_launcher(config_path, track=TRACK_B), overwrite=overwrite)
    _write_text(launchers_dir / "nohup_plan.sh", _render_nohup_plan(launchers_dir, logs_dir), overwrite=overwrite)
    for launcher in ["track_a_collect.sh", "track_a_fixed_masks_collect.sh", "track_b_collect.sh", "nohup_plan.sh"]:
        _chmod_executable(launchers_dir / launcher)

    commands_header = dedent(
        f"""\
        # {EXPERIMENT_FAMILY} command log
        # generated_at_utc={datetime.now(timezone.utc).isoformat()}
        # prepare_command=./.venv/bin/python scripts/revision/prepare_external_repro_top_models_v1.py --config "{config_path}"
        # track_a_collect=bash "{launchers_dir / 'track_a_collect.sh'}"
        # track_b_collect=bash "{launchers_dir / 'track_b_collect.sh'}"
        # disk_space_policy=/home/shay/SORBET may be deleted if space becomes limiting; do not delete /home/shay/revision or assets/reproduction_bundle.
        """
    )
    _write_text(search_root / "provenance" / "commands.log", commands_header, overwrite=overwrite)

    print(search_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
