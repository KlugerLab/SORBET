#!/usr/bin/env python3
"""Audit IMC/CODEX current regenerated artifacts against historical SORBET outputs.

This is a lightweight diagnostic for the observed reversal between historical
SORBET IMC/CODEX performance and the current promoted-model transfer results.
It intentionally reads graph metadata directly from HDF5 files and split JSONs
without importing either the current or historical OmicsGraph class.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import h5py


ROOT_CURRENT = Path("/banach1/shay/submission_ready_20260428")
ROOT_HISTORICAL = Path("/banach1/joe/projects/SORBET")

DATASETS = {
    "IMC": {
        "current_graphs": ROOT_CURRENT / "regenerated/IMC/graphs",
        "historical_graphs": ROOT_HISTORICAL / "data/IMC/graphs",
        "current_mask": ROOT_CURRENT
        / "regenerated/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "historical_mask": ROOT_HISTORICAL
        / "data/IMC/subgraph_masks/microenvironment_Cell_148Nd_PANCK_10_50_0.p",
        "current_splits": ROOT_CURRENT
        / "other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/imc",
        "historical_splits": ROOT_HISTORICAL / "outputs/IMC/learning",
        "historical_perf": ROOT_HISTORICAL / "outputs/IMC/learning",
        "current_promoted_auroc": 0.7175000000,
    },
    "CODEX": {
        "current_graphs": ROOT_CURRENT / "regenerated/CODEX/graphs",
        "historical_graphs": ROOT_HISTORICAL / "data/CODEX/graphs",
        "current_mask": ROOT_CURRENT
        / "regenerated/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p",
        "historical_mask": ROOT_HISTORICAL
        / "data/CODEX/subgraph_masks/microenvironment_Cytokeratin_10_50_0.p",
        "current_splits": ROOT_CURRENT
        / "other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/codex",
        "historical_splits": ROOT_HISTORICAL / "outputs/CODEX/learning",
        "historical_perf": ROOT_HISTORICAL / "outputs/CODEX/learning",
        "current_promoted_auroc": 0.7298611111,
    },
}


def read_graph_meta(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        label = handle["graph_label"][()]
        try:
            label_int = int(label.ravel()[0])
        except AttributeError:
            label_int = int(label)
        return {
            "nodes": int(handle["vertices"].shape[0]),
            "edges": int(handle["edges"].shape[0]),
            "label": label_int,
            "keys": tuple(sorted(handle["node_data"].keys())),
            "shape": tuple(handle["node_data/non_normalized/data"].shape),
        }


def compare_graph_dirs(current: Path, historical: Path) -> dict[str, Any]:
    current_files = {path.name: path for path in current.glob("*.h5py")}
    historical_files = {path.name: path for path in historical.glob("*.h5py")}
    names = sorted(set(current_files) & set(historical_files))
    if not names:
        raise FileNotFoundError(f"No matched graph files between {current} and {historical}")

    node_deltas: list[int] = []
    edge_deltas: list[int] = []
    label_mismatches = 0
    key_pair_counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int] = {}
    examples: list[dict[str, Any]] = []
    for name in names:
        cur = read_graph_meta(current_files[name])
        old = read_graph_meta(historical_files[name])
        node_deltas.append(cur["nodes"] - old["nodes"])
        edge_deltas.append(cur["edges"] - old["edges"])
        label_mismatches += int(cur["label"] != old["label"])
        key_pair_counts[(cur["keys"], old["keys"])] = key_pair_counts.get((cur["keys"], old["keys"]), 0) + 1
        if len(examples) < 8 and (
            cur["nodes"] != old["nodes"] or cur["edges"] != old["edges"] or cur["keys"] != old["keys"]
        ):
            examples.append(
                {
                    "name": name,
                    "current_nodes": cur["nodes"],
                    "historical_nodes": old["nodes"],
                    "current_edges": cur["edges"],
                    "historical_edges": old["edges"],
                    "current_shape": cur["shape"],
                    "historical_shape": old["shape"],
                }
            )

    return {
        "current_files": len(current_files),
        "historical_files": len(historical_files),
        "matched_files": len(names),
        "current_only": len(set(current_files) - set(historical_files)),
        "historical_only": len(set(historical_files) - set(current_files)),
        "node_delta_min": min(node_deltas),
        "node_delta_mean": mean(node_deltas),
        "node_delta_max": max(node_deltas),
        "node_delta_nonzero": sum(delta != 0 for delta in node_deltas),
        "edge_delta_min": min(edge_deltas),
        "edge_delta_mean": mean(edge_deltas),
        "edge_delta_max": max(edge_deltas),
        "edge_delta_nonzero": sum(delta != 0 for delta in edge_deltas),
        "label_mismatches": label_mismatches,
        "key_pair_counts": key_pair_counts,
        "examples": examples,
    }


def mask_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    out: dict[str, Any] = {"exists": True, "type": type(obj).__name__}
    if isinstance(obj, dict):
        values = list(obj.values())
        out["entries"] = len(obj)
    else:
        values = list(obj) if hasattr(obj, "__iter__") else []
        out["entries"] = len(obj) if hasattr(obj, "__len__") else None
    lengths = []
    for value in values:
        try:
            lengths.append(len(value))
        except TypeError:
            pass
    if lengths:
        out.update(
            {
                "total_selected": sum(lengths),
                "min_selected": min(lengths),
                "max_selected": max(lengths),
                "mean_selected": mean(lengths),
            }
        )
    return out


def compare_splits(historical_root: Path, current_root: Path) -> dict[str, Any]:
    equal_3way = 0
    equal_test = 0
    equal_historical_trainval_to_current_train = 0
    total = 0
    jaccards: list[float] = []
    for repeat in range(10):
        historical = json.loads((historical_root / f"repeat_{repeat}/data_split.json").read_text())
        current = json.loads((current_root / f"repeat_{repeat}/data_split.json").read_text())
        current_no_val = json.loads((current_root / f"repeat_{repeat}/data_split_no_val.json").read_text())
        for fold_idx in range(5):
            total += 1
            if historical[fold_idx] == current[fold_idx]:
                equal_3way += 1
            historical_test = set(historical[fold_idx][-1])
            current_test = set(current[fold_idx][-1])
            if historical_test == current_test:
                equal_test += 1
            union = historical_test | current_test
            jaccards.append(len(historical_test & current_test) / len(union) if union else 1.0)
            historical_trainval = set(historical[fold_idx][0]) | set(historical[fold_idx][1])
            current_train = set(current_no_val[fold_idx][0])
            if historical_trainval == current_train:
                equal_historical_trainval_to_current_train += 1
    return {
        "folds": total,
        "equal_3way": equal_3way,
        "equal_test": equal_test,
        "equal_historical_trainval_to_current_train": equal_historical_trainval_to_current_train,
        "test_jaccard_mean": mean(jaccards),
        "test_jaccard_min": min(jaccards),
        "test_jaccard_max": max(jaccards),
    }


def aggregate_historical_perf(root: Path) -> dict[str, Any]:
    rows = []
    for path in sorted(root.glob("repeat_*/perf/default/split_*.json")):
        try:
            payload = json.loads(path.read_text())
            rows.append(float(payload[0][3]))
        except (OSError, ValueError, TypeError, IndexError):
            continue
    if not rows:
        return {"splits": 0}
    return {
        "splits": len(rows),
        "mean_auroc": mean(rows),
        "std_auroc": pstdev(rows),
        "min_auroc": min(rows),
        "max_auroc": max(rows),
    }


def load_baseline_summary(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        return {}
    by_dataset: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_dataset.setdefault(row["dataset"].lower(), []).append(row)
    return by_dataset


def load_promoted_summary(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["dataset"].lower(): row for row in csv.DictReader(handle)}


def load_regression_matrix(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        return {}
    by_dataset: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_dataset.setdefault(row["dataset"].lower(), []).append(row)
    return by_dataset


def format_key_pairs(key_pair_counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int]) -> list[str]:
    lines = []
    for (current_keys, historical_keys), count in key_pair_counts.items():
        lines.append(
            f"  - {count} graph(s): current `{', '.join(current_keys)}`; historical `{', '.join(historical_keys)}`"
        )
    return lines


def build_report(args: argparse.Namespace) -> str:
    baselines = load_baseline_summary(args.baseline_summary)
    old_semantics = load_promoted_summary(args.promoted_old_semantics_summary)
    regression_rows = load_regression_matrix(args.regression_matrix)
    lines = [
        "# IMC/CODEX Regression Audit",
        "",
        "This audit explains why current IMC/CODEX results are not directly comparable to the old simple-model paper results.",
        "",
        "## Headline",
        "",
        "The reversal is real under current regenerated artifacts and same-split baselines. Current-code rescue runs did not recover the older IMC/CODEX dominance: historical-simple configs, one-draw stochastic masks, dynamic per-epoch resampling, and old-semantics regenerated graphs all remained weak. The current CosMx-promoted `uncertainty_heuristic_final` is the best current-code SORBET variant tested here, but it is below the strongest same-split baselines.",
        "",
    ]
    for dataset, cfg in DATASETS.items():
        graph = compare_graph_dirs(cfg["current_graphs"], cfg["historical_graphs"])
        split = compare_splits(cfg["historical_splits"], cfg["current_splits"])
        historical_perf = aggregate_historical_perf(cfg["historical_perf"])
        current_mask = mask_summary(cfg["current_mask"])
        historical_mask = mask_summary(cfg["historical_mask"])
        baseline_rows = baselines.get(dataset.lower(), [])
        old_semantics_row = old_semantics.get(dataset.lower())
        matrix_rows = regression_rows.get(dataset.lower(), [])

        lines.extend(
            [
                f"## {dataset}",
                "",
                f"- Matched graph files: {graph['matched_files']} current / {graph['historical_files']} historical.",
                f"- Current-minus-historical node delta: min {graph['node_delta_min']}, mean {graph['node_delta_mean']:.3f}, max {graph['node_delta_max']}; nonzero in {graph['node_delta_nonzero']} graph(s).",
                f"- Current-minus-historical edge delta: min {graph['edge_delta_min']}, mean {graph['edge_delta_mean']:.3f}, max {graph['edge_delta_max']}; nonzero in {graph['edge_delta_nonzero']} graph(s).",
                f"- Label mismatches: {graph['label_mismatches']}.",
                "- Node-data key comparison:",
                *format_key_pairs(graph["key_pair_counts"]),
                f"- Current mask summary: {current_mask}.",
                f"- Historical mask summary: {historical_mask}.",
                f"- Historical simple/default result from `perf/default`: {historical_perf}.",
                f"- Current promoted `uncertainty_heuristic` AUROC: {cfg['current_promoted_auroc']:.10f}.",
                f"- Split equality: 3-way equal {split['equal_3way']}/{split['folds']}; test-set equal {split['equal_test']}/{split['folds']}; mean test Jaccard {split['test_jaccard_mean']:.3f}.",
            ]
        )
        if old_semantics_row:
            lines.append(
                "- Current promoted model on regenerated old-semantics graphs: "
                f"AUROC {float(old_semantics_row['mean_graph_auroc']):.10f}, "
                f"PR-AUC {float(old_semantics_row['mean_graph_pr_auc']):.10f}, "
                f"splits {old_semantics_row['n_splits']}."
            )
        if baseline_rows:
            lines.append("- Current same-split baselines:")
            for row in baseline_rows:
                lines.append(
                    f"  - {row['method']}: AUROC {float(row['mean_graph_auroc']):.10f}, PR-AUC {float(row['mean_graph_pr_auc']):.10f}."
                )
        if matrix_rows:
            lines.append("- Current-code regression matrix rows:")
            for row in matrix_rows:
                if row["subgraph_policy"] == "same_split_baseline":
                    continue
                lines.append(
                    "  - "
                    f"{row['method_or_variant']} / {row['graph_semantics']} / {row['subgraph_policy']}: "
                    f"AUROC {float(row['mean_graph_auroc']):.10f}, PR-AUC {float(row['mean_graph_pr_auc']):.10f}."
                )
        if graph["examples"]:
            lines.append("- Example graph deltas:")
            for example in graph["examples"][:4]:
                lines.append(
                    f"  - `{example['name']}`: current {example['current_nodes']} nodes/{example['current_edges']} edges; historical {example['historical_nodes']} nodes/{example['historical_edges']} edges."
                )
        lines.append("")

    lines.extend(
        [
            "## Most Likely Causes",
            "",
            "1. Graph semantics changed: historical `OmicsGraph.__init__` removed isolated vertices; current `OmicsGraph.__init__` preserves them. This changes feature matrices and any masks indexed to vertices.",
            "2. Preprocessing changed: historical IMC/CODEX preprocessors directly added `spanorm`; current regenerated graphs carry `spanorm_to_range` instead. The paper-aligned current runs use `z-normalize` for IMC and `to-range` for CODEX, but mask generation and available node-data payloads still differ from historical artifacts.",
            "3. Split policy changed: none of the 50 historical test folds equals the current regenerated test folds for IMC or CODEX.",
            "4. Model policy changed: historical IMC/CODEX runs used dataset-specific simple/default `global_max` configs for 5 epochs; current transfer runs use the CosMx-promoted `uncertainty_heuristic` set2set config for 50 epochs.",
            "5. The completed current-code rescue matrix does not recover the historical CODEX/IMC strength, so isolated singleton removal, historical-style SpaNorm, historical-simple configs, and dynamic subgraph resampling are not sufficient explanations for the reversal.",
            "",
            "## Ablation Status",
            "",
            "Completed in current code:",
            "",
            "1. Current promoted `uncertainty_heuristic` on current regenerated graphs and current same splits.",
            "2. Current same-split classical baselines.",
            "3. Current promoted `uncertainty_heuristic` on old-semantics regenerated graphs.",
            "4. Historical-simple fixed-mask, one-draw stochastic-mask, and dynamic per-epoch resampling variants.",
            "5. Historical-simple dynamic per-epoch resampling on old-semantics regenerated graphs.",
            "",
            "Still not completed: exact historical simple/default script across all 50 historical-split folds, because the historical runner is too slow in this Docker/runtime.",
            "",
            "## Paper Safety",
            "",
            "Do not claim SORBET dominates IMC/CODEX under the current fair-comparison packet. It is safe to report current same-split transfer results with limitations and to state that the current strongest baselines are Space-GM on IMC and Augur on CODEX.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path("docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv"),
    )
    parser.add_argument(
        "--promoted-old-semantics-summary",
        type=Path,
        default=Path("docs/external_top_models_repro/metrics/promoted_old_semantics_full.csv"),
    )
    parser.add_argument(
        "--regression-matrix",
        type=Path,
        default=Path("docs/external_top_models_repro/metrics/imc_codex_sorbet_regression_matrix_20260509.csv"),
    )
    return parser.parse_args()


def main() -> int:
    print(build_report(parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
