#!/usr/bin/env python3
"""Validate the frozen external top-model submission artifacts.

This script intentionally avoids importing the SORBET training stack so it can
run in a lightweight Python environment. It validates file presence, SHA256s,
split structure, and final metric aggregation for the external CosMx
`model_search_10x5_docker` run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping


EXPECTED_GRAPH_COUNT = 47
EXPECTED_REPEATS = range(10)
EXPECTED_SPLITS = range(5)
EXPECTED_MASK_SHA256 = "07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d"

EXPECTED_MODELS: Mapping[str, Mapping[str, Any]] = {
    "subgraph_attention": {
        "output_dirname": "subgraph_attention_final",
        "expected_mean_graph_auroc": 0.8126666666666664,
        "expected_config_sha256": "fe20d3d34972f7e692cd64077d2cbf40fc757639aa77981989688ac6937b7ea5",
    },
    "uncertainty_heuristic": {
        "output_dirname": "uncertainty_heuristic_final",
        "expected_mean_graph_auroc": 0.8116666666666669,
        "expected_config_sha256": "94a814e407bbfaf5bedc511855de85322f25ef74b4aa0f86bc6bcc4aff95534b",
    },
    "dispersion_shrinkage": {
        "output_dirname": "dispersion_shrinkage_final",
        "expected_mean_graph_auroc": 0.77125,
        "expected_config_sha256": "15e884ecb71a5a3d3a7521ee9661e38b9800d6a283c953a8a1f389baa59b083c",
    },
}


class ValidationFailure(RuntimeError):
    """Raised after all checks have reported their mismatches."""


class Reporter:
    def __init__(self) -> None:
        self.failures: List[str] = []

    def ok(self, message: str) -> None:
        print(f"[OK] {message}")

    def fail(self, message: str) -> None:
        print(f"[FAIL] {message}")
        self.failures.append(message)

    def require(self, condition: bool, ok_message: str, fail_message: str) -> None:
        if condition:
            self.ok(ok_message)
        else:
            self.fail(fail_message)

    def finish(self) -> None:
        if self.failures:
            detail = "\n".join(f"- {failure}" for failure in self.failures)
            raise ValidationFailure(f"{len(self.failures)} submission artifact checks failed:\n{detail}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def assert_close(reporter: Reporter, observed: float, expected: float, label: str, tol: float = 1e-12) -> None:
    reporter.require(
        math.isclose(observed, expected, rel_tol=tol, abs_tol=tol),
        f"{label}: {observed:.16g}",
        f"{label}: observed {observed:.16g}, expected {expected:.16g}",
    )


def graph_id_from_inventory_path(path_value: str) -> str:
    return Path(path_value).stem


def validate_graph_and_mask_hashes(
    reporter: Reporter,
    repo_root: Path,
    output_root: Path,
    skip_graph_hashes: bool,
) -> None:
    inventory_path = output_root / "reproduction_bundle" / "provenance" / "input_file_inventory.csv"
    reporter.require(
        inventory_path.is_file(),
        f"input inventory exists: {inventory_path}",
        f"missing input inventory: {inventory_path}",
    )
    if not inventory_path.is_file():
        return

    rows = read_csv_rows(inventory_path)
    graph_rows = [row for row in rows if row.get("kind") == "graph_h5py"]
    reporter.require(
        len(graph_rows) == EXPECTED_GRAPH_COUNT,
        f"inventory lists {EXPECTED_GRAPH_COUNT} graph files",
        f"inventory lists {len(graph_rows)} graph files, expected {EXPECTED_GRAPH_COUNT}",
    )

    if skip_graph_hashes:
        reporter.ok("graph SHA256 checks skipped by request")
    else:
        for row in graph_rows:
            graph_id = graph_id_from_inventory_path(row["path"])
            live_path = repo_root / "data" / "CosMx" / "graphs" / f"{graph_id}.h5py"
            if not live_path.is_file():
                reporter.fail(f"missing graph file: {live_path}")
                continue
            observed = sha256_file(live_path)
            expected = row["sha256"]
            reporter.require(
                observed == expected,
                f"graph SHA256 matches: {live_path.name}",
                f"graph SHA256 mismatch for {live_path}: observed {observed}, expected {expected}",
            )

    mask_path = repo_root / "data" / "CosMx" / "subgraph_masks" / "microenvironment_Mean.S100B_10_50_0.p"
    reporter.require(mask_path.is_file(), f"fixed mask exists: {mask_path}", f"missing fixed mask: {mask_path}")
    if mask_path.is_file():
        observed = sha256_file(mask_path)
        reporter.require(
            observed == EXPECTED_MASK_SHA256,
            f"fixed mask SHA256 matches {EXPECTED_MASK_SHA256}",
            f"fixed mask SHA256 mismatch for {mask_path}: observed {observed}, expected {EXPECTED_MASK_SHA256}",
        )


def validate_split_jsons(reporter: Reporter, output_root: Path) -> None:
    all_graphs: set[str] | None = None
    for repeat in EXPECTED_REPEATS:
        repeat_dir = output_root / f"repeat_{repeat}"
        data_split_path = repeat_dir / "data_split.json"
        no_val_path = repeat_dir / "data_split_no_val.json"
        reporter.require(data_split_path.is_file(), f"repeat {repeat} data_split.json exists", f"missing {data_split_path}")
        reporter.require(no_val_path.is_file(), f"repeat {repeat} data_split_no_val.json exists", f"missing {no_val_path}")
        if not data_split_path.is_file() or not no_val_path.is_file():
            continue

        data_split = load_json(data_split_path)
        no_val_split = load_json(no_val_path)
        reporter.require(len(data_split) == 5, f"repeat {repeat} has 5 validation folds", f"repeat {repeat} data_split has {len(data_split)} folds")
        reporter.require(len(no_val_split) == 5, f"repeat {repeat} has 5 no-validation folds", f"repeat {repeat} data_split_no_val has {len(no_val_split)} folds")

        repeat_test_union: set[str] = set()
        repeat_graph_union: set[str] = set()
        for split_idx, (fold, no_val_fold) in enumerate(zip(data_split, no_val_split)):
            if len(fold) != 3:
                reporter.fail(f"repeat {repeat} fold {split_idx} data_split should have train/val/test, found {len(fold)} parts")
                continue
            if len(no_val_fold) != 2:
                reporter.fail(f"repeat {repeat} fold {split_idx} data_split_no_val should have train/test, found {len(no_val_fold)} parts")
                continue

            train, val, test = map(set, fold)
            no_val_train, no_val_test = map(set, no_val_fold)
            repeat_test_union.update(test)
            repeat_graph_union.update(train | val | test)

            reporter.require(
                train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test),
                f"repeat {repeat} fold {split_idx} train/val/test are disjoint",
                f"repeat {repeat} fold {split_idx} train/val/test overlap",
            )
            reporter.require(
                no_val_train == train | val and no_val_test == test,
                f"repeat {repeat} fold {split_idx} no-val split equals train+val/test",
                f"repeat {repeat} fold {split_idx} no-val split does not match data_split train+val/test",
            )
            reporter.require(
                no_val_train.isdisjoint(no_val_test),
                f"repeat {repeat} fold {split_idx} no-val train/test are disjoint",
                f"repeat {repeat} fold {split_idx} no-val train/test overlap",
            )

        reporter.require(
            len(repeat_graph_union) == EXPECTED_GRAPH_COUNT,
            f"repeat {repeat} split union covers {EXPECTED_GRAPH_COUNT} graphs",
            f"repeat {repeat} split union covers {len(repeat_graph_union)} graphs, expected {EXPECTED_GRAPH_COUNT}",
        )
        reporter.require(
            repeat_test_union == repeat_graph_union,
            f"repeat {repeat} test folds partition the graph set",
            f"repeat {repeat} test folds do not partition the graph set",
        )
        if all_graphs is None:
            all_graphs = repeat_graph_union
        else:
            reporter.require(
                repeat_graph_union == all_graphs,
                f"repeat {repeat} uses the same graph universe as repeat 0",
                f"repeat {repeat} graph universe differs from repeat 0",
            )


def validate_configs(reporter: Reporter, repo_root: Path, output_root: Path) -> None:
    for family, spec in EXPECTED_MODELS.items():
        config_path = output_root / "selected_configs" / f"{family}.json"
        tracked_config_path = repo_root / "docs" / "external_top_models_repro" / "selected_configs" / f"{family}.json"
        search_space_path = output_root / "search_spaces" / "final" / f"{family}.json"
        tracked_search_space_path = repo_root / "docs" / "external_top_models_repro" / "search_spaces" / "final" / f"{family}.json"
        for path in (config_path, tracked_config_path, search_space_path, tracked_search_space_path):
            reporter.require(path.is_file(), f"required config/search file exists: {path}", f"missing required config/search file: {path}")
        if config_path.is_file():
            observed = sha256_file(config_path)
            expected = spec["expected_config_sha256"]
            reporter.require(
                observed == expected,
                f"{family} selected config SHA256 matches {expected}",
                f"{family} selected config SHA256 mismatch: observed {observed}, expected {expected}",
            )


def raw_graph_auroc(path: Path) -> float:
    payload = load_json(path)
    try:
        return float(payload[0][3])
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot extract graph AUROC from {path}") from exc


def validate_raw_metrics(reporter: Reporter, output_root: Path) -> Dict[str, float]:
    raw_means: Dict[str, float] = {}
    for family, spec in EXPECTED_MODELS.items():
        output_dirname = spec["output_dirname"]
        values: List[float] = []
        for repeat in EXPECTED_REPEATS:
            for split_idx in EXPECTED_SPLITS:
                metric_path = output_root / f"repeat_{repeat}" / "perf" / output_dirname / f"split_{split_idx}.json"
                best_config_path = output_root / f"repeat_{repeat}" / "perf" / output_dirname / f"split_{split_idx}_best_config.json"
                reporter.require(metric_path.is_file(), f"raw metric JSON exists: {metric_path}", f"missing raw metric JSON: {metric_path}")
                reporter.require(best_config_path.is_file(), f"raw best-config JSON exists: {best_config_path}", f"missing raw best-config JSON: {best_config_path}")
                if metric_path.is_file():
                    try:
                        values.append(raw_graph_auroc(metric_path))
                    except ValueError as exc:
                        reporter.fail(str(exc))
        reporter.require(
            len(values) == 50,
            f"{family} has 50 raw graph AUROC values",
            f"{family} has {len(values)} raw graph AUROC values, expected 50",
        )
        if values:
            raw_means[family] = mean(values)
            assert_close(reporter, raw_means[family], spec["expected_mean_graph_auroc"], f"{family} raw mean graph AUROC")
    return raw_means


def validate_final_summary(reporter: Reporter, output_root: Path, raw_means: Mapping[str, float]) -> None:
    final_summary_path = output_root / "final_summary.csv"
    reporter.require(final_summary_path.is_file(), f"final_summary.csv exists: {final_summary_path}", f"missing final_summary.csv: {final_summary_path}")
    if not final_summary_path.is_file():
        return
    rows = {row["family"]: row for row in read_csv_rows(final_summary_path)}
    reporter.require(
        set(rows) >= set(EXPECTED_MODELS),
        "final_summary.csv contains all expected top-model families",
        f"final_summary.csv families {sorted(rows)} do not contain {sorted(EXPECTED_MODELS)}",
    )
    for family, spec in EXPECTED_MODELS.items():
        row = rows.get(family)
        if row is None:
            continue
        reporter.require(
            row.get("output_dirname") == spec["output_dirname"],
            f"{family} output_dirname is {spec['output_dirname']}",
            f"{family} output_dirname is {row.get('output_dirname')}, expected {spec['output_dirname']}",
        )
        reporter.require(
            int(row.get("n_splits", -1)) == 50,
            f"{family} final_summary n_splits is 50",
            f"{family} final_summary n_splits is {row.get('n_splits')}, expected 50",
        )
        summary_mean = float(row["test_graph_auc_mean"])
        assert_close(reporter, summary_mean, spec["expected_mean_graph_auroc"], f"{family} final_summary mean graph AUROC")
        if family in raw_means:
            assert_close(reporter, summary_mean, raw_means[family], f"{family} final_summary equals raw JSON aggregate")


def print_summary(output_root: Path) -> None:
    final_summary_path = output_root / "final_summary.csv"
    if not final_summary_path.is_file():
        raise FileNotFoundError(f"Missing final summary: {final_summary_path}")
    rows = read_csv_rows(final_summary_path)
    print("family,output_dirname,n_splits,mean_graph_auroc,std_graph_auroc,learning_rate")
    for row in rows:
        print(
            "{family},{output_dirname},{n_splits},{test_graph_auc_mean},{test_graph_auc_std},{learning_rate}".format(
                **row
            )
        )


def validate_all(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    output_root = Path(args.output_root).resolve()
    reporter = Reporter()
    reporter.require(output_root.is_dir(), f"source-of-truth output root exists: {output_root}", f"missing output root: {output_root}")
    validate_graph_and_mask_hashes(reporter, repo_root, output_root, args.skip_graph_hashes)
    validate_split_jsons(reporter, output_root)
    validate_configs(reporter, repo_root, output_root)
    raw_means = validate_raw_metrics(reporter, output_root)
    validate_final_summary(reporter, output_root, raw_means)
    reporter.finish()
    print("Submission artifact validation passed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1], help="Repository root.")
    parser.add_argument("--output-root", default="outputs/model_search_10x5_docker", help="Source-of-truth output root.")
    parser.add_argument("--skip-graph-hashes", action="store_true", help="Skip hashing large .h5py graph files.")
    parser.add_argument("--summarize-only", action="store_true", help="Print final top-model summary and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.summarize_only:
        print_summary(Path(args.output_root).resolve())
        return 0
    try:
        validate_all(args)
    except ValidationFailure as exc:
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
