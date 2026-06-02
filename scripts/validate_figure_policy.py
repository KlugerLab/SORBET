#!/usr/bin/env python3
"""Validate manuscript-facing figure policy for the SORBET revision packet."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


DISALLOWED_MODEL_TERMS = {
    "subgraph_attention",
    "subgraph attention",
    "dispersion_shrinkage",
    "dispersion shrinkage",
    "cosmx_top_models",
}
ALLOWED_BASELINES = {
    "cosmx": {"Augur", "CITRUS", "Space-GM"},
    "imc": {"Augur", "CITRUS", "Space-GM"},
    "codex": {"Augur", "Space-GM"},
}
PROMOTED_TERMS = {"uncertainty_heuristic_final", "uncertainty_heuristic", "SORBET", "SORBET uncertainty"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def strip_latex_comments(text: str) -> str:
    stripped: list[str] = []
    for line in text.splitlines():
        escaped = False
        keep = []
        for char in line:
            if char == "\\":
                escaped = not escaped
                keep.append(char)
                continue
            if char == "%" and not escaped:
                break
            escaped = False
            keep.append(char)
        stripped.append("".join(keep))
    return "\n".join(stripped)


def validate_manifest_row(row: dict[str, str], require_final: bool) -> list[str]:
    issues: list[str] = []
    figure_id = row.get("figure_id", "")
    status = row.get("status", "")
    layout_status = row.get("layout_status", "")
    if require_final and status != "ready":
        issues.append(f"{figure_id}:status_not_ready:{status}")
    if require_final and layout_status != "faithful":
        issues.append(f"{figure_id}:layout_not_faithful:{layout_status}")
    for key in ("png", "pdf", "source_data"):
        path = Path(row.get(key, ""))
        if not path.is_file():
            issues.append(f"{figure_id}:missing_{key}:{path}")
    for key, hash_key in (("png", "png_sha256"), ("pdf", "pdf_sha256")):
        path = Path(row.get(key, ""))
        expected = row.get(hash_key, "")
        if path.is_file() and expected and sha256_file(path) != expected:
            issues.append(f"{figure_id}:{key}_sha256_mismatch")
    text = source_text(Path(row.get("source_data", ""))).lower()
    for term in DISALLOWED_MODEL_TERMS:
        if term in text:
            issues.append(f"{figure_id}:disallowed_model_variant:{term}")
    return issues


def validate_baselines(path: Path) -> list[str]:
    issues: list[str] = []
    if not path.is_file():
        return [f"missing_baseline_summary:{path}"]
    for row in read_csv(path):
        dataset = row.get("dataset", "")
        method = row.get("method", "")
        if method not in ALLOWED_BASELINES.get(dataset, set()):
            issues.append(f"baseline_not_allowed:{dataset}:{method}")
        if row.get("expected_splits") != "50" or row.get("missing_splits") != "0":
            issues.append(f"baseline_not_complete_50x5:{dataset}:{method}")
    return issues


def validate_tex(tex_path: Path) -> list[str]:
    issues: list[str] = []
    if not tex_path.is_file():
        return [f"missing_tex:{tex_path}"]
    text = strip_latex_comments(tex_path.read_text(encoding="utf-8", errors="replace")).lower()
    for term in DISALLOWED_MODEL_TERMS:
        if term in text:
            issues.append(f"tex_mentions_disallowed_variant:{term}")
    if "0.8223" in text:
        issues.append("tex_mentions_0.8223")
    if "stochastic code" in text or "stochastic-anchor" in text and "sensitivity" not in text:
        issues.append("tex_may_present_stochastic_as_final")
    return issues


def write_report(path: Path, issues: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["status", "issue"], lineterminator="\n")
        writer.writeheader()
        if issues:
            for issue in issues:
                writer.writerow({"status": "fail", "issue": issue})
        else:
            writer.writerow({"status": "pass", "issue": ""})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline-summary", default="docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv", type=Path)
    parser.add_argument("--tex", default="/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-final", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    issues: list[str] = []
    if not args.manifest.is_file():
        issues.append(f"missing_manifest:{args.manifest}")
    else:
        for row in read_csv(args.manifest):
            issues.extend(validate_manifest_row(row, args.require_final))
    issues.extend(validate_baselines(args.baseline_summary))
    issues.extend(validate_tex(args.tex))
    write_report(args.output, issues)
    if issues:
        print(f"Figure policy failures: {len(issues)}")
        for issue in issues:
            print(issue)
        return 1
    print("Figure policy validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
