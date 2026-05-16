#!/usr/bin/env python3
"""Model-faithful CNE attribution for set2set SORBET explainability.

This script explains the promoted set2set model at the CNE level. It treats the
trained CNEs as the attribution input, runs Integrated Gradients through the
subgraph readout/head, and validates faithfulness with targeted occlusion.

The output is intentionally small enough for git manifests, while large arrays
are written to a staging directory outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SORBET.learning.models import GCNSorbetBase
from SORBET.learning.train_utils import load_model
from SORBET.reasoning.cell_niche_significance import cell_niche_significance_idw


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_subgraph_data(path: Path):
    return torch.load(path, weights_only=False)


def logits_from_cne(model: GCNSorbetBase, cne: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Run only the subgraph pooling/readout path from CNE embeddings to logits."""
    subgraph_embedding = model.get_subgraph_embedding(cne, edge_index, batch)
    out = subgraph_embedding
    for layer in model.out_linear_layers:
        out = layer(out)
    return out.reshape(-1)


def integrated_gradients_cne(
    model: GCNSorbetBase,
    cne: torch.Tensor,
    edge_index: torch.Tensor,
    batch: torch.Tensor,
    *,
    steps: int,
    baseline: str,
) -> tuple[torch.Tensor, float, float]:
    """Integrated gradients for the positive-class logit with respect to CNEs."""
    cne = cne.detach()
    if baseline == "zero":
        base = torch.zeros_like(cne)
    elif baseline == "mean":
        base = cne.mean(dim=0, keepdim=True).expand_as(cne).detach()
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")

    was_training = model.training
    # PyG Set2Set uses an LSTM internally. CuDNN requires RNN backward in train
    # mode, even when the model weights are frozen. The CNE-to-logit path has no
    # dropout, so this does not introduce stochasticity for the attribution pass.
    model.train()
    with torch.no_grad():
        original_logit = float(logits_from_cne(model, cne, edge_index, batch).item())
        baseline_logit = float(logits_from_cne(model, base, edge_index, batch).item())

    try:
        total_grad = torch.zeros_like(cne)
        delta = cne - base
        for step in range(1, int(steps) + 1):
            alpha = float(step) / float(steps)
            scaled = (base + alpha * delta).detach().requires_grad_(True)
            logit = logits_from_cne(model, scaled, edge_index, batch).sum()
            grad = torch.autograd.grad(logit, scaled, retain_graph=False, create_graph=False)[0]
            total_grad = total_grad + grad.detach()
        attrs = delta * (total_grad / float(steps))
    finally:
        if not was_training:
            model.eval()
    return attrs.detach(), original_logit, baseline_logit


def occlude_cne(cne: torch.Tensor, idx: np.ndarray, baseline: str) -> torch.Tensor:
    occluded = cne.detach().clone()
    if idx.size == 0:
        return occluded
    if baseline == "zero":
        fill = torch.zeros((idx.size, cne.shape[1]), dtype=cne.dtype, device=cne.device)
    elif baseline == "mean":
        fill = cne.mean(dim=0, keepdim=True).expand(idx.size, cne.shape[1]).detach()
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")
    occluded[torch.as_tensor(idx, dtype=torch.long, device=cne.device)] = fill
    return occluded


def summarize_drop(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def p_label(p: float) -> str:
    if float(p).is_integer():
        return str(int(p))
    return str(p).replace(".", "p")


def compute_idws_from_anchors(
    cell_embeddings: np.ndarray,
    cell_labels: np.ndarray,
    anchors: np.ndarray,
    anchor_labels: np.ndarray,
    p: float,
    n_pcs: int,
    distance: str,
) -> tuple[np.ndarray, dict[str, float]]:
    from sklearn.decomposition import PCA

    n_components = min(int(n_pcs), cell_embeddings.shape[1], anchors.shape[1])
    pca = PCA(n_components=n_components)
    cell_pcs = pca.fit_transform(cell_embeddings)
    anchor_pcs = pca.transform(anchors)
    scores = cell_niche_significance_idw(
        cell_pcs,
        anchor_pcs,
        anchor_labels.astype(int),
        p=[float(p)],
        distance=distance,
        k=10,
    )[float(p)]
    metrics = {
        "auroc_vs_cell_label": float(roc_auc_score(cell_labels, scores)),
        "pr_auc_vs_cell_label": float(average_precision_score(cell_labels, scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "n_score_positive": int(np.sum(scores > 0)),
        "n_score_negative": int(np.sum(scores < 0)),
        "n_score_ge_0p5": int(np.sum(scores >= 0.5)),
        "n_score_le_neg_0p5": int(np.sum(scores <= -0.5)),
    }
    return scores, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--subgraphs-dir", required=True, type=Path)
    parser.add_argument("--cell-embedding-npz", required=True, type=Path)
    parser.add_argument("--subgraph-embedding-npz", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--write-summary", type=Path, default=None)
    parser.add_argument("--write-manifest", type=Path, default=None)
    parser.add_argument("--ig-steps", type=int, default=24)
    parser.add_argument("--baseline", choices=["zero", "mean"], default="zero")
    parser.add_argument("--max-subgraphs", type=int, default=0, help="Optional smoke-test limit; 0 means all subgraphs.")
    parser.add_argument("--occlusion-fractions", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--random-trials", type=int, default=5)
    parser.add_argument("--idws-p", type=float, default=3.0)
    parser.add_argument("--idws-n-pcs", type=int, default=10)
    parser.add_argument("--idws-distance", default="euclidean")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()) and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing non-empty output root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device(args.device)
    model = load_model(GCNSorbetBase, str(args.model_root.resolve()))
    model.to(device)
    model.eval()

    cell_npz = load_npz(args.cell_embedding_npz.resolve())
    sub_npz = load_npz(args.subgraph_embedding_npz.resolve())
    cell_embeddings_ref = np.asarray(cell_npz["embeddings"], dtype=np.float32)
    cell_labels = np.asarray(cell_npz["labels"]).reshape(cell_embeddings_ref.shape[0], -1)[:, 0].astype(int)
    cell_subgraphs = np.asarray(cell_npz["subgraphs"]).astype(str)
    cell_vertices = np.asarray(cell_npz["vertices"]).astype(int)
    subgraph_ids = np.asarray(sub_npz["subgraphs"]).astype(str)
    subgraph_labels = np.asarray(sub_npz["labels"]).reshape(-1).astype(int)

    if args.max_subgraphs and args.max_subgraphs > 0:
        subgraph_ids = subgraph_ids[: int(args.max_subgraphs)]
        subgraph_labels = subgraph_labels[: int(args.max_subgraphs)]

    positive_attr_rows: list[np.ndarray] = []
    class_attr_rows: list[np.ndarray] = []
    abs_attr_rows: list[np.ndarray] = []
    out_subgraphs: list[str] = []
    out_vertices: list[int] = []
    out_labels: list[int] = []
    out_pred_probs: list[float] = []
    subgraph_rows: list[dict[str, Any]] = []
    occlusion_rows: list[dict[str, Any]] = []
    anchor_rows: list[np.ndarray] = []
    anchor_weight_sums: list[float] = []

    global_cell_offset = 0
    for idx, (subgraph_id, label) in enumerate(zip(subgraph_ids, subgraph_labels), start=1):
        path = args.subgraphs_dir.resolve() / f"{subgraph_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing subgraph tensor: {path}")
        data = load_subgraph_data(path).to(device)
        batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=device)
        edge_index = data.edge_index.to(device)
        with torch.no_grad():
            cne = model.get_cell_embedding(data.x.to(device), edge_index, batch).detach()

        attrs, original_logit, baseline_logit = integrated_gradients_cne(
            model,
            cne,
            edge_index,
            batch,
            steps=int(args.ig_steps),
            baseline=str(args.baseline),
        )
        prob = float(torch.sigmoid(torch.tensor(original_logit)).item())
        pred_class = int(prob >= 0.5)
        pred_direction = 1.0 if pred_class == 1 else -1.0
        label_direction = 1.0 if int(label) == 1 else -1.0

        positive_cell_attr = attrs.sum(dim=1).detach().cpu().numpy().astype(np.float64)
        class_cell_attr = positive_cell_attr * pred_direction
        abs_cell_attr = np.abs(attrs.detach().cpu().numpy()).sum(axis=1).astype(np.float64)
        label_support_attr = positive_cell_attr * label_direction

        n_cells = int(cne.shape[0])
        expected_subgraphs = cell_subgraphs[global_cell_offset : global_cell_offset + n_cells]
        if len(expected_subgraphs) != n_cells or not np.all(expected_subgraphs == subgraph_id):
            raise ValueError(
                "Cell embedding alignment mismatch at "
                f"{subgraph_id}: expected contiguous {n_cells} rows starting at {global_cell_offset}"
            )
        expected_vertices = cell_vertices[global_cell_offset : global_cell_offset + n_cells]
        expected_labels = cell_labels[global_cell_offset : global_cell_offset + n_cells]

        positive_attr_rows.append(positive_cell_attr)
        class_attr_rows.append(class_cell_attr)
        abs_attr_rows.append(abs_cell_attr)
        out_subgraphs.extend([str(subgraph_id)] * n_cells)
        out_vertices.extend([int(v) for v in expected_vertices])
        out_labels.extend([int(v) for v in expected_labels])
        out_pred_probs.extend([prob] * n_cells)

        weights = np.clip(label_support_attr, 0.0, None)
        if not np.any(weights > 0):
            weights = np.maximum(abs_cell_attr, 1e-12)
        weight_sum = float(np.sum(weights))
        weights = weights / max(weight_sum, 1e-12)
        anchor = np.sum(cne.detach().cpu().numpy().astype(np.float64) * weights[:, None], axis=0)
        anchor_rows.append(anchor)
        anchor_weight_sums.append(weight_sum)

        original_class_logit = original_logit * pred_direction
        for fraction in args.occlusion_fractions:
            k = max(1, int(math.ceil(float(fraction) * n_cells)))
            top_idx = np.argsort(-class_cell_attr)[:k]
            low_idx = np.argsort(class_cell_attr)[:k]
            choices = [
                ("top_class_attr", top_idx, 0),
                ("low_class_attr", low_idx, 0),
            ]
            for trial in range(int(args.random_trials)):
                choices.append(("random", rng.choice(n_cells, size=k, replace=False), trial + 1))
            for method, selected, trial in choices:
                occluded = occlude_cne(cne, np.asarray(selected, dtype=int), baseline=str(args.baseline))
                with torch.no_grad():
                    occluded_logit = float(logits_from_cne(model, occluded, edge_index, batch).item())
                occluded_class_logit = occluded_logit * pred_direction
                occlusion_rows.append(
                    {
                        "subgraph_id": str(subgraph_id),
                        "label": int(label),
                        "pred_prob": f"{prob:.10f}",
                        "pred_class": int(pred_class),
                        "fraction": f"{float(fraction):g}",
                        "n_cells": n_cells,
                        "n_occluded": int(k),
                        "method": method,
                        "trial": int(trial),
                        "original_logit": f"{original_logit:.10f}",
                        "occluded_logit": f"{occluded_logit:.10f}",
                        "original_class_logit": f"{original_class_logit:.10f}",
                        "occluded_class_logit": f"{occluded_class_logit:.10f}",
                        "class_logit_drop": f"{(original_class_logit - occluded_class_logit):.10f}",
                    }
                )

        subgraph_rows.append(
            {
                "subgraph_id": str(subgraph_id),
                "label": int(label),
                "pred_prob": f"{prob:.10f}",
                "pred_class": int(pred_class),
                "n_cells": n_cells,
                "original_logit": f"{original_logit:.10f}",
                "baseline_logit": f"{baseline_logit:.10f}",
                "sum_positive_logit_attr": f"{float(np.sum(positive_cell_attr)):.10f}",
                "sum_class_attr": f"{float(np.sum(class_cell_attr)):.10f}",
                "mean_abs_attr": f"{float(np.mean(abs_cell_attr)):.10f}",
                "max_abs_attr": f"{float(np.max(abs_cell_attr)):.10f}",
                "anchor_label_support_weight_sum": f"{float(weight_sum):.10f}",
            }
        )

        global_cell_offset += n_cells
        if idx % 25 == 0 or idx == len(subgraph_ids):
            print(f"[attribution] processed {idx}/{len(subgraph_ids)} subgraphs", flush=True)

    positive_attr = np.concatenate(positive_attr_rows)
    class_attr = np.concatenate(class_attr_rows)
    abs_attr = np.concatenate(abs_attr_rows)
    out_subgraphs_np = np.asarray(out_subgraphs)
    out_vertices_np = np.asarray(out_vertices, dtype=int)
    out_labels_np = np.asarray(out_labels, dtype=int)
    out_pred_probs_np = np.asarray(out_pred_probs, dtype=float)
    anchors = np.vstack(anchor_rows)

    if args.max_subgraphs and args.max_subgraphs > 0:
        idws_metrics: dict[str, float] = {}
        idws_scores = np.array([], dtype=float)
    else:
        idws_scores, idws_metrics = compute_idws_from_anchors(
            cell_embeddings_ref,
            cell_labels,
            anchors,
            subgraph_labels,
            p=float(args.idws_p),
            n_pcs=int(args.idws_n_pcs),
            distance=str(args.idws_distance),
        )

    np.savez_compressed(
        output_root / "cell_cne_integrated_gradients.npz",
        positive_logit_attr=positive_attr,
        pred_class_attr=class_attr,
        abs_attr=abs_attr,
        subgraphs=out_subgraphs_np,
        vertices=out_vertices_np,
        labels=out_labels_np,
        pred_probs=out_pred_probs_np,
    )
    np.savez_compressed(
        output_root / "attribution_weighted_cne_anchors.npz",
        embeddings=anchors,
        labels=subgraph_labels,
        subgraphs=subgraph_ids,
        label_support_weight_sum=np.asarray(anchor_weight_sums, dtype=float),
    )
    if idws_scores.size:
        np.savez_compressed(
            output_root / "attribution_weighted_idws_scores.npz",
            significance=idws_scores,
            subgraphs=cell_subgraphs,
            vertices=cell_vertices,
            labels=cell_labels,
            p=np.asarray([float(args.idws_p)]),
        )

    write_csv(output_root / "subgraph_attribution_summary.csv", subgraph_rows)
    write_csv(output_root / "occlusion_fidelity.csv", occlusion_rows)

    occlusion_summary_rows: list[dict[str, Any]] = []
    for fraction in args.occlusion_fractions:
        frac_rows = [r for r in occlusion_rows if float(r["fraction"]) == float(fraction)]
        top_by_sg = {
            r["subgraph_id"]: float(r["class_logit_drop"])
            for r in frac_rows
            if r["method"] == "top_class_attr"
        }
        low_by_sg = {
            r["subgraph_id"]: float(r["class_logit_drop"])
            for r in frac_rows
            if r["method"] == "low_class_attr"
        }
        random_by_sg: dict[str, list[float]] = {}
        for r in frac_rows:
            if r["method"] == "random":
                random_by_sg.setdefault(r["subgraph_id"], []).append(float(r["class_logit_drop"]))
        top_vals = list(top_by_sg.values())
        low_vals = [low_by_sg[k] for k in top_by_sg if k in low_by_sg]
        random_vals = [float(np.mean(random_by_sg[k])) for k in top_by_sg if k in random_by_sg]
        paired_top_minus_random = [top_by_sg[k] - float(np.mean(random_by_sg[k])) for k in top_by_sg if k in random_by_sg]
        paired_top_minus_low = [top_by_sg[k] - low_by_sg[k] for k in top_by_sg if k in low_by_sg]
        top_mean, top_std = summarize_drop(top_vals)
        low_mean, low_std = summarize_drop(low_vals)
        random_mean, random_std = summarize_drop(random_vals)
        tr_mean, tr_std = summarize_drop(paired_top_minus_random)
        tl_mean, tl_std = summarize_drop(paired_top_minus_low)
        occlusion_summary_rows.append(
            {
                "fraction": f"{float(fraction):g}",
                "n_subgraphs": len(top_vals),
                "top_drop_mean": f"{top_mean:.10f}",
                "top_drop_std": f"{top_std:.10f}",
                "random_drop_mean": f"{random_mean:.10f}",
                "random_drop_std": f"{random_std:.10f}",
                "low_drop_mean": f"{low_mean:.10f}",
                "low_drop_std": f"{low_std:.10f}",
                "top_minus_random_mean": f"{tr_mean:.10f}",
                "top_minus_random_std": f"{tr_std:.10f}",
                "top_minus_low_mean": f"{tl_mean:.10f}",
                "top_minus_low_std": f"{tl_std:.10f}",
                "top_gt_random_fraction": f"{float(np.mean(np.asarray(paired_top_minus_random) > 0)):.10f}"
                if paired_top_minus_random
                else "",
                "top_gt_low_fraction": f"{float(np.mean(np.asarray(paired_top_minus_low) > 0)):.10f}"
                if paired_top_minus_low
                else "",
            }
        )
    write_csv(output_root / "occlusion_fidelity_summary.csv", occlusion_summary_rows)

    summary = {
        "run_root": str(output_root),
        "model_root": str(args.model_root.resolve()),
        "subgraphs_dir": str(args.subgraphs_dir.resolve()),
        "n_subgraphs": int(len(subgraph_ids)),
        "n_cells": int(positive_attr.size),
        "ig_steps": int(args.ig_steps),
        "baseline": str(args.baseline),
        "positive_logit_attr_min": float(np.min(positive_attr)),
        "positive_logit_attr_max": float(np.max(positive_attr)),
        "positive_logit_attr_mean": float(np.mean(positive_attr)),
        "positive_logit_attr_std": float(np.std(positive_attr)),
        "class_attr_mean": float(np.mean(class_attr)),
        "class_attr_std": float(np.std(class_attr)),
        "abs_attr_mean": float(np.mean(abs_attr)),
        "abs_attr_std": float(np.std(abs_attr)),
        "idws_anchor_mode": "integrated_gradients_label_support_weighted_cne",
        "idws_p": float(args.idws_p),
        **{f"idws_{k}": v for k, v in idws_metrics.items()},
    }
    with (output_root / "model_faithful_cps_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if args.write_summary:
        summary_rows = [{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in summary.items()}]
        write_csv(args.write_summary.resolve(), summary_rows)
    manifest_rows = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file():
            manifest_rows.append(
                {
                    "path": str(path),
                    "relative_path": str(path.relative_to(output_root)),
                    "size_bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    write_csv(output_root / "artifact_manifest.csv", manifest_rows)
    if args.write_manifest:
        write_csv(args.write_manifest.resolve(), manifest_rows)

    run_manifest = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "model_root": str(args.model_root.resolve()),
        "model_state_sha256": sha256_file(args.model_root.resolve().with_name(args.model_root.name + "_model_statedict.pt")),
        "model_init_sha256": sha256_file(args.model_root.resolve().with_name(args.model_root.name + "_model_init.p")),
        "cell_embedding_npz": str(args.cell_embedding_npz.resolve()),
        "cell_embedding_npz_sha256": sha256_file(args.cell_embedding_npz.resolve()),
        "subgraph_embedding_npz": str(args.subgraph_embedding_npz.resolve()),
        "subgraph_embedding_npz_sha256": sha256_file(args.subgraph_embedding_npz.resolve()),
        "summary": summary,
    }
    with (output_root / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
