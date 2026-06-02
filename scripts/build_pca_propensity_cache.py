#!/usr/bin/env python3
"""Build the CosMx PCA/mislabeling propensity cache used by Fig. 3 panels d/e.

This is the reproducible, in-repo generator for
``assets/explainability_cache/cosmx_pca_propensity.npz``. It loads per-cell
marker expression for every CosMx graph directly from the OmicsGraph ``.h5py``
files (no torch / SORBET import required), aligns it to the model-faithful
cell-niche embedding instances, runs PCA, and computes the k-NN
labeled-responder fractions for the three CPS/label groups.

Normalization
-------------
The manuscript Fig. 3d/e use ``log10(raw counts + 1)`` (node-data key
``non_normalized``). This is the transform whose PCA spread (PC1 ~21% EV,
range ~[-3, 10]) and k-NN responder fractions (pos~0.76 / neg~0.14) reproduce
the original manuscript panel and the percentages cited in the text. The
previously shipped pipeline command used ``spanorm_to_range`` which, after the
``log10`` step, compresses all values into ~[0, 0.1] and collapses the PCA to
the origin; that is a transform artifact, not a normalization preference.

Depth-control robustness
------------------------
PC1 of count data correlates strongly with per-cell total counts (sequencing
depth). To show the responder/non-responder separation is not merely a depth
effect, this script also regresses log-total-counts out of the expression
matrix and recomputes the k-NN fractions. The separation is preserved (see the
QA sidecar), which is the defensible result for the manuscript.

Usage
-----
    python scripts/build_pca_propensity_cache.py \
        --graphs-dir /banach1/shay/CosMx_graphs \
        --explainability-run /banach1/shay/submission_ready_20260428/explainability_runs/\
promoted_uncertainty_heuristic_model_faithful_idws_20260516_001/cosmx \
        --output assets/explainability_cache/cosmx_pca_propensity.npz
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import h5py
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPHS = Path("/banach1/shay/CosMx_graphs")
DEFAULT_RUN = Path(
    "/banach1/shay/submission_ready_20260428/explainability_runs/"
    "promoted_uncertainty_heuristic_model_faithful_idws_20260516_001/cosmx"
)
DEFAULT_OUTPUT = REPO_ROOT / "assets/explainability_cache/cosmx_pca_propensity.npz"


def load_aligned_expression(graphs_dir: Path, run_dir: Path, node_key: str):
    """Return (expression, idws, labels) aligned to CNE instances."""
    emb = np.load(run_dir / "cell_embeddings.npz", allow_pickle=True)
    labels = np.asarray(emb["labels"]).reshape(emb["labels"].shape[0], -1)[:, 0]
    subgraphs = emb["subgraphs"]
    vertices = emb["vertices"]
    idws = np.load(run_dir / "embeddings/model_faithful_idw_scores.npz", allow_pickle=True)["p_3.0"]
    graphs_list = np.array([str(s).split("_sg_")[0] for s in subgraphs])

    n = labels.shape[0]
    n_markers = None
    expr = None
    for graph in sorted(set(graphs_list)):
        mask = graphs_list == graph
        with h5py.File(graphs_dir / f"{graph}.h5py", "r") as handle:
            data = handle[f"/node_data/{node_key}/data"][:]
            gverts = handle["vertices"][:]
        if expr is None:
            n_markers = data.shape[1]
            expr = np.zeros((n, n_markers), dtype=np.float64)
        v2pos = {int(v): i for i, v in enumerate(gverts)}
        rows = np.array([v2pos[int(v)] for v in vertices[mask]], dtype=int)
        expr[mask] = data[rows]
    return expr, idws, labels


def knn_responder_fractions(pcs, idws, labels, knn):
    strong = np.abs(idws) >= 0.5
    pcs_s, idws_s, labels_s = pcs[strong], idws[strong], labels[strong]
    nn = NearestNeighbors(n_neighbors=knn).fit(pcs_s)

    def frac(query):
        if len(query) == 0:
            return np.zeros(0, dtype=np.float64)
        idx = nn.kneighbors(query)[1]
        return np.array([np.count_nonzero(labels_s[row] == 1) for row in idx]) / knn

    frac_pos = frac(pcs_s[np.logical_and(idws_s >= 0.5, labels_s == 1)])
    frac_neg = frac(pcs_s[np.logical_and(idws_s <= -0.5, labels_s == 0)])
    frac_mis = frac(pcs_s[np.logical_and(idws_s >= 0.5, labels_s == 0)])
    return frac_pos, frac_neg, frac_mis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--explainability-run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--node-key", default="non_normalized", help="OmicsGraph node-data key (manuscript: non_normalized)")
    parser.add_argument("--log10", action="store_true", default=True, help="apply log10(x+1) (manuscript transform)")
    parser.add_argument("--knn", type=int, default=50)
    parser.add_argument("--n-components", type=int, default=5)
    args = parser.parse_args()

    raw, idws, labels = load_aligned_expression(args.graphs_dir, args.explainability_run, args.node_key)
    total_counts = raw.sum(axis=1)
    expr = np.log10(raw + 1.0) if args.log10 else raw.astype(np.float64)

    pca = PCA(n_components=args.n_components)
    pcs = pca.fit_transform(expr)
    ev = pca.explained_variance_ratio_

    strong = np.abs(idws) >= 0.5
    frac_pos, frac_neg, frac_mis = knn_responder_fractions(pcs, idws, labels, args.knn)

    # --- depth-control robustness: regress log-total-counts out, recompute kNN ---
    t = np.log10(total_counts + 1.0)
    t = t - t.mean()
    expr_c = expr - expr.mean(axis=0)
    expr_resid = expr_c - np.outer(t, (t @ expr_c) / (t @ t))
    pcs_resid = PCA(n_components=args.n_components).fit_transform(expr_resid)
    dc_pos, dc_neg, dc_mis = knn_responder_fractions(pcs_resid, idws, labels, args.knn)
    corr_pc1_depth = float(np.corrcoef(pcs[:, 0], t)[0, 1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        pcs2=pcs[strong][:, :2].astype(np.float32),
        idws=idws[strong].astype(np.float32),
        labels=labels[strong].astype(np.int8),
        ev=ev[:2].astype(np.float32),
        frac_pos=frac_pos.astype(np.float32),
        frac_neg=frac_neg.astype(np.float32),
        frac_mis=frac_mis.astype(np.float32),
    )

    qa = {
        "node_key": args.node_key,
        "log10": bool(args.log10),
        "n_instances": int(labels.shape[0]),
        "n_strong_cps": int(strong.sum()),
        "explained_variance_pc1_pc2": [float(ev[0]), float(ev[1])],
        "corr_pc1_log_total_counts": corr_pc1_depth,
        "knn_responder_fraction_median": {
            "match_responder": float(np.median(frac_pos)),
            "match_nonresponder": float(np.median(frac_neg)),
            "mismatch_nonresponder": float(np.median(frac_mis)),
        },
        "knn_responder_fraction_median_depth_controlled": {
            "match_responder": float(np.median(dc_pos)),
            "match_nonresponder": float(np.median(dc_neg)),
            "mismatch_nonresponder": float(np.median(dc_mis)),
        },
        "median_total_counts": {
            "match_responder": float(np.median(total_counts[np.logical_and(idws >= 0.5, labels == 1)])),
            "match_nonresponder": float(np.median(total_counts[np.logical_and(idws <= -0.5, labels == 0)])),
            "mismatch_nonresponder": float(np.median(total_counts[np.logical_and(idws >= 0.5, labels == 0)])),
        },
    }
    qa_path = args.output.with_suffix(".qa.json")
    qa_path.write_text(json.dumps(qa, indent=2))
    print(f"wrote {args.output}")
    print(f"wrote {qa_path}")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
