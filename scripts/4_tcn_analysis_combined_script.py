#!/usr/bin/env python3
"""
make_paper_figures.py
---------------------
Notebook-free figure regeneration for the TCN analysis in SORBET manuscript.

This script is intentionally component-oriented: it generates each manuscript
panel/subfigure as a standalone output file (SVG + optional PNG), so you can
assemble multi-panel figures in Illustrator/Inkscape/LaTeX without rerunning
Jupyter notebooks.

Inputs (default paths assume repo root):
- `results.pkl`: dict mapping a "combination key" -> list[TCN]
- `significance_scores.npz`: per-cell IDWS "significance" scores with run/fov ids
  embedded in `subgraphs` strings (e.g., `run_5612_fov_8_sg_6`)
- `signature_idws.csv`: per-combination marker signature table (exported by SORBET)
- `top_markers_effect_sizes_<CELLTYPE>.csv`: top-marker Cliff's δ + CI tables

Outputs:
- A directory tree under `--outdir` with one file per panel.

Typical use:
  python make_paper_figures.py --outdir paper_figures --mode all
  python make_paper_figures.py --mode tcn_panels --combos 1,5,7
  python make_paper_figures.py --mode top_markers --cell-types Mal,T.CD8
"""

from __future__ import annotations

import argparse
import json
import re
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import itertools
import math
import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

# Performance / classification (from `lasso_script.py`)
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from scipy.stats import norm

from SORBET.reasoning.tcn_analysis.tcn_analysis_class import TCNAnalysis
from SORBET.reasoning.cell_niche_significance import cell_niche_significance_idw


RunFov = Tuple[int, int]
CellKey = Tuple[int, int, int]  # (run_id, fov_id, vertex)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)

def load_pickle_safe(path: Path):
    try:
        return load_pickle(path), True
    except Exception:
        try:
            path.unlink()
        except Exception:
            pass
        return None, False

def save_pickle(path: Path, obj) -> None:
    _ensure_dir(path.parent)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def _idws_cache_metadata(
    *,
    cell_embedding_npz: Path,
    subgraph_embedding_npz: Path,
    idws_anchor_mode: str,
    precomputed_scores_npz: Optional[Path],
    chosen_p: float,
    p_list: List[float],
    n_pcs: int,
    distance: str,
    k: int,
) -> dict:
    return {
        "cell_embedding_npz": str(cell_embedding_npz.resolve()),
        "subgraph_embedding_npz": str(subgraph_embedding_npz.resolve()),
        "idws_anchor_mode": str(idws_anchor_mode),
        "precomputed_scores_npz": str(precomputed_scores_npz.resolve()) if precomputed_scores_npz else "",
        "chosen_p": float(chosen_p),
        "p_list": [float(p) for p in p_list],
        "n_pcs": int(n_pcs),
        "distance": str(distance),
        "k": int(k),
    }


def _same_idws_cache_metadata(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for key in ("cell_embedding_npz", "subgraph_embedding_npz", "distance", "idws_anchor_mode", "precomputed_scores_npz"):
        if str(a.get(key)) != str(b.get(key)):
            return False
    for key in ("chosen_p",):
        if not math.isclose(float(a.get(key)), float(b.get(key)), rel_tol=0, abs_tol=1e-12):
            return False
    for key in ("n_pcs", "k"):
        if int(a.get(key)) != int(b.get(key)):
            return False
    return [float(p) for p in a.get("p_list", [])] == [float(p) for p in b.get("p_list", [])]


def to_plain_nested_dict(d):
    """
    Convert defaultdicts (possibly nested) into plain dicts so they are pickle-safe.
    """
    if isinstance(d, dict):
        return {k: to_plain_nested_dict(v) for k, v in d.items()}
    return d

def load_npz_embeddings(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}

def load_precomputed_cell_scores(scores_npz: Path, cell_npz: dict) -> np.ndarray:
    d = load_npz_embeddings(scores_npz)
    if "significance" not in d:
        raise ValueError(f"{scores_npz} missing required 'significance' array")
    scores = np.asarray(d["significance"], dtype=float).reshape(-1)
    expected_n = len(cell_npz["subgraphs"])
    if len(scores) != expected_n:
        raise ValueError(f"{scores_npz} score length {len(scores)} != cell rows {expected_n}")
    for key in ("subgraphs", "vertices"):
        if key in d:
            observed = np.asarray(d[key]).astype(str if key == "subgraphs" else int)
            expected = np.asarray(cell_npz[key]).astype(str if key == "subgraphs" else int)
            if len(observed) != len(expected) or not np.all(observed == expected):
                raise ValueError(f"{scores_npz} key {key!r} is not aligned to cell embedding rows")
    return scores

def build_idws_anchor_embeddings(cell_npz: dict, sub_npz: dict, anchor_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return IDWS anchors and labels aligned to `sub_npz['subgraphs']`.

    The historical CPS/IDWS derivation assumes subgraph embeddings and cell niche
    embeddings live in the same coordinate system. That is true by construction
    for max-pooled SEs, but not necessarily for learned set2set projections. The
    `cne_*` modes keep anchors in CNE space by pooling the cell embeddings that
    belong to each labeled subgraph.
    """
    subgraph_labels = np.asarray(sub_npz["labels"]).astype(int).reshape(-1)
    if anchor_mode == "model_se":
        return np.asarray(sub_npz["embeddings"], dtype=float), subgraph_labels

    if anchor_mode not in {"cne_max", "cne_mean", "cne_median"}:
        raise ValueError(f"Unsupported IDWS anchor mode: {anchor_mode}")

    required_cell_keys = {"embeddings", "subgraphs"}
    required_sub_keys = {"subgraphs", "labels"}
    missing_cell = required_cell_keys.difference(cell_npz)
    missing_sub = required_sub_keys.difference(sub_npz)
    if missing_cell or missing_sub:
        raise ValueError(
            "Cannot build CNE-space IDWS anchors; "
            f"cell npz missing {sorted(missing_cell)}, subgraph npz missing {sorted(missing_sub)}"
        )

    cell_embeddings = np.asarray(cell_npz["embeddings"], dtype=float)
    cell_subgraphs = np.asarray(cell_npz["subgraphs"]).astype(str)
    subgraph_ids = np.asarray(sub_npz["subgraphs"]).astype(str)
    if len(subgraph_ids) != len(subgraph_labels):
        raise ValueError(
            f"Subgraph ID/label length mismatch: {len(subgraph_ids)} ids vs {len(subgraph_labels)} labels"
        )
    if len(cell_subgraphs) != cell_embeddings.shape[0]:
        raise ValueError(
            f"Cell subgraph/embedding length mismatch: {len(cell_subgraphs)} ids vs {cell_embeddings.shape[0]} rows"
        )

    cell_rows_by_subgraph: Dict[str, List[int]] = defaultdict(list)
    for row_idx, subgraph_id in enumerate(cell_subgraphs):
        cell_rows_by_subgraph[str(subgraph_id)].append(int(row_idx))

    anchor_rows = []
    missing_subgraphs = []
    for subgraph_id in subgraph_ids:
        idxs = cell_rows_by_subgraph.get(str(subgraph_id))
        if not idxs:
            missing_subgraphs.append(str(subgraph_id))
            continue
        block = cell_embeddings[np.asarray(idxs, dtype=int)]
        if anchor_mode == "cne_max":
            anchor_rows.append(np.max(block, axis=0))
        elif anchor_mode == "cne_mean":
            anchor_rows.append(np.mean(block, axis=0))
        else:
            anchor_rows.append(np.median(block, axis=0))

    if missing_subgraphs:
        preview = ", ".join(missing_subgraphs[:8])
        suffix = "" if len(missing_subgraphs) <= 8 else f", ... ({len(missing_subgraphs)} total)"
        raise ValueError(f"Missing cell rows for subgraph anchors: {preview}{suffix}")

    return np.vstack(anchor_rows), subgraph_labels

def build_cell_type_mapping_from_h5ad(h5ad_path: Path, tma_id: int) -> Dict[Tuple[int, int], Dict[int, str]]:
    """
    Builds mapping: (tma_id, fov_id) -> {cell_id -> predicted_cell_type}
    using obs names formatted like '{cell_id}_{fov_id}-{run_id}'.
    """
    import anndata as ad

    adata = ad.read_h5ad(str(h5ad_path), backed="r")
    if "predicted_cell_type" not in adata.obs.columns:
        raise ValueError(f"{h5ad_path} missing obs['predicted_cell_type']")

    mapping: Dict[Tuple[int, int], Dict[int, str]] = defaultdict(dict)
    for obs in adata.obs_names:
        cell_fov_id, _run_id = str(obs).split("-")
        cell_id, fov_id = map(int, cell_fov_id.split("_"))
        ct = str(adata.obs.loc[obs, "predicted_cell_type"])
        if ct == "?":
            continue
        mapping[(int(tma_id), int(fov_id))][int(cell_id)] = ct
    return dict(mapping)

def infer_marker_names_from_any_graph(graphs_dir: Path) -> List[str]:
    """
    Load one available modeled graph and return its marker order.
    """
    import SORBET.data_handling as dh

    for p in sorted(graphs_dir.glob("*.h5py")) + sorted(graphs_dir.glob("*.p")) + sorted((graphs_dir / "complete").glob("*.p")):
        g = dh.load_omicsgraph(str(p))
        markers = getattr(g, "markers", None)
        if markers is None:
            continue
        markers_list = list(markers)
        if len(markers_list) > 0:
            return markers_list
    raise FileNotFoundError(f"Could not find any modeled graph under {graphs_dir}")

def build_combination_results_fast(tcns: List, cell_type_group: List[str]) -> Dict[Tuple[int, ...], List]:
    """
    Fast alternative to `TCNAnalysis.count_tcns_and_patients` for common settings.

    - If `is_merge_2_and_3=True` (notebook sometimes uses this for merged hops):
      each TCN can match at most two combinations:
        - (hop1 pattern, hop2 pattern)
        - (hop1 pattern, hop3 pattern) if hop2 != hop3

    - If `is_merge_2_and_3=False` (notebook for exact 3-hop patterns):
      each TCN matches exactly one combination (hop1, hop2, hop3).
    """
    return build_combination_results_fast_with_merge(tcns, cell_type_group, is_merge_2_and_3=True)


def build_combination_results_fast_with_merge(tcns: List, cell_type_group: List[str], is_merge_2_and_3: bool) -> Dict[Tuple[int, ...], List]:
    results: Dict[Tuple[int, ...], List] = defaultdict(list)
    if not tcns:
        return {}
    for tcn in tcns:
        b = tcn.get_cell_type_subset_binary_representation(cell_type_group).astype(int)  # 4 x n
        if not is_merge_2_and_3:
            comb = np.zeros((4, b.shape[1]), dtype=int)
            comb[1, :] = b[1, :]
            comb[2, :] = b[2, :]
            comb[3, :] = b[3, :]
            key = tuple(int(x) for x in comb.flatten().tolist())
            results[key].append(tcn)
        else:
            hop1 = b[1, :]
            hop2 = b[2, :]
            hop3 = b[3, :]

            def _key(row2: np.ndarray) -> Tuple[int, ...]:
                comb = np.zeros((4, b.shape[1]), dtype=int)
                comb[1, :] = hop1
                comb[2, :] = row2
                return tuple(int(x) for x in comb.flatten().tolist())

            k1 = _key(hop2)
            results[k1].append(tcn)
            if not np.array_equal(hop2, hop3):
                k2 = _key(hop3)
                results[k2].append(tcn)
    return dict(results)

def compute_from_raw_inputs(
    cell_embedding_npz: Path,
    subgraph_embedding_npz: Path,
    h5ad_5612: Path,
    h5ad_5619: Path,
    idws_anchor_mode: str = "model_se",
    precomputed_scores_npz: Optional[Path] = None,
    chosen_p: float = 2.0,
    p_list: Optional[List[float]] = None,
    n_pcs: int = 10,
    distance: str = "euclidean",
    k: int = 10,
    cell_type_group: Optional[List[str]] = None,
    min_cells: int = 10,
    min_patients: int = 8,
    q_threshold: float = 1.0,
    alpha_ci: float = 0.05,
    cache_dir: Optional[Path] = None,
    graphs_dir: Path = Path("data/CosMx/graphs"),
    marker_data_key: Optional[str] = None,
    idws_threshold: float = 0.5,
) -> dict:
    """
    Reproduce the notebook computations starting from:
    - cell embeddings npz
    - subgraph embeddings npz
    - two h5ad typing files
    """
    if p_list is None:
        p_list = [0.5, 1, 2, 3, 4, 5, 10]

    print("[from-raw] Starting pipeline", flush=True)

    if cache_dir is not None:
        _ensure_dir(cache_dir)
        cache = lambda name: cache_dir / name
    else:
        cache = lambda name: None

    # Stage 1: chosen_scores aligned with cell_embedding rows
    print("[from-raw] Stage 1/6: embeddings -> PCA -> IDW scores", flush=True)
    chosen_scores_path = cache("chosen_scores.npy")
    chosen_scores_meta_path = cache("chosen_scores_metadata.json")
    cell_npz_path = cache("cell_npz_keys.pkl")
    expected_score_meta = _idws_cache_metadata(
        cell_embedding_npz=cell_embedding_npz,
        subgraph_embedding_npz=subgraph_embedding_npz,
        idws_anchor_mode=idws_anchor_mode,
        precomputed_scores_npz=precomputed_scores_npz,
        chosen_p=chosen_p,
        p_list=p_list,
        n_pcs=n_pcs,
        distance=distance,
        k=k,
    )
    can_reuse_scores = False
    if (
        chosen_scores_path is not None
        and chosen_scores_path.exists()
        and chosen_scores_meta_path is not None
        and chosen_scores_meta_path.exists()
        and cell_npz_path is not None
        and cell_npz_path.exists()
    ):
        with chosen_scores_meta_path.open(encoding="utf-8") as fh:
            cached_score_meta = json.load(fh)
        can_reuse_scores = _same_idws_cache_metadata(cached_score_meta, expected_score_meta)

    if can_reuse_scores:
        chosen_scores = np.load(chosen_scores_path)
        cell_npz = load_pickle(cell_npz_path)
    else:
        cell_npz = load_npz_embeddings(cell_embedding_npz)
        if precomputed_scores_npz is not None:
            chosen_scores = load_precomputed_cell_scores(precomputed_scores_npz, cell_npz)
        else:
            sub_npz = load_npz_embeddings(subgraph_embedding_npz)
            cell_embedding = cell_npz["embeddings"].astype(float)
            subgraph_embedding, subgraph_labels = build_idws_anchor_embeddings(
                cell_npz,
                sub_npz,
                anchor_mode=idws_anchor_mode,
            )

            from sklearn.decomposition import PCA

            pca = PCA()
            cell_pcs = pca.fit_transform(cell_embedding)[:, : int(n_pcs)]
            sub_pcs = pca.transform(subgraph_embedding)[:, : int(n_pcs)]

            idw_scores = cell_niche_significance_idw(
                cell_pcs,
                sub_pcs,
                subgraph_labels,
                p=p_list,
                distance=distance,
                k=int(k),
            )
            if chosen_p not in idw_scores:
                found = None
                for kk in idw_scores.keys():
                    if float(kk) == float(chosen_p):
                        found = kk
                        break
                if found is None:
                    raise KeyError(f"chosen_p={chosen_p} not found in idw scores keys {list(idw_scores.keys())[:10]}")
                chosen_p = found
            chosen_scores = np.array(idw_scores[chosen_p], dtype=float)
        if chosen_scores_path is not None:
            np.save(chosen_scores_path, chosen_scores)
        if chosen_scores_meta_path is not None:
            _ensure_dir(chosen_scores_meta_path.parent)
            with chosen_scores_meta_path.open("w", encoding="utf-8") as fh:
                json.dump(expected_score_meta, fh, indent=2, sort_keys=True)
                fh.write("\n")
        if cell_npz_path is not None:
            # store only arrays needed downstream (avoid re-reading npz each run)
            save_pickle(
                cell_npz_path,
                {
                    "subgraphs": cell_npz["subgraphs"],
                    "vertices": cell_npz["vertices"].astype(int),
                },
            )

    # Stage 2: cell typing maps
    print("[from-raw] Stage 2/6: loading cell typing (h5ad)", flush=True)
    ct_map_path = cache("cell_type_mapping.pkl")
    if ct_map_path is not None and ct_map_path.exists():
        ct_map = load_pickle(ct_map_path)
    else:
        ct_map = defaultdict(dict)
        ct_map.update(build_cell_type_mapping_from_h5ad(h5ad_5612, tma_id=5612))
        ct_map.update(build_cell_type_mapping_from_h5ad(h5ad_5619, tma_id=5619))
        if ct_map_path is not None:
            save_pickle(ct_map_path, dict(ct_map))

    # Determine cell types + indexing
    print("[from-raw] Stage 3/6: building TCNs + marker profiles (graph .p)", flush=True)
    cell_types = sorted({ct for per in ct_map.values() for ct in per.values()})
    cell_type_indexing = {ct: i for i, ct in enumerate(cell_types)}

    # Stage 3: TCNs + scores_per_fov + cell_profiles
    tcns_path = cache("tcns.pkl")
    scores_path = cache("scores_per_fov.pkl")
    profiles_path = cache("cell_profiles.pkl")
    if tcns_path is not None and tcns_path.exists() and scores_path is not None and scores_path.exists() and profiles_path is not None and profiles_path.exists():
        tcns, ok1 = load_pickle_safe(tcns_path)
        scores_per_fov, ok2 = load_pickle_safe(scores_path)
        cell_profiles, ok3 = load_pickle_safe(profiles_path)
        if not (ok1 and ok2 and ok3):
            tcns = None
    else:
        tcns = None

    if tcns is None:
        tcns, scores_per_fov, cell_profiles = TCNAnalysis.calculate_TCNs_with_IDWS(
            ct_map,
            cell_type_indexing,
            cell_npz["subgraphs"],
            chosen_scores,
            cell_npz["vertices"].astype(int),
            add_markers=True,
            graphs_dir=str(graphs_dir),
            marker_data_key=marker_data_key,
        )
        if tcns_path is not None:
            save_pickle(tcns_path, tcns)
        if scores_path is not None:
            save_pickle(scores_path, to_plain_nested_dict(scores_per_fov))
        if profiles_path is not None:
            save_pickle(profiles_path, to_plain_nested_dict(cell_profiles))

    # Cell-type group used for combination patterns
    print("[from-raw] Stage 4/6: matching combination patterns", flush=True)
    if cell_type_group is None:
        # notebook default: immune-only patterns around Mal centers
        cell_type_group = ["T.CD4", "T.CD8", "T.cell", "B.cell", "Macrophage", "NK"]
    cell_type_group = [ct for ct in cell_type_group if ct in cell_type_indexing]
    if len(cell_type_group) < 2:
        raise ValueError(f"cell_type_group too small after filtering: {cell_type_group}")

    # Stage 4: combination->TCNs mapping
    results_path = cache("combination_results.pkl")
    if results_path is not None and results_path.exists():
        results = load_pickle(results_path)
    else:
        # notebook: restrict to Mal center cells before matching patterns
        tcn_group, _ = TCNAnalysis.filter_tcn_list_according_to_center_cell(tcns, ["Mal"])
        # notebook: exact 3-hop patterns (is_merge_2_and_3=False)
        results = build_combination_results_fast_with_merge(tcn_group, cell_type_group, is_merge_2_and_3=False)
        if results_path is not None:
            save_pickle(results_path, results)

    # Stage 5: significant combinations
    print("[from-raw] Stage 5/6: significant combinations (Fisher + BY)", flush=True)
    sig_idws_path = cache("sclusters_idws.pkl")
    sp_idws_path = cache("sp_values_idws.pkl")
    idx_idws_path = cache("sclusters_indices_idws.pkl")
    sig_org_path = cache("sclusters_org.pkl")
    sp_org_path = cache("sp_values_org.pkl")
    idx_org_path = cache("sclusters_indices_org.pkl")
    if (
        sig_idws_path is not None
        and sig_idws_path.exists()
        and sp_idws_path is not None
        and sp_idws_path.exists()
        and idx_idws_path is not None
        and idx_idws_path.exists()
        and sig_org_path is not None
        and sig_org_path.exists()
        and sp_org_path is not None
        and sp_org_path.exists()
        and idx_org_path is not None
        and idx_org_path.exists()
    ):
        sclusters_idws = load_pickle(sig_idws_path)
        sp_values_idws = load_pickle(sp_idws_path)
        sclusters_indices_idws = load_pickle(idx_idws_path)
        sclusters_org = load_pickle(sig_org_path)
        sp_values_org = load_pickle(sp_org_path)
        sclusters_indices_org = load_pickle(idx_org_path)
    else:
        sclusters_idws, sp_values_idws, sclusters_indices_idws = TCNAnalysis.filter_significant_combinations(
            results,
            scores_per_fov,
            min_cells=min_cells,
            min_patients=min_patients,
            significance_level=q_threshold,
            use_original_labels=False,
            idws_threshold=idws_threshold,
        )
        sclusters_org, sp_values_org, sclusters_indices_org = TCNAnalysis.filter_significant_combinations(
            results,
            scores_per_fov,
            min_cells=min_cells,
            min_patients=min_patients,
            significance_level=q_threshold,
            use_original_labels=True,
            idws_threshold=idws_threshold,
        )
        if sig_idws_path is not None:
            save_pickle(sig_idws_path, sclusters_idws)
        if sp_idws_path is not None:
            save_pickle(sp_idws_path, sp_values_idws)
        if idx_idws_path is not None:
            save_pickle(idx_idws_path, sclusters_indices_idws)
        if sig_org_path is not None:
            save_pickle(sig_org_path, sclusters_org)
        if sp_org_path is not None:
            save_pickle(sp_org_path, sp_values_org)
        if idx_org_path is not None:
            save_pickle(idx_org_path, sclusters_indices_org)

    # Stage 6: marker names + marker_results
    print("[from-raw] Stage 6/6: marker analysis (MWU + Cliff's δ + BY)", flush=True)
    marker_names_path = cache("marker_names.pkl")
    marker_results_idws_path = cache("marker_results_idws.pkl")
    marker_expr_idws_path = cache("marker_expr_results_idws.pkl")
    marker_results_org_path = cache("marker_results_org.pkl")
    marker_expr_org_path = cache("marker_expr_results_org.pkl")

    if marker_names_path is not None and marker_names_path.exists():
        marker_names = load_pickle(marker_names_path)
    else:
        marker_names = infer_marker_names_from_any_graph(graphs_dir)
        if marker_names_path is not None:
            save_pickle(marker_names_path, marker_names)

    if (
        marker_results_idws_path is not None
        and marker_results_idws_path.exists()
        and marker_expr_idws_path is not None
        and marker_expr_idws_path.exists()
        and marker_results_org_path is not None
        and marker_results_org_path.exists()
        and marker_expr_org_path is not None
        and marker_expr_org_path.exists()
    ):
        marker_results_idws = load_pickle(marker_results_idws_path)
        marker_expr_results_idws = load_pickle(marker_expr_idws_path)
        marker_results_org = load_pickle(marker_results_org_path)
        marker_expr_results_org = load_pickle(marker_expr_org_path)
    else:
        if sclusters_idws:
            marker_results_idws, marker_expr_results_idws = TCNAnalysis.analyze_markers_by_cell_type_and_hop_conservative(
                sclusters_idws,
                scores_per_fov,
                cell_profiles,
                results,
                is_conservative=False,
                use_original_labels=False,
            )
        else:
            marker_results_idws, marker_expr_results_idws = {}, {}
        if sclusters_org:
            marker_results_org, marker_expr_results_org = TCNAnalysis.analyze_markers_by_cell_type_and_hop_conservative(
                sclusters_org,
                scores_per_fov,
                cell_profiles,
                results,
                is_conservative=False,
                use_original_labels=True,
            )
        else:
            marker_results_org, marker_expr_results_org = {}, {}
        if marker_results_idws_path is not None:
            save_pickle(marker_results_idws_path, marker_results_idws)
        if marker_expr_idws_path is not None:
            save_pickle(marker_expr_idws_path, marker_expr_results_idws)
        if marker_results_org_path is not None:
            save_pickle(marker_results_org_path, marker_results_org)
        if marker_expr_org_path is not None:
            save_pickle(marker_expr_org_path, marker_expr_results_org)

    return {
        "tcns": tcns,
        "scores_per_fov": scores_per_fov,
        "cell_profiles": cell_profiles,
        "cell_type_group": cell_type_group,
        "results": results,
        "sclusters_idws": sclusters_idws,
        "sp_values_idws": sp_values_idws,
        "sclusters_indices_idws": sclusters_indices_idws,
        "sclusters_org": sclusters_org,
        "sp_values_org": sp_values_org,
        "sclusters_indices_org": sclusters_indices_org,
        "marker_names": marker_names,
        "marker_results_idws": marker_results_idws,
        "marker_expr_results_idws": marker_expr_results_idws,
        "marker_results_org": marker_results_org,
        "marker_expr_results_org": marker_expr_results_org,
    }


def signature_rows_from_marker_results(
    marker_results: Dict,
    marker_expr_results: Dict,
    marker_names: List[str],
    sclusters_indices: Dict[int, Tuple],
    top_n: int = 10,
    include_effect_sizes: bool = True,
) -> List[Dict[str, object]]:
    """
    Create rows matching the `signature_idws.csv` / `signature_originL.csv` formats,
    while keeping combination numbering aligned with `sclusters_indices` (1-indexed).
    """
    rows: List[Dict[str, object]] = []
    # sclusters_indices is {0: comb_key, 1: comb_key, ...}
    for comb_num0 in sorted(sclusters_indices.keys()):
        comb_key = sclusters_indices[comb_num0]
        if comb_key not in marker_results:
            continue
        (cell_type_hop_significance, marker_p_values) = marker_results[comb_key]
        # determine which (hop, ct) pairs are present
        for hop, cell_types in cell_type_hop_significance.items():
            for cell_type, _ct_entry in cell_types.items():
                # collect markers for this (hop, ct)
                mrows = []
                for (h, marker_idx, ct), entry in marker_p_values.items():
                    if h != hop or ct != cell_type:
                        continue
                    if int(marker_idx) >= len(marker_names):
                        continue
                    if isinstance(entry, dict):
                        p_sort = float(entry.get("p_adj", entry.get("p_value", float("nan"))))
                        mrows.append((int(marker_idx), entry, p_sort))
                    else:
                        direction, p_val = entry
                        mrows.append(
                            (
                                int(marker_idx),
                                {"direction": float(direction), "p_value": float(p_val), "p_adj": float(p_val)},
                                float(p_val),
                            )
                        )
                mrows = [r for r in mrows if np.isfinite(r[2])]
                mrows.sort(key=lambda x: x[2])
                for marker_idx, entry, _p_sort in mrows[:top_n]:
                    direction = float(entry.get("direction", float("nan")))
                    p = float(entry.get("p_value", float("nan")))
                    q = float(entry.get("p_adj", float("nan")))
                    delta = float(entry.get("delta", float("nan")))
                    lo = float(entry.get("delta_ci_low", float("nan")))
                    hi = float(entry.get("delta_ci_high", float("nan")))

                    expr_key = (hop, marker_idx, cell_type)
                    group = "Responders" if direction == 1.0 else "Non-Responders"
                    expr_vals = (
                        marker_expr_results.get(comb_key, {})
                        .get(expr_key, {})
                        .get(group, [])
                    )
                    mean_expr = float(np.mean(expr_vals)) if len(expr_vals) else float("nan")

                    row = {
                        "Combination": int(comb_num0) + 1,
                        "Hop": int(hop),
                        "Cell_Type": str(cell_type),
                        "Marker": str(marker_names[int(marker_idx)]),
                        "Direction": "Responders" if direction == 1.0 else "Non-Responders",
                        "P_Value": p,
                        "Mean Expression": mean_expr,
                    }
                    if include_effect_sizes:
                        row.update(
                            {
                                "P_Adj_BY": q,
                                "Cliffs_Delta": delta,
                                "Cliffs_Delta_CI_Low": lo,
                                "Cliffs_Delta_CI_High": hi,
                            }
                        )
                    rows.append(row)
    return rows

def normalize_direction_value(x) -> float:
    """
    Normalize direction-like values into +1 / -1.
    Supports: {Responders/Non-Responders}, {R/NR}, numeric already.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return float("nan")
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip()
    mapping = {
        "Responders": 1.0,
        "Responder": 1.0,
        "R": 1.0,
        "Non-Responders": -1.0,
        "Non-responders": -1.0,
        "Nonresponder": -1.0,
        "Non-responder": -1.0,
        "NR": -1.0,
    }
    if s in mapping:
        return float(mapping[s])
    # fall back to numeric parse
    try:
        return float(s)
    except Exception:
        return float("nan")


def load_scores_per_fov_from_significance_npz(npz_path: Path) -> Dict[RunFov, Dict[int, float]]:
    """
    Build `scores_per_fov[(run_id, fov_id)][vertex] = score` from `significance_scores.npz`.
    """
    d = np.load(npz_path, allow_pickle=True)
    required = {"significance", "subgraphs", "vertices"}
    missing = required.difference(set(d.files))
    if missing:
        raise ValueError(f"{npz_path} is missing keys: {sorted(missing)} (has {d.files})")

    scores = d["significance"]
    subgraphs = d["subgraphs"]
    vertices = d["vertices"]

    re_key = re.compile(r"run\_(\d+)\_fov\_(\d+)\_sg\_(\d+)")
    out: Dict[RunFov, Dict[int, float]] = defaultdict(dict)
    for sg, v, s in zip(subgraphs, vertices, scores):
        m = re_key.match(str(sg))
        if not m:
            continue
        run_id = int(m.group(1))
        fov_id = int(m.group(2))
        out[(run_id, fov_id)][int(v)] = float(s)
    return out


def _cell_label_from_score(score: float, thresh: float) -> Optional[int]:
    """
    Returns:
    - 1 for "responder" (score >= +thresh)
    - 0 for "non-responder" (score <= -thresh)
    - None for ambiguous / not used (|score| < thresh)
    """
    if score >= thresh:
        return 1
    if score <= -thresh:
        return 0
    return None


def infer_cell_type_group_for_combination(tcns: List, comb_key: Tuple) -> List[str]:
    """
    Infer the `cell_type_group` ordering used to construct `comb_key`.

    `results.pkl` keys are flattened binary patterns of shape (4, n_cell_types).
    The TCN objects usually contain *more* cell types than were used for combination matching,
    so we infer the subset (in the TCN's native index order) that reproduces the key.
    """
    if not tcns:
        raise ValueError("Cannot infer cell_type_group from empty TCN list.")
    tcn0 = tcns[0]
    all_cts = [ct for ct, _i in sorted(tcn0.cell_type_indexing.items(), key=lambda kv: kv[1])]
    n_ct = int(len(comb_key) // 4)
    target = tuple(int(x) for x in comb_key)

    # Assume the original order is preserved (subset selection, not arbitrary permutation).
    for idxs in itertools.combinations(range(len(all_cts)), n_ct):
        subset = [all_cts[i] for i in idxs]
        try:
            arr = tcn0.get_cell_type_subset_binary_representation(subset).astype(int).flatten()
        except Exception:
            continue
        if tuple(int(x) for x in arr.tolist()) == target:
            return subset

    # Fallback: first n_ct cell types (still allows plotting, but ordering may differ).
    return all_cts[:n_ct]


def compute_cell_type_significance_only(
    significant_combinations: Dict[Tuple, List],
    scores_per_fov: Dict[RunFov, Dict[int, float]],
    idws_thresh: float = 0.5,
    alpha: float = 0.05,
    multiple_testing_method: str = "fdr_by",
) -> Dict[Tuple, Dict[int, Dict[str, dict]]]:
    """
    Compute per-combination cell-type-at-hop enrichment without marker expression.

    Output shape matches what `TCNAnalysis.plot_cell_type_significance(...)` expects:
      out[combination][hop][cell_type] = {
        "direction": +/-1,
        "p_value": ...,
        "p_adj": ...,
        "odds_ratio": ...,
        "or_ci_low": ...,
        "or_ci_high": ...,
        "a": inside_responder,
        "b": inside_nonresponder,
        "c": outside_responder,
        "d": outside_nonresponder,
        ...
      }
    """
    # Build global sets (across *significant* combinations) so "outside" is well-defined.
    global_cells: Dict[Tuple[int, str, int], set[CellKey]] = defaultdict(set)  # (hop, cell_type, label) -> cells
    for tcns in significant_combinations.values():
        for tcn in tcns:
            run_id = int(tcn.run_id[0])
            fov_id = int(tcn.fov_id[0])
            score_map = scores_per_fov.get((run_id, fov_id), {})
            if not tcn.cell_type_indeces_dict:
                continue
            for ct, hop_dict in tcn.cell_type_indeces_dict.items():
                for hop, vertices in hop_dict.items():
                    for v in vertices:
                        s = score_map.get(int(v))
                        if s is None:
                            continue
                        lab = _cell_label_from_score(float(s), idws_thresh)
                        if lab is None:
                            continue
                        global_cells[(int(hop), str(ct), int(lab))].add((run_id, fov_id, int(v)))

    out: Dict[Tuple, Dict[int, Dict[str, dict]]] = {}
    for comb_key, tcns in significant_combinations.items():
        inside_cells: Dict[Tuple[int, str, int], set[CellKey]] = defaultdict(set)
        for tcn in tcns:
            run_id = int(tcn.run_id[0])
            fov_id = int(tcn.fov_id[0])
            score_map = scores_per_fov.get((run_id, fov_id), {})
            if not tcn.cell_type_indeces_dict:
                continue
            for ct, hop_dict in tcn.cell_type_indeces_dict.items():
                for hop, vertices in hop_dict.items():
                    for v in vertices:
                        s = score_map.get(int(v))
                        if s is None:
                            continue
                        lab = _cell_label_from_score(float(s), idws_thresh)
                        if lab is None:
                            continue
                        inside_cells[(int(hop), str(ct), int(lab))].add((run_id, fov_id, int(v)))

        # Collect p-values, then BY-adjust within this combination across all hop×ct tests.
        tests: List[Tuple[int, str]] = []
        pvals: List[float] = []
        raw_stats: Dict[Tuple[int, str], dict] = {}

        # Derive full (hop, ct) universe from global_cells to keep matrices aligned.
        all_pairs = sorted({(hop, ct) for (hop, ct, lab) in global_cells.keys()})
        for hop, ct in all_pairs:
            inside_r = inside_cells.get((hop, ct, 1), set())
            inside_n = inside_cells.get((hop, ct, 0), set())
            outside_r = global_cells.get((hop, ct, 1), set()).difference(inside_r)
            outside_n = global_cells.get((hop, ct, 0), set()).difference(inside_n)

            a = len(inside_r)
            b = len(inside_n)
            c = len(outside_r)
            d = len(outside_n)

            stats = TCNAnalysis.fisher_exact_with_or_ci([[a, b], [c, d]], alpha=alpha)
            or_ = stats.get("odds_ratio", np.nan)
            direction = 1 if (np.isfinite(or_) and or_ >= 1.0) else -1

            raw_stats[(hop, ct)] = {
                "direction": direction,
                "p_value": float(stats["p_value"]),
                "odds_ratio": float(stats.get("odds_ratio", np.nan)),
                "or_ci_low": float(stats.get("or_ci_low", np.nan)),
                "or_ci_high": float(stats.get("or_ci_high", np.nan)),
                "a": float(a),
                "b": float(b),
                "c": float(c),
                "d": float(d),
            }
            tests.append((hop, ct))
            pvals.append(float(stats["p_value"]))

        p_adj = TCNAnalysis.adjust_pvalues(pvals, method=multiple_testing_method)

        per_hop: Dict[int, Dict[str, dict]] = defaultdict(dict)
        for (hop, ct), q in zip(tests, p_adj):
            dct = raw_stats[(hop, ct)]
            dct["p_adj"] = float(q)
            dct["neglog10_p_adj"] = float(-np.log10(q)) if np.isfinite(q) and q > 0 else np.nan
            per_hop[int(hop)][str(ct)] = dct

        out[comb_key] = dict(per_hop)

    return out


def read_signature_csv(signature_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(signature_csv)
    required = {
        "Combination",
        "Hop",
        "Cell_Type",
        "Marker",
        "Direction",
        "P_Value",
        "P_Adj_BY",
        "Cliffs_Delta",
        "Cliffs_Delta_CI_Low",
        "Cliffs_Delta_CI_High",
        "Mean Expression",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{signature_csv} missing columns: {sorted(missing)}")

    # Normalize "Direction" to numeric (+1 / -1).
    df["Direction"] = df["Direction"].apply(normalize_direction_value).astype(float)
    return df


def read_signature_original_csv(signature_csv: Path) -> pd.DataFrame:
    """
    Read the original-label signature table (typically `signature_originL.csv`).
    This file usually does not include BY-adjusted p-values, so we only use `P_Value` for ranking.
    """
    df = pd.read_csv(signature_csv)
    required = {"Combination", "Hop", "Cell_Type", "Marker", "Direction", "P_Value", "Mean Expression"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{signature_csv} missing columns: {sorted(missing)}")
    df["Direction"] = df["Direction"].apply(normalize_direction_value).astype(float)
    return df


def rbo_score(a: List[str], b: List[str], p: float = 0.9, k: Optional[int] = None) -> float:
    """
    Finite Rank-Biased Overlap (RBO) for two ranked lists.
    Implements:
      RBO = (1-p) * sum_{d=1..k} p^{d-1} * A_d
    where A_d is overlap proportion at depth d.
    """
    if k is None:
        k = min(len(a), len(b))
    k = max(0, min(k, len(a), len(b)))
    if k == 0:
        return float("nan")
    s = 0.0
    set_a = set()
    set_b = set()
    for d in range(1, k + 1):
        set_a.add(a[d - 1])
        set_b.add(b[d - 1])
        ad = len(set_a.intersection(set_b)) / float(d)
        s += (p ** (d - 1)) * ad
    return float((1.0 - p) * s)


def ranked_markers_from_signature(
    df: pd.DataFrame,
    score_col: str,
    cell_type: str,
) -> List[str]:
    """
    Create a single ranked marker list for a given cell type from a signature table,
    by collapsing across (combination, hop) and ranking by best (min) score.
    """
    d = df[df["Cell_Type"] == cell_type].copy()
    if d.empty:
        return []
    # best score per marker
    agg = d.groupby("Marker", as_index=False).agg(
        score=(score_col, "min"),
        p_min=("P_Value", "min"),
    )
    agg = agg.sort_values(["score", "p_min", "Marker"], ascending=[True, True, True])
    return agg["Marker"].astype(str).tolist()


def signature_dict_for_combination(df: pd.DataFrame, comb_num: int) -> Dict[Tuple[int, str], List[Tuple[str, Tuple]]]:
    """
    Build the `signature` structure used by `TCNAnalysis.plot_marker_signature(...)`:

      signature[(hop, cell_type)] = [
        (marker, (direction, p_value, p_adj, delta, delta_ci_low, delta_ci_high, mean_expr)),
        ...
      ]
    """
    sig: Dict[Tuple[int, str], List[Tuple[str, Tuple]]] = defaultdict(list)
    sub = df[df["Combination"] == comb_num]
    for _, r in sub.iterrows():
        hop = int(r["Hop"])
        ct = str(r["Cell_Type"])
        marker = str(r["Marker"])
        vals = (
            float(r["Direction"]),
            float(r["P_Value"]),
            float(r["P_Adj_BY"]),
            float(r["Cliffs_Delta"]),
            float(r["Cliffs_Delta_CI_Low"]),
            float(r["Cliffs_Delta_CI_High"]),
            float(r["Mean Expression"]),
        )
        sig[(hop, ct)].append((marker, vals))
    return dict(sig)


def combined_z_from_signature_df(
    df: pd.DataFrame,
    cell_type: str,
    hop: Optional[int] = None,
) -> pd.DataFrame:
    """
    Compute Stouffer combined Z per marker from the signature table.

    Notes:
    - Uses raw two-sided P_Value and Direction from each (combination, hop, cell_type, marker) row.
    - This is intended for **visual ranking** (as used in the paper), not as a BY-adjusted inferential p-value.
    """
    d = df[df["Cell_Type"] == cell_type].copy()
    if hop is not None:
        d = d[d["Hop"] == hop].copy()

    # Two-sided p -> |z|, then apply direction.
    p = np.clip(d["P_Value"].to_numpy(dtype=float), 1e-300, 1.0)
    z = norm.isf(p / 2.0)  # >= 0
    z = z * d["Direction"].to_numpy(dtype=float)
    d["_z"] = z

    agg = (
        d.groupby(["Hop", "Marker"], as_index=False)
        .agg(
            n=("Combination", "nunique"),
            z_sum=("_z", "sum"),
            p_min=("P_Value", "min"),
            q_min=("P_Adj_BY", "min"),
            direction_median=("Direction", "median"),
        )
        .reset_index(drop=True)
    )
    agg["combined_z"] = agg["z_sum"] / np.sqrt(np.maximum(agg["n"], 1))
    agg["Cell_Type"] = cell_type
    return agg[["Cell_Type", "Hop", "Marker", "n", "combined_z", "p_min", "q_min", "direction_median"]]


def plot_top_marker_combined_z_bars(
    zdf: pd.DataFrame,
    outpath: Path,
    top_n: int = 10,
    hop: Optional[int] = None,
    title: Optional[str] = None,
) -> None:
    """
    Horizontal bar plot of combined Z (responders in red, non-responders in blue).
    """
    _ensure_dir(outpath.parent)
    d = zdf.copy()
    if hop is not None:
        d = d[d["Hop"] == hop].copy()

    # Split by sign and take top_n by magnitude within each sign.
    d_pos = d[d["combined_z"] > 0].copy()
    d_neg = d[d["combined_z"] < 0].copy()
    d_pos = d_pos.reindex(d_pos["combined_z"].abs().sort_values(ascending=False).index).head(top_n)
    d_neg = d_neg.reindex(d_neg["combined_z"].abs().sort_values(ascending=False).index).head(top_n)

    # Order for plotting: sort by combined_z so negatives and positives are visually separated.
    d_plot = pd.concat([d_neg, d_pos], axis=0).sort_values("combined_z", ascending=True)

    fig_h = max(2.0, 0.28 * len(d_plot) + 1.2)
    fig, ax = plt.subplots(figsize=(6.0, fig_h))
    colors = ["#d9534f" if v > 0 else "#5bc0de" for v in d_plot["combined_z"].to_numpy()]
    ax.barh(d_plot["Marker"], d_plot["combined_z"], color=colors, edgecolor="black", linewidth=0.3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Combined Z-score (Stouffer)")
    ax.set_ylabel("")
    if title:
        ax.set_title(title)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_effect_size_forest_from_table(
    effect_csv: Path,
    outpath: Path,
    q_sig: float = 0.05,
    title: Optional[str] = None,
    sort_by: str = "q_then_abs_delta",
) -> None:
    """
    Forest plot from `top_markers_effect_sizes_<CELLTYPE>.csv`.
    """
    _ensure_dir(outpath.parent)
    if not effect_csv.exists() or effect_csv.stat().st_size == 0:
        return
    try:
        df = pd.read_csv(effect_csv)
    except pd.errors.EmptyDataError:
        return
    if df.empty:
        return
    required = {"Cell_Type", "Hop", "Marker", "P_Adj_BY", "Cliffs_Delta", "Delta_CI_Low", "Delta_CI_High"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{effect_csv} missing columns: {sorted(missing)}")

    df = df.copy()
    # normalize direction into +/-1
    df["Direction"] = df["Direction"].apply(normalize_direction_value).astype(float)
    df["_abs_delta"] = df["Cliffs_Delta"].abs()

    # Plot grouped by hop
    hops = sorted(df["Hop"].unique())
    n_rows = sum(len(df[df["Hop"] == h]) for h in hops)
    fig_h = max(3.0, 0.28 * n_rows + 1.0)
    fig, ax = plt.subplots(figsize=(7.0, fig_h))

    y = 0
    yticks = []
    ylabels = []
    for h in hops:
        sub = df[df["Hop"] == h].copy()
        # natural ordering: q(BY) asc, then |delta| desc (within hop)
        sub = sub.sort_values(["P_Adj_BY", "_abs_delta", "Marker"], ascending=[True, False, True])
        for _, r in sub.iterrows():
            delta = float(r["Cliffs_Delta"])
            lo = float(r["Delta_CI_Low"])
            hi = float(r["Delta_CI_High"])
            q = float(r["P_Adj_BY"])
            marker = str(r["Marker"])
            direction = float(r["Direction"]) if np.isfinite(r["Direction"]) else np.nan

            fill = "#d9534f" if direction > 0 else "#5bc0de"  # responders vs non-responders

            outline = "black" if (np.isfinite(q) and q < q_sig) else "none"
            ax.errorbar(
                x=delta,
                y=y,
                xerr=[[delta - lo], [hi - delta]],
                fmt="o",
                color="#444444",
                ecolor="#444444",
                elinewidth=1.0,
                capsize=2.0,
                markerfacecolor="#ffffff",
                markeredgecolor=outline,
                markeredgewidth=1.2 if outline != "none" else 0.6,
                markersize=5.5,
            )
            # overlay colored dot so significance outline stays clean
            ax.plot(delta, y, "o", markersize=4.8, color=fill, markeredgecolor="none", alpha=0.9)
            yticks.append(y)
            ylabels.append(f"{marker} (Hop {h})")
            y += 1

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel("Cliff's δ (95% CI)")
    ax.set_ylim(-1, y)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_top_marker_sign_cell_type_sfig14(
    zdf: pd.DataFrame,
    cell_type: str,
    outpath: Path,
    top_n: int = 10,
) -> None:
    """
    SFig14-style plot: for each hop, show top responders and top non-responders
    ranked by |combined_z| (Stouffer), in two columns.
    """
    _ensure_dir(outpath.parent)
    d = zdf[zdf["Cell_Type"] == cell_type].copy()
    hops = sorted(d["Hop"].unique().tolist())
    if not hops:
        return

    fig, axes = plt.subplots(
        nrows=len(hops),
        ncols=2,
        figsize=(10.0, max(3.0, 2.2 * len(hops))),
        sharex=False,
    )
    if len(hops) == 1:
        axes = np.array([axes])

    for row, hop in enumerate(hops):
        sub = d[d["Hop"] == hop].copy()
        sub_pos = sub[sub["combined_z"] > 0].copy()
        sub_neg = sub[sub["combined_z"] < 0].copy()
        sub_pos = sub_pos.reindex(sub_pos["combined_z"].abs().sort_values(ascending=False).index).head(top_n)
        sub_neg = sub_neg.reindex(sub_neg["combined_z"].abs().sort_values(ascending=False).index).head(top_n)

        axL = axes[row, 0]
        axR = axes[row, 1]

        # Responders (positive)
        p = sub_pos.sort_values("combined_z", ascending=True)
        axL.barh(p["Marker"], p["combined_z"], color="#d9534f", edgecolor="black", linewidth=0.3)
        axL.axvline(0, color="black", linewidth=0.8)
        axL.set_title(f"{cell_type} — Hop {hop} Responders", fontsize=10)
        axL.set_xlabel("Combined Z (Stouffer)")
        axL.tick_params(axis="y", labelsize=8)
        axL.grid(False)

        # Non-Responders (negative)
        n = sub_neg.sort_values("combined_z", ascending=True)
        axR.barh(n["Marker"], n["combined_z"], color="#5bc0de", edgecolor="black", linewidth=0.3)
        axR.axvline(0, color="black", linewidth=0.8)
        axR.set_title(f"{cell_type} — Hop {hop} Non-Responders", fontsize=10)
        axR.set_xlabel("Combined Z (Stouffer)")
        axR.tick_params(axis="y", labelsize=8)
        axR.grid(False)

    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def compute_rbo_similarity_df(
    signature_orig: pd.DataFrame,
    signature_idws: pd.DataFrame,
    p: float = 0.9,
) -> pd.DataFrame:
    """
    Compute RBO similarity between Original vs IDWS ranked marker lists per cell type.
    """
    cell_types = sorted(set(signature_orig["Cell_Type"].unique()).intersection(set(signature_idws["Cell_Type"].unique())))
    rows = []
    for ct in cell_types:
        a = ranked_markers_from_signature(signature_orig, score_col="P_Value", cell_type=ct)
        b = ranked_markers_from_signature(signature_idws, score_col="P_Adj_BY", cell_type=ct)
        if not a or not b:
            continue
        k = min(len(a), len(b))
        rows.append({"Cell_Type": ct, "RBO_Score": rbo_score(a, b, p=p, k=k)})
    return pd.DataFrame(rows)


def compute_rbo_similarity_df_notebook_style(
    *,
    marker_names: List[str],
    marker_results_org: Dict,
    marker_expr_results_org: Dict,
    marker_results_idws: Dict,
    marker_expr_results_idws: Dict,
    q_threshold: float = 0.05,
    p: float = 0.9,
) -> pd.DataFrame:
    """
    Match `tcn_analysis_new_typing_both.ipynb` RBO logic:
    - Build per-cell-type "combined markers" dicts via
      `TCNAnalysis.get_comb_markers_dict_and_expr_per_marker(..., q=0.05, ...)`
    - Rank markers within each cell type by `abs(z)` descending
    - Compute RBO between Original vs IDWS ranked lists
    """
    import copy

    # This helper mutates its inputs in-place, so we deepcopy to avoid side-effects.
    _, _, combined_org = TCNAnalysis.get_comb_markers_dict_and_expr_per_marker(
        marker_names, q_threshold, copy.deepcopy(marker_results_org), copy.deepcopy(marker_expr_results_org)
    )
    _, _, combined_idws = TCNAnalysis.get_comb_markers_dict_and_expr_per_marker(
        marker_names, q_threshold, copy.deepcopy(marker_results_idws), copy.deepcopy(marker_expr_results_idws)
    )

    cell_types = sorted(set(combined_org.keys()).intersection(set(combined_idws.keys())))
    rows: List[Dict[str, object]] = []
    for ct in cell_types:
        org_dict = combined_org.get(ct, {}) or {}
        idws_dict = combined_idws.get(ct, {}) or {}
        org_list = [
            m
            for m, _v in sorted(
                org_dict.items(),
                key=lambda x: abs(float((x[1] or {}).get("z", 0.0))),
                reverse=True,
            )
        ]
        idws_list = [
            m
            for m, _v in sorted(
                idws_dict.items(),
                key=lambda x: abs(float((x[1] or {}).get("z", 0.0))),
                reverse=True,
            )
        ]
        if not org_list or not idws_list:
            continue
        k = min(len(org_list), len(idws_list))
        rows.append({"Cell_Type": str(ct), "RBO_Score": rbo_score(org_list, idws_list, p=p, k=k)})
    return pd.DataFrame(rows)


def plot_rbo_bar(
    rbo_df: pd.DataFrame,
    outpath: Path,
    title: str = "1 - Rank Biased Overlap across cell types",
) -> None:
    _ensure_dir(outpath.parent)
    d = rbo_df.copy()
    d["One_Minus_RBO"] = 1.0 - d["RBO_Score"].astype(float)
    d = d.sort_values("One_Minus_RBO", ascending=False)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(d["Cell_Type"], d["One_Minus_RBO"], color="skyblue", edgecolor="black", linewidth=0.3)
    ax.set_ylabel("1 - RBO", fontsize=10)
    ax.set_xlabel("Cell types", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(False)
    for i, v in enumerate(d["One_Minus_RBO"].tolist()):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_tcell_comp_panel(
    cell_orig_pkl: Path,
    cell_idws_pkl: Path,
    rbo_df: pd.DataFrame,
    outpath: Path,
    rbo_cell_types: List[str] = ["T.CD4", "T.CD8", "T.cell"],
) -> None:
    """
    Reproduce the two-panel figure from `tcn_analysis_new_typing_both.ipynb`:
    left: method comparison between Original and IDWS (AUC)
    right: horizontal bar plot of RBO for selected T cell types.
    """
    _ensure_dir(outpath.parent)
    cell_orig = load_pickle(cell_orig_pkl)
    cell_idws = load_pickle(cell_idws_pkl)

    fig = plt.figure(figsize=(14.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.15)
    ax_left = fig.add_subplot(gs[0, 0])

    # Minimal in-script reimplementation of the notebook's `compare_methods_performance`.
    compare_methods_performance(
        results_orig=cell_orig,
        results_idws=cell_idws,
        methods=["IDWS", "Original"],
        metric="auc",
        ct_to_plot=rbo_cell_types,
        dataset_labels=("Original", "IDWS"),
        ax=ax_left,
        show_std=True,
    )
    ax_left.grid(False)

    ax_right = fig.add_subplot(gs[0, 1])
    sub = rbo_df.set_index("Cell_Type").reindex(rbo_cell_types)
    vals = sub["RBO_Score"].astype(float).tolist()
    y = np.arange(len(rbo_cell_types))
    ax_right.barh(y, vals, color=["skyblue", "salmon", "lightgreen"], alpha=0.8, edgecolor="black", linewidth=0.3)
    ax_right.set_yticks(y)
    ax_right.set_yticklabels(rbo_cell_types, fontsize=9)
    ax_right.set_xlabel("RBO", fontsize=10)
    ax_right.set_title("RBO Score", fontsize=10)
    ax_right.grid(False)
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        ax_right.text(float(v) + 0.01, i, f"{float(v):.3f}", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def compare_methods_performance(
    results_orig: dict,
    results_idws: dict,
    methods: List[str],
    metric: str,
    ct_to_plot: Optional[List[str]] = None,
    dataset_labels: Tuple[str, str] = ("Original", "IDWS"),
    ax=None,
    show_std: bool = True,
):
    """
    Lightweight version of the notebook helper (no torch/anndata imports).
    Expects results structure:
      results[CellType][Method][metric] = (mean, std)
    """
    if ct_to_plot:
        cell_types = [ct for ct in ct_to_plot if ct in results_orig and ct in results_idws]
    else:
        cell_types = sorted(set(results_orig.keys()).intersection(set(results_idws.keys())))
    if not cell_types:
        return

    # methods present in both
    avail_methods = []
    for m in methods:
        ok = all((m in results_orig.get(ct, {})) and (m in results_idws.get(ct, {})) for ct in cell_types)
        if ok:
            avail_methods.append(m)
    if not avail_methods:
        return

    # Extract metric values
    perf_o = {m: [] for m in avail_methods}
    perf_i = {m: [] for m in avail_methods}
    std_o = {m: [] for m in avail_methods}
    std_i = {m: [] for m in avail_methods}
    for ct in cell_types:
        for m in avail_methods:
            mo, so = results_orig.get(ct, {}).get(m, {}).get(metric, (np.nan, np.nan))
            mi, si = results_idws.get(ct, {}).get(m, {}).get(metric, (np.nan, np.nan))
            perf_o[m].append(float(mo))
            perf_i[m].append(float(mi))
            std_o[m].append(float(so))
            std_i[m].append(float(si))

    n_methods = len(avail_methods)
    n_datasets = 2
    n_groups = len(cell_types) + 1  # + average
    total_w = 0.8
    bw = total_w / (n_methods * n_datasets)
    x = np.arange(n_groups)

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(9.0, n_groups * 1.3), 3.8))
    else:
        fig = ax.figure

    cmap = plt.get_cmap("tab20")
    color_iter = iter(cmap.colors)
    colors = {}
    for m in avail_methods:
        for dlab in dataset_labels:
            try:
                colors[(m, dlab)] = next(color_iter)
            except StopIteration:
                color_iter = iter(cmap.colors)
                colors[(m, dlab)] = next(color_iter)

    bar_containers = []
    for mi, m in enumerate(avail_methods):
        for dj, dlab in enumerate(dataset_labels):
            offset = (mi * n_datasets + dj) * bw - (total_w / 2) + (bw / 2)
            if dlab == dataset_labels[0]:
                means = perf_o[m]
                errs = std_o[m]
            else:
                means = perf_i[m]
                errs = std_i[m]
            avg = float(np.nanmean(means)) if len(means) else np.nan
            avg_std = float(np.nanstd(means)) if len(means) else np.nan
            y = list(means) + [avg]
            yerr = list(errs) + [avg_std]

            if show_std:
                bars = ax.bar(
                    x[:-1] + offset,
                    y[:-1],
                    bw,
                    yerr=yerr[:-1],
                    capsize=3,
                    color=colors[(m, dlab)],
                    alpha=0.8,
                    label=f"{m} — {dlab}",
                    edgecolor="black",
                    linewidth=0.3,
                )
                bars_avg = ax.bar(
                    x[-1] + offset,
                    y[-1],
                    bw,
                    yerr=yerr[-1],
                    capsize=3,
                    color=colors[(m, dlab)],
                    alpha=0.8,
                    label=None,
                    edgecolor="black",
                    linewidth=0.3,
                )
            else:
                bars = ax.bar(
                    x[:-1] + offset,
                    y[:-1],
                    bw,
                    color=colors[(m, dlab)],
                    alpha=0.8,
                    label=f"{m} — {dlab}",
                    edgecolor="black",
                    linewidth=0.3,
                )
                bars_avg = ax.bar(
                    x[-1] + offset,
                    y[-1],
                    bw,
                    color=colors[(m, dlab)],
                    alpha=0.8,
                    label=None,
                    edgecolor="black",
                    linewidth=0.3,
                )
            bar_containers.extend([bars, bars_avg])

    ax.set_xticks(x)
    ax.set_xticklabels(cell_types + ["Average"], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(metric.upper(), fontsize=10)
    ax.set_title(f"{metric.upper()} across cell types (Original vs IDWS)", fontsize=11)

    # de-duplicate legend labels
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, l in zip(handles, labels):
        if l and (l not in uniq):
            uniq[l] = h
    if uniq:
        ax.legend(uniq.values(), uniq.keys(), fontsize=8, frameon=True)

    ax.grid(False)

    # annotate bars
    for container in bar_containers:
        for bar in container:
            h = bar.get_height()
            if not np.isfinite(h):
                continue
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    return ax


def plot_auc_lines(
    metrics_pkl: Path,
    outpath: Path,
    metric: str = "auc",
    title: Optional[str] = None,
) -> None:
    """
    Line plot of a metric across model variants for each cell type.
    Expects a structure like: metrics[cell_type][method][metric] = (mean, std)
    """
    _ensure_dir(outpath.parent)
    obj = load_pickle(metrics_pkl)
    if not isinstance(obj, dict):
        raise ValueError(f"Unexpected structure in {metrics_pkl}: {type(obj)}")

    cell_types = list(obj.keys())
    methods = None
    for ct in cell_types:
        if isinstance(obj[ct], dict):
            methods = list(obj[ct].keys())
            break
    if not methods:
        raise ValueError(f"Could not infer methods from {metrics_pkl}")

    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for ct in cell_types:
        row = obj[ct]
        if not isinstance(row, dict):
            continue
        y = []
        for m in methods:
            tup = row.get(m, {}).get(metric, (np.nan, np.nan))
            try:
                y.append(float(tup[0]))
            except Exception:
                y.append(np.nan)
        ax.plot(x, y, marker="o", linewidth=1.2, label=str(ct))

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel(metric.upper())
    ax.set_xlabel("")
    if title:
        ax.set_title(title)
    ax.legend(title="Cell Types", fontsize=8, title_fontsize=9, ncol=2, frameon=True)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def create_patient_folds(
    key_to_label_dict: Dict[Tuple[int, int], str],
    *,
    k: int = 5,
    repeats: int = 1,
    seed: int = 0,
) -> List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """
    Patient-level stratified folds (matches `lasso_script.py` logic).
    Patient key is (run_id, fov_id).
    """
    rng = np.random.default_rng(seed)
    all_folds: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = []
    for _ in range(int(repeats)):
        positives = [k for k, lab in key_to_label_dict.items() if lab == "Responders"]
        negatives = [k for k, lab in key_to_label_dict.items() if lab == "Non Responders"]
        positives = np.array_split(rng.permutation(positives), int(k))
        negatives = np.array_split(rng.permutation(negatives), int(k))
        for ki in range(int(k)):
            test_keys = list(map(tuple, positives[ki])) + list(map(tuple, negatives[ki]))
            train_keys: List[Tuple[int, int]] = []
            for kj in range(int(k)):
                if kj != ki:
                    train_keys.extend(list(map(tuple, positives[kj])) + list(map(tuple, negatives[kj])))
            all_folds.append((train_keys, test_keys))
    return all_folds


def build_patient_matrices(
    all_marker_expressions_celltype: Dict[Tuple[int, int], Dict[str, List[float]]],
    marker_names: List[str],
    key_to_label_dict: Dict[Tuple[int, int], str],
) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], int]]:
    """
    Convert `{patient_key -> {marker -> [cell_expr...]}}` into:
    - X_by_patient: `{patient_key -> (n_cells, n_markers)}`
    - y_by_patient: `{patient_key -> 0/1}`
    """
    marker_to_idx = {m: i for i, m in enumerate(marker_names)}
    X_by_patient: Dict[Tuple[int, int], np.ndarray] = {}
    y_by_patient: Dict[Tuple[int, int], int] = {}
    for p_key, md in all_marker_expressions_celltype.items():
        if p_key not in key_to_label_dict:
            continue
        lab = key_to_label_dict[p_key]
        y_by_patient[p_key] = 1 if lab == "Responders" else 0
        # infer number of cells from first marker present
        any_marker = next(iter(md.keys()), None)
        if any_marker is None:
            continue
        n_cells = len(md.get(any_marker, []))
        if n_cells == 0:
            continue
        X = np.full((n_cells, len(marker_names)), np.nan, dtype=float)
        for m, vals in md.items():
            j = marker_to_idx.get(m, None)
            if j is None:
                continue
            if len(vals) != n_cells:
                # fall back: truncate to common length
                nn = min(n_cells, len(vals))
                X[:nn, j] = np.asarray(vals[:nn], dtype=float)
            else:
                X[:, j] = np.asarray(vals, dtype=float)
        # drop rows with any NaN (should be none in normal pipeline)
        good = np.isfinite(X).all(axis=1)
        X = X[good]
        if X.shape[0] == 0:
            continue
        X_by_patient[p_key] = X
    return X_by_patient, y_by_patient


def build_expression_matrices_from_tcns(
    *,
    tcns_dict: Dict[Tuple[int, ...], List],
    cell_profiles: Dict[Tuple[int, int], Dict[int, np.ndarray]],
) -> Tuple[Dict[str, Dict[Tuple[int, int], np.ndarray]], Dict[Tuple[int, int], str]]:
    """
    Fast alternative to `TCNAnalysis.get_all_marker_expressions_by_cell_type_and_label(...)`.

    Builds per-cell-type, per-(run,fov) matrices of cell expression profiles directly from `cell_profiles`,
    de-duplicating cells within each (cell_type, patient_key).

    Returns:
    - X_by_cell_type: {cell_type: {patient_key: (n_cells, n_markers)}}
    - key_to_label_dict: {patient_key: "Responders" | "Non Responders"} derived from `tcn.label`
    """
    rows: Dict[str, Dict[Tuple[int, int], List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    seen: Dict[str, Dict[Tuple[int, int], set[int]]] = defaultdict(lambda: defaultdict(set))
    key_to_label_dict: Dict[Tuple[int, int], str] = {}

    for _comb, cluster_tcns in tcns_dict.items():
        for tcn in cluster_tcns:
            run_id, fov_id = int(tcn.run_id[0]), int(tcn.fov_id[0])
            p_key = (run_id, fov_id)
            if p_key not in key_to_label_dict:
                key_to_label_dict[p_key] = "Responders" if int(tcn.label[0]) == 1 else "Non Responders"

            ct_indices = getattr(tcn, "cell_type_indeces_dict", None)
            if not ct_indices:
                continue

            prof_map = cell_profiles.get(p_key, {})
            for hop in range(4):
                for ct, by_hop in ct_indices.items():
                    if hop >= len(by_hop):
                        continue
                    for cell_id in by_hop[hop]:
                        cid = int(cell_id)
                        if cid in seen[ct][p_key]:
                            continue
                        vec = prof_map.get(cid, None)
                        if vec is None:
                            continue
                        v = np.asarray(vec).reshape(-1).astype(float, copy=False)
                        if v.size == 0:
                            continue
                        rows[ct][p_key].append(v)
                        seen[ct][p_key].add(cid)

    X_by_cell_type: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {}
    for ct, by_patient in rows.items():
        out: Dict[Tuple[int, int], np.ndarray] = {}
        for p_key, vecs in by_patient.items():
            if not vecs:
                continue
            try:
                out[p_key] = np.vstack(vecs)
            except Exception:
                min_len = min(v.size for v in vecs)
                out[p_key] = np.vstack([v[:min_len] for v in vecs])
        if out:
            X_by_cell_type[ct] = out

    return X_by_cell_type, key_to_label_dict


def build_expression_matrices_from_tcns_two_datasets(
    *,
    tcns_dict: Dict[Tuple[int, ...], List],
    cell_profiles: Dict[Tuple[int, int], Dict[int, np.ndarray]],
    idws_scores: Dict[Tuple[int, int], Dict[int, float]],
    idws_thresh: float = 0.5,
) -> Tuple[
    Dict[str, Dict[Tuple[int, int], np.ndarray]],
    Dict[str, Dict[Tuple[int, int], np.ndarray]],
    Dict[Tuple[int, int], str],
]:
    """
    Produce two datasets used in the original notebooks / `lasso_script.py`:
    - **Original**: all cells included in the TCN neighborhoods (de-duplicated)
    - **CPS/IDWS-filtered**: only cells with IDWS score >= +thresh for "Responders" patients,
      and <= -thresh for "Non Responders" patients.
    """
    rows_orig: Dict[str, Dict[Tuple[int, int], List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    rows_cps: Dict[str, Dict[Tuple[int, int], List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    seen_orig: Dict[str, Dict[Tuple[int, int], set[int]]] = defaultdict(lambda: defaultdict(set))
    seen_cps: Dict[str, Dict[Tuple[int, int], set[int]]] = defaultdict(lambda: defaultdict(set))
    key_to_label_dict: Dict[Tuple[int, int], str] = {}

    for _comb, cluster_tcns in tcns_dict.items():
        for tcn in cluster_tcns:
            run_id, fov_id = int(tcn.run_id[0]), int(tcn.fov_id[0])
            p_key = (run_id, fov_id)
            if p_key not in key_to_label_dict:
                key_to_label_dict[p_key] = "Responders" if int(tcn.label[0]) == 1 else "Non Responders"
            label = key_to_label_dict[p_key]

            ct_indices = getattr(tcn, "cell_type_indeces_dict", None)
            if not ct_indices:
                continue

            prof_map = cell_profiles.get(p_key, {})
            score_map = idws_scores.get(p_key, {})
            for hop in range(4):
                for ct, by_hop in ct_indices.items():
                    if hop >= len(by_hop):
                        continue
                    for cell_id in by_hop[hop]:
                        cid = int(cell_id)
                        vec = prof_map.get(cid, None)
                        if vec is None:
                            continue
                        v = np.asarray(vec).reshape(-1).astype(float, copy=False)
                        if v.size == 0:
                            continue

                        if cid not in seen_orig[ct][p_key]:
                            rows_orig[ct][p_key].append(v)
                            seen_orig[ct][p_key].add(cid)

                        s = score_map.get(cid, None)
                        if s is None:
                            continue
                        if (label == "Responders" and float(s) >= float(idws_thresh)) or (
                            label == "Non Responders" and float(s) <= -float(idws_thresh)
                        ):
                            if cid not in seen_cps[ct][p_key]:
                                rows_cps[ct][p_key].append(v)
                                seen_cps[ct][p_key].add(cid)

    def _stack(rows: Dict[str, Dict[Tuple[int, int], List[np.ndarray]]]) -> Dict[str, Dict[Tuple[int, int], np.ndarray]]:
        out: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {}
        for ct, by_patient in rows.items():
            d: Dict[Tuple[int, int], np.ndarray] = {}
            for p_key, vecs in by_patient.items():
                if not vecs:
                    continue
                try:
                    d[p_key] = np.vstack(vecs)
                except Exception:
                    min_len = min(v.size for v in vecs)
                    d[p_key] = np.vstack([v[:min_len] for v in vecs])
            if d:
                out[ct] = d
        return out

    return _stack(rows_orig), _stack(rows_cps), key_to_label_dict


def evaluate_model_with_folds_matrix(
    *,
    X_by_patient: Dict[Tuple[int, int], np.ndarray],
    y_by_patient: Dict[Tuple[int, int], int],
    selected_marker_indices: List[int],
    folds: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]],
    model_kind: str = "LogisticRegression",
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
    """
    Patient-level folds; cell-level metrics computed on pooled cells in each fold.
    Returns (cell_results, patient_results) where each metric is (mean,std) over folds.
    """
    cell_metrics: Dict[str, List[float]] = {"accuracy": [], "f1": [], "auc": []}
    patient_metrics: Dict[str, List[float]] = {"accuracy": [], "f1": [], "auc": []}
    nonzero_weights: List[float] = []

    idx = np.asarray(selected_marker_indices, dtype=int)

    for train_keys, test_keys in folds:
        # build X/y by concatenating patients
        X_train_parts = []
        y_train_parts = []
        for k in train_keys:
            Xk = X_by_patient.get(k)
            if Xk is None:
                continue
            X_train_parts.append(Xk[:, idx])
            y_train_parts.append(np.full((Xk.shape[0],), y_by_patient[k], dtype=int))
        X_test_parts = []
        y_test_parts = []
        patient_for_cell_test: List[Tuple[int, int]] = []
        for k in test_keys:
            Xk = X_by_patient.get(k)
            if Xk is None:
                continue
            X_test_parts.append(Xk[:, idx])
            y_test_parts.append(np.full((Xk.shape[0],), y_by_patient[k], dtype=int))
            patient_for_cell_test.extend([k] * Xk.shape[0])

        if not X_train_parts or not X_test_parts:
            continue
        X_train = np.vstack(X_train_parts)
        y_train = np.concatenate(y_train_parts)
        X_test = np.vstack(X_test_parts)
        y_test = np.concatenate(y_test_parts)

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        if model_kind == "Lasso":
            model = Lasso(alpha=0.05)
            model.fit(X_train, y_train)
            nonzero_weights.append(float(np.sum(model.coef_ != 0)))
            y_pred_cont = model.predict(X_test)
            y_pred = (y_pred_cont >= 0.0).astype(int)
            y_prob = y_pred_cont
        else:
            # `liblinear` tends to be stable for small feature sets (g up to 100)
            model = LogisticRegression(random_state=42, max_iter=400, solver="liblinear")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

        cell_metrics["accuracy"].append(float(accuracy_score(y_test, y_pred)))
        cell_metrics["f1"].append(float(f1_score(y_test, y_pred)))
        cell_metrics["auc"].append(float(roc_auc_score(y_test, y_prob)))

        # patient-level aggregation
        patient_pred_map: Dict[Tuple[int, int], List[float]] = defaultdict(list)
        patient_truth_map: Dict[Tuple[int, int], int] = {}
        for pk, yt, yp in zip(patient_for_cell_test, y_test, y_prob):
            patient_pred_map[pk].append(float(yp))
            patient_truth_map[pk] = int(yt)
        patient_preds = np.array([np.mean(v) for v in patient_pred_map.values()], dtype=float)
        patient_truth = np.array([patient_truth_map[k] for k in patient_pred_map.keys()], dtype=int)
        if len(np.unique(patient_truth)) < 2:
            continue
        patient_pred_bin = (patient_preds >= 0.5).astype(int)
        patient_metrics["accuracy"].append(float(accuracy_score(patient_truth, patient_pred_bin)))
        patient_metrics["f1"].append(float(f1_score(patient_truth, patient_pred_bin)))
        patient_metrics["auc"].append(float(roc_auc_score(patient_truth, patient_preds)))

    cell_results = {m: (float(np.mean(v)) if v else float("nan"), float(np.std(v)) if v else float("nan")) for m, v in cell_metrics.items()}
    patient_results = {m: (float(np.mean(v)) if v else float("nan"), float(np.std(v)) if v else float("nan")) for m, v in patient_metrics.items()}
    if model_kind == "Lasso":
        cell_results["nonzero_weights"] = (float(np.mean(nonzero_weights)) if nonzero_weights else 0.0, float(np.std(nonzero_weights)) if nonzero_weights else 0.0)
    return cell_results, patient_results


def plot_marker_subset_performance_panel(
    *,
    results_by_cell_type: Dict[str, Dict[str, Tuple[float, float]]],
    methods: List[str],
    g: int,
    outpath: Path,
    title: Optional[str] = None,
) -> None:
    """
    Line plot matching the manuscript description:
    x = marker-selection method (Random, Original, CPS, Shared)
    y = AUC per cell type (plus Overall Performance dashed line).
    """
    _ensure_dir(outpath.parent)
    cell_types = sorted(results_by_cell_type.keys())
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    cmap = plt.get_cmap("tab10")

    # per cell type
    for i, ct in enumerate(cell_types):
        ys = [results_by_cell_type[ct].get(m, (np.nan, np.nan))[0] for m in methods]
        ax.plot(x, ys, marker="o", linewidth=1.2, color=cmap(i % 10), label=ct)

    # overall (mean across cell types at each method)
    overall = []
    for m in methods:
        vals = [results_by_cell_type[ct].get(m, (np.nan, np.nan))[0] for ct in cell_types]
        vals = [v for v in vals if np.isfinite(v)]
        overall.append(float(np.mean(vals)) if vals else np.nan)
    ax.plot(x, overall, linestyle="--", linewidth=2.0, color="black", marker="s", label="Overall Performance")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel("AUC Score", fontsize=12)
    ax.set_xlabel("")
    if title is None:
        title = f"Classification of cells by tissue label (g={g})"
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(title="Cell Types", fontsize=9, title_fontsize=10, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def parse_csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript figure components (no notebooks).")
    parser.add_argument("--mode", default="all", choices=["all", "tcn_panels", "marker_panels", "top_markers", "performance"])
    parser.add_argument("--outdir", default="paper_figures")
    parser.add_argument("--from-raw", action="store_true", help="Recompute all notebook calculations from raw inputs (h5ad + npz).")
    parser.add_argument("--cache-dir", default="", help="Optional cache directory for from-raw checkpointing (disabled by default).")

    parser.add_argument("--results-pkl", default="results.pkl")
    parser.add_argument("--significance-npz", default="significance_scores.npz")
    parser.add_argument("--signature-csv", default="signature_idws.csv")
    parser.add_argument("--signature-orig-csv", default="signature_originL.csv")

    parser.add_argument("--combos", default="", help="Comma-separated combination numbers (1-indexed). Default: all available in signature CSV.")
    parser.add_argument("--idws-thresh", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05, help="CI alpha (e.g., 0.05 for 95%% CI).")
    parser.add_argument(
        "--q-threshold",
        type=float,
        default=0.05,
        help="BY-adjusted q-value threshold for selecting combinations (1.0 = include all filtered combinations).",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=100,
        help="Minimum number of TCN instances in a combination cluster to consider it (notebook default: 100).",
    )
    parser.add_argument("--min-patients", type=int, default=10)

    parser.add_argument("--cell-types", default="Mal,T.CD8", help="Comma-separated cell types for top-marker panels.")
    parser.add_argument("--top-n", type=int, default=10)

    parser.add_argument("--cell-metrics-pkl", default="cell_idws.pkl")
    parser.add_argument("--patient-metrics-pkl", default="patient_idws.pkl")

    # Raw-input pipeline defaults (match notebook)
    parser.add_argument("--h5ad-5612", default="adata_combined_fovs_scvi_1.h5ad")
    parser.add_argument("--h5ad-5619", default="adata_combined_fovs_scvi_2.h5ad")
    parser.add_argument("--cell-embedding-npz", default="cell_embedding.npz")
    parser.add_argument("--subgraph-embedding-npz", default="subgraph_embedding.npz")
    parser.add_argument(
        "--precomputed-scores-npz",
        default="",
        help=(
            "Optional NPZ containing per-cell significance scores aligned to "
            "--cell-embedding-npz. When provided, the TCN pipeline uses these "
            "scores directly instead of recomputing CPS/IDWS anchors."
        ),
    )
    parser.add_argument("--graphs-dir", default="data/CosMx/graphs", help="CosMx OmicsGraph directory used for TCN neighborhoods.")
    parser.add_argument("--marker-data-key", default="non_normalized", help="Graph node-data key used for marker-effect analyses.")
    parser.add_argument(
        "--idws-anchor-mode",
        default="model_se",
        choices=["model_se", "cne_max", "cne_mean", "cne_median"],
        help=(
            "Anchor representation used for CPS/IDWS. `model_se` uses saved model subgraph "
            "embeddings. `cne_*` pools cell niche embeddings within each labeled subgraph so "
            "anchors remain in CNE space."
        ),
    )
    parser.add_argument("--chosen-p", type=float, default=2.0)
    parser.add_argument("--n-pcs", type=int, default=10)
    parser.add_argument("--distance", default="euclidean")
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument(
        "--cell-type-group",
        default="T.CD4,T.CD8,T.cell,B.cell,Macrophage,NK",
        help="Cell types used for combination patterns (comma-separated).",
    )

    args = parser.parse_args()

    # Styling defaults (publication-friendly but still consistent with current notebooks)
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    # Use non-grid style to avoid SVG "grid" artifacts in some viewers.
    plt.style.use("seaborn-v0_8-white")

    root = Path(__file__).resolve().parents[1]
    outdir = (root / args.outdir).resolve()
    _ensure_dir(outdir)

    cache_dir = None
    if args.from_raw:
        cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
        pipeline = compute_from_raw_inputs(
            cell_embedding_npz=root / args.cell_embedding_npz,
            subgraph_embedding_npz=root / args.subgraph_embedding_npz,
            precomputed_scores_npz=(root / args.precomputed_scores_npz if args.precomputed_scores_npz else None),
            h5ad_5612=root / args.h5ad_5612,
            h5ad_5619=root / args.h5ad_5619,
            graphs_dir=root / args.graphs_dir,
            idws_anchor_mode=str(args.idws_anchor_mode),
            chosen_p=float(args.chosen_p),
            n_pcs=int(args.n_pcs),
            distance=str(args.distance),
            k=int(args.knn_k),
            cell_type_group=parse_csv_list(args.cell_type_group),
            min_cells=int(args.min_cells),
            min_patients=int(args.min_patients),
            q_threshold=float(args.q_threshold),
            alpha_ci=float(args.alpha),
            cache_dir=cache_dir,
            marker_data_key=args.marker_data_key,
            idws_threshold=float(args.idws_thresh),
        )
        # Build signature tables for downstream plots / RBO (saved under outdir)
        # IDWS signature
        sig_idws_csv = outdir / "signature_idws.csv"
        sig_orig_csv = outdir / "signature_originL.csv"
        rows_idws = signature_rows_from_marker_results(
            marker_results=pipeline["marker_results_idws"],
            marker_expr_results=pipeline["marker_expr_results_idws"],
            marker_names=pipeline["marker_names"],
            sclusters_indices=pipeline["sclusters_indices_idws"],
            top_n=20,
            include_effect_sizes=True,
        )
        signature_columns = [
            "Combination",
            "Hop",
            "Cell_Type",
            "Marker",
            "Direction",
            "P_Value",
            "Mean Expression",
            "P_Adj_BY",
            "Cliffs_Delta",
            "Cliffs_Delta_CI_Low",
            "Cliffs_Delta_CI_High",
        ]
        pd.DataFrame(rows_idws, columns=signature_columns).to_csv(sig_idws_csv, index=False)

        # Original-label signature (no BY q; keep notebook-like columns)
        rows_org_full = signature_rows_from_marker_results(
            marker_results=pipeline["marker_results_org"],
            marker_expr_results=pipeline["marker_expr_results_org"],
            marker_names=pipeline["marker_names"],
            sclusters_indices=pipeline["sclusters_indices_org"],
            top_n=20,
            include_effect_sizes=False,
        )
        # drop effect-size cols if present (shouldn't be) and keep notebook naming
        original_signature_columns = [
            "Combination",
            "Hop",
            "Cell_Type",
            "Marker",
            "Direction",
            "P_Value",
            "Mean Expression",
        ]
        pd.DataFrame(rows_org_full, columns=original_signature_columns).to_csv(sig_orig_csv, index=False)

        signature_df = read_signature_csv(sig_idws_csv)
        signature_orig_df = read_signature_original_csv(sig_orig_csv)
    else:
        signature_df = read_signature_csv(root / args.signature_csv)
        signature_orig_df = read_signature_original_csv(root / args.signature_orig_csv) if (root / args.signature_orig_csv).exists() else None

    available_combos = sorted(signature_df["Combination"].unique().tolist()) if not signature_df.empty else []
    selected_combos = parse_int_list(args.combos) if args.combos else available_combos

    if args.mode in {"all", "tcn_panels"}:
        if args.from_raw:
            results = pipeline["results"]
            scores_per_fov = pipeline["scores_per_fov"]
        else:
            results = load_pickle(root / args.results_pkl)
            scores_per_fov = load_scores_per_fov_from_significance_npz(root / args.significance_npz)

        # Identify significant combinations + stats (OR + q(BY)).
        sig_combos, comb_stats, sig_indices = TCNAnalysis.filter_significant_combinations(
            results,
            scores_per_fov,
            min_cells=args.min_cells,
            min_patients=args.min_patients,
            significance_level=args.q_threshold,
            idws_threshold=float(args.idws_thresh),
        )

        # Compute cell-type significance (without expression) for plotting.
        ct_sig = compute_cell_type_significance_only(
            sig_combos,
            scores_per_fov,
            idws_thresh=args.idws_thresh,
            alpha=args.alpha,
        )

        tcn_out = outdir / "tcn_panels"
        _ensure_dir(tcn_out)

        # Combination numbering matches the notebook convention:
        # `significant_indices[count] = comb_key`, where `count` increments in iteration order.
        num_to_comb = {int(idx) + 1: comb_key for idx, comb_key in sig_indices.items()}

        for comb_num in selected_combos:
            comb_key = num_to_comb.get(comb_num)
            if comb_key is None:
                continue

            tcns = sig_combos[comb_key]
            stats = comb_stats.get(comb_key, None)
            cell_type_group = infer_cell_type_group_for_combination(tcns, comb_key)

            # Panel: combination heatmap (+ OR/q(BY) in title).
            TCNAnalysis.plot_combination_heatmap(
                combination=np.array(comb_key),
                cell_type_group=cell_type_group,
                combination_number=int(comb_num),
                stats=stats,
                annotate_stats=True,
                stats_style="title",
                show_colorbar=False,
                show=False,
                save=True,
                outpath=str(tcn_out / f"combination_heatmap_{comb_num}.svg"),
            )

            # Panel: cell-type significance heatmap (+ OR CI annotations).
            TCNAnalysis.plot_cell_type_significance(
                ct_sig[comb_key],
                annotate_effect_sizes=True,
                effect_size_fontsize=9,
                show=False,
                save=True,
                outpath=str(tcn_out / f"ct_sig_{comb_num}.svg"),
            )

    if args.mode in {"all", "marker_panels"}:
        marker_out = outdir / "marker_panels"
        _ensure_dir(marker_out)

        for comb_num in selected_combos:
            sig = signature_dict_for_combination(signature_df, comb_num)
            if not sig:
                continue

            TCNAnalysis.plot_marker_signature(
                sig,
                combination_name=str(comb_num),
                use_expr=True,
                annotate_effect_sizes=False,
                show=False,
                save=True,
                outpath=str(marker_out / f"marker_heatmap_{comb_num}.svg"),
            )
            # Supplementary table (LaTeX + CSV) with effect sizes + CI.
            TCNAnalysis.export_marker_signature_table(
                sig,
                combination_name=str(comb_num),
                outpath_tex=str(marker_out / f"marker_signature_{comb_num}.tex"),
                outpath_csv=str(marker_out / f"marker_signature_{comb_num}.csv"),
            )

    if args.mode in {"all", "top_markers"}:
        top_out = outdir / "top_markers"
        _ensure_dir(top_out)
        for ct in parse_csv_list(args.cell_types):
            zdf = combined_z_from_signature_df(signature_df, cell_type=ct)
            zdf.to_csv(top_out / f"top_markers_combined_z_{ct}.csv", index=False)

            # One bar plot per hop (mirrors the manuscript panels).
            for hop in sorted(zdf["Hop"].unique().tolist()):
                plot_top_marker_combined_z_bars(
                    zdf,
                    outpath=top_out / f"top_markers_combined_z_{ct}_hop{hop}.svg",
                    top_n=args.top_n,
                    hop=int(hop),
                    title=f"{ct} (Hop {hop})",
                )

            # Effect size forest from the already-exported table.
            effect_csv = top_out / f"top_markers_effect_sizes_{ct}.csv"
            if args.from_raw:
                # Recompute the effect-size table from current marker_results (no stale CSVs).
                try:
                    TCNAnalysis.export_top_marker_effect_sizes_table(
                        marker_results=pipeline["marker_results_idws"],
                        marker_names=pipeline["marker_names"],
                        cell_type_to_plot=ct,
                        top_n=int(args.top_n),
                        outpath_tex=str(top_out / f"top_markers_effect_sizes_{ct}.tex"),
                        outpath_csv=str(effect_csv),
                    )
                except Exception:
                    pass
            if effect_csv.exists():
                plot_effect_size_forest_from_table(
                    effect_csv,
                    outpath=top_out / f"top_markers_effect_size_forest_{ct}.svg",
                    title=f"{ct} top markers: Cliff's δ (95% CI)",
                )

            # SFig14-style responder/non-responder panels (derived from signature table).
            plot_top_marker_sign_cell_type_sfig14(
                zdf,
                cell_type=ct,
                outpath=top_out / f"top_markers_sign_cell_type_{ct}.svg",
                top_n=args.top_n,
            )

    if args.mode in {"all", "performance"}:
        perf_out = outdir / "performance"
        _ensure_dir(perf_out)
        # Recompute marker-subset performance panels from the current inputs
        # (do NOT copy pre-rendered SVGs; inputs may change).
        if not args.from_raw:
            raise ValueError(
                "Performance panels require `--from-raw` so we can recompute marker expressions and marker rankings "
                "from the current input files."
            )

        # Build per-(cell type, patient) expression matrices from current inputs.
        # This is the recomputable equivalent of the notebook's `get_all_marker_expressions_by_cell_type_and_label`,
        # but much faster (and avoids iterating over 960 markers per cell in Python).
        X_by_cell_type, key_to_label_dict = build_expression_matrices_from_tcns(
            tcns_dict=pipeline["results"],
            cell_profiles=pipeline["cell_profiles"],
        )

        # Marker rankings (same as notebook / `lasso_script.py`): rank by abs(z) from combined marker dict.
        import copy
        _, _, combined_org = TCNAnalysis.get_comb_markers_dict_and_expr_per_marker(
            pipeline["marker_names"], float(args.q_threshold), copy.deepcopy(pipeline["marker_results_org"]), copy.deepcopy(pipeline["marker_expr_results_org"])
        )
        _, _, combined_idws = TCNAnalysis.get_comb_markers_dict_and_expr_per_marker(
            pipeline["marker_names"], float(args.q_threshold), copy.deepcopy(pipeline["marker_results_idws"]), copy.deepcopy(pipeline["marker_expr_results_idws"])
        )
        top_markers_org = {
            ct: [m for m, _v in sorted(d.items(), key=lambda x: abs(float(x[1].get("z", 0.0))), reverse=True)]
            for ct, d in (combined_org or {}).items()
        }
        top_markers_cps = {
            ct: [m for m, _v in sorted(d.items(), key=lambda x: abs(float(x[1].get("z", 0.0))), reverse=True)]
            for ct, d in (combined_idws or {}).items()
        }

        marker_names = pipeline["marker_names"]
        marker_to_idx = {m: i for i, m in enumerate(marker_names)}

        folds = create_patient_folds(key_to_label_dict, k=5, repeats=1, seed=0)

        # Use the "Original" cell set for the classification task described in the manuscript.
        # (Marker sets differ: Original vs CPS, but label is the original tissue label.)
        methods = ["Random", "Original", "CPS", "Shared"]

        for g in [10, 25, 50, 100]:
            cache_dir_eff = cache_dir if cache_dir is not None else None
            cache_path = (cache_dir_eff / f"perf_marker_ct_clf_g{g}.pkl") if cache_dir_eff is not None else None
            if cache_path is not None and cache_path.exists():
                perf = load_pickle(cache_path)
            else:
                perf = {}
                for ct, X_by_patient in X_by_cell_type.items():
                    print(f"[perf] g={g} cell_type={ct}", flush=True)
                    # patient labels for this cell type
                    y_by_patient = {
                        p_key: (1 if key_to_label_dict[p_key] == "Responders" else 0)
                        for p_key in X_by_patient.keys()
                        if p_key in key_to_label_dict
                    }
                    if len(set(y_by_patient.values())) < 2:
                        continue

                    # deterministic marker sets
                    org_list = top_markers_org.get(ct, [])[:g]
                    cps_list = top_markers_cps.get(ct, [])[:g]
                    shared = [m for m in org_list if m in set(cps_list)]

                    # Evaluate each method
                    ct_res: Dict[str, Tuple[float, float]] = {}

                    # Random: average over 100 random samples (as in LaTeX)
                    rng = np.random.default_rng(0)
                    rand_means = []
                    for _ in range(100):
                        rand_markers = rng.choice(marker_names, size=min(g, len(marker_names)), replace=False).tolist()
                        idxs = [marker_to_idx[m] for m in rand_markers if m in marker_to_idx]
                        if len(idxs) < 2:
                            continue
                        cell_res, _pat_res = evaluate_model_with_folds_matrix(
                            X_by_patient=X_by_patient,
                            y_by_patient=y_by_patient,
                            selected_marker_indices=idxs,
                            folds=folds,
                            model_kind="LogisticRegression",
                        )
                        rand_means.append(cell_res.get("auc", (np.nan, np.nan))[0])
                    ct_res["Random"] = (float(np.nanmean(rand_means)) if rand_means else float("nan"), float(np.nanstd(rand_means)) if rand_means else float("nan"))

                    # Original / CPS / Shared
                    for name, lst in [("Original", org_list), ("CPS", cps_list), ("Shared", shared)]:
                        idxs = [marker_to_idx[m] for m in lst if m in marker_to_idx]
                        if len(idxs) < 2:
                            ct_res[name] = (float("nan"), float("nan"))
                            continue
                        cell_res, _pat_res = evaluate_model_with_folds_matrix(
                            X_by_patient=X_by_patient,
                            y_by_patient=y_by_patient,
                            selected_marker_indices=idxs,
                            folds=folds,
                            model_kind="LogisticRegression",
                        )
                        ct_res[name] = cell_res.get("auc", (float("nan"), float("nan")))

                    perf[str(ct)] = ct_res
                    # checkpoint after each cell type (so we can resume if interrupted)
                    if cache_path is not None:
                        save_pickle(cache_path, perf)

                if cache_path is not None:
                    save_pickle(cache_path, perf)

            plot_marker_subset_performance_panel(
                results_by_cell_type=perf,
                methods=methods,
                g=g,
                outpath=perf_out / f"marker_ct_clf_{g}.svg",
                title=f"Classification of Cells by Tissue of Origin (g={g})",
            )

        # RBO panels (recomputed from signature tables)
        try:
            if args.from_raw:
                rbo_df = compute_rbo_similarity_df_notebook_style(
                    marker_names=pipeline["marker_names"],
                    marker_results_org=pipeline["marker_results_org"],
                    marker_expr_results_org=pipeline["marker_expr_results_org"],
                    marker_results_idws=pipeline["marker_results_idws"],
                    marker_expr_results_idws=pipeline["marker_expr_results_idws"],
                    q_threshold=float(args.q_threshold),
                    p=0.9,
                )
            else:
                sig_orig = signature_orig_df if signature_orig_df is not None else read_signature_original_csv(root / args.signature_orig_csv)
                rbo_df = compute_rbo_similarity_df(sig_orig, signature_df, p=0.9)
            if not rbo_df.empty:
                rbo_df.to_csv(perf_out / "rbo_similarity.csv", index=False)
                plot_rbo_bar(rbo_df, perf_out / "RBO_new.svg")
                # Recompute the T-cell comparison panel from current inputs (no stale pickles).
                # We build two datasets (Original and CPS/IDWS-filtered), then evaluate AUC for
                # marker subsets (Original vs CPS) for the T cell types.
                X_orig_ct, X_cps_ct, key_to_label = build_expression_matrices_from_tcns_two_datasets(
                    tcns_dict=pipeline["results"],
                    cell_profiles=pipeline["cell_profiles"],
                    idws_scores=pipeline["scores_per_fov"],
                    idws_thresh=float(args.idws_thresh),
                )
                folds_tc = create_patient_folds(key_to_label, k=5, repeats=1, seed=0)

                def _compute_metrics_for_dataset(X_by_ct: Dict[str, Dict[Tuple[int, int], np.ndarray]]) -> Dict:
                    out: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]] = {}
                    for ct in ["T.CD4", "T.CD8", "T.cell"]:
                        X_by_patient = X_by_ct.get(ct, {})
                        if not X_by_patient:
                            continue
                        y_by_patient = {
                            p_key: (1 if key_to_label[p_key] == "Responders" else 0)
                            for p_key in X_by_patient.keys()
                            if p_key in key_to_label
                        }
                        if len(set(y_by_patient.values())) < 2:
                            continue

                        # For this panel we only need AUC for the two marker sets.
                        org_list = top_markers_org.get(ct, [])[:25]
                        cps_list = top_markers_cps.get(ct, [])[:25]
                        idx_org = [marker_to_idx[m] for m in org_list if m in marker_to_idx]
                        idx_cps = [marker_to_idx[m] for m in cps_list if m in marker_to_idx]

                        ct_out: Dict[str, Dict[str, Tuple[float, float]]] = {}
                        for method_name, idxs in [("Original", idx_org), ("IDWS", idx_cps)]:
                            if len(idxs) < 2:
                                continue
                            cell_res, _pat_res = evaluate_model_with_folds_matrix(
                                X_by_patient=X_by_patient,
                                y_by_patient=y_by_patient,
                                selected_marker_indices=idxs,
                                folds=folds_tc,
                                model_kind="LogisticRegression",
                            )
                            ct_out[method_name] = {"auc": cell_res.get("auc", (float("nan"), float("nan")))}
                        if ct_out:
                            out[ct] = ct_out
                    return out

                cell_orig_metrics = _compute_metrics_for_dataset(X_orig_ct)
                cell_idws_metrics = _compute_metrics_for_dataset(X_cps_ct)

                # Write to outdir for reproducibility and reuse in plotting helper.
                cell_orig_pkl = perf_out / "cell_orig.pkl"
                cell_idws_pkl = perf_out / "cell_idws.pkl"
                save_pickle(cell_orig_pkl, cell_orig_metrics)
                save_pickle(cell_idws_pkl, cell_idws_metrics)

                plot_tcell_comp_panel(
                    cell_orig_pkl=cell_orig_pkl,
                    cell_idws_pkl=cell_idws_pkl,
                    rbo_df=rbo_df,
                    outpath=perf_out / "Tcell_comp.svg",
                )
        except Exception:
            # If signature tables are missing or malformed, keep pipeline running.
            pass


if __name__ == "__main__":
    main()
