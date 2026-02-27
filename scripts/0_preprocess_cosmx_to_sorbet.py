#!/usr/bin/env python3
"""
Preprocess CosMx spatial transcriptomics data for SORBET.

This script:
1. Loads raw CosMx exprMat and metadata
2. Performs QC using scanpy: filters low-quality cells (total counts, genes detected,
   negative probe fraction, cell area) and selects highly variable / differentially
   expressed markers
3. Builds graph structure from spatial edges (Delaunay or distance-based)
4. Maps clinical labels (responder/non-responder) to FOVs
5. Outputs SORBET-compatible format: cell_profiles.csv, cell_metadata_profiles.csv,
   graph_edges.csv, graph_labels.csv

Usage:
    python scripts/0_preprocess_cosmx_to_sorbet.py /banach1/joe/projects/SORBET/data/CosMx \\
        --output_dir data/cosmx_processed
    python scripts/0_preprocess_cosmx_to_sorbet.py /banach1/joe/projects/SORBET/data/CosMx \\
        --output_dir data/cosmx_processed --test_sample  # Test on one FOV
"""

import os
import argparse
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import scanpy as sc
    from anndata import AnnData
    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False

# CosMx gene panel: exclude negative probes from expression analysis but use for QC
NEG_PROBE_PREFIX = "NegPrb"


def load_cosmx_expr_mat(expr_path: str) -> pd.DataFrame:
    """Load CosMx expression matrix. Rows are cells (fov, cell_ID), cols are genes."""
    return pd.read_csv(expr_path)


def load_cosmx_metadata(metadata_path: str) -> pd.DataFrame:
    """Load CosMx cell metadata (Area, proteomic markers, etc.)."""
    return pd.read_csv(metadata_path)


def get_transcriptomic_and_neg_probe_cols(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Split gene columns into transcriptomic markers and negative probes."""
    gene_cols = [c for c in df.columns if c not in ("fov", "cell_ID")]
    transcriptomic = [c for c in gene_cols if not c.startswith(NEG_PROBE_PREFIX)]
    neg_probes = [c for c in gene_cols if c.startswith(NEG_PROBE_PREFIX)]
    return transcriptomic, neg_probes


def compute_hvg_genes(
    expr_df: pd.DataFrame,
    transcriptomic_genes: List[str],
    neg_probes: List[str],
    sample_size: Optional[int] = 50000,
    n_top_hvg: Optional[int] = None,
    min_cells: int = 3,
    hvg_criterion: str = "dispersion",
    min_disp: float = 0.5,
    hvg_pct: float = 0.2,
) -> List[str]:
    """
    Compute highly variable genes (most differentially expressed markers).

    Smart criteria for HVG count (instead of arbitrary 500):
    - 'dispersion': Use min_disp threshold (Seurat default 0.5). Genes with normalized
      dispersion above this are kept. Data-driven, adapts to dataset.
    - 'pct': Top hvg_pct (e.g. 20%) of genes by dispersion. Scales with panel size.
    - 'n_top': Fixed number n_top_hvg (fallback if neither above suits).

    Uses scanpy when available (recommended for dispersion-based selection).
    """
    if sample_size and len(expr_df) > sample_size:
        expr_sample = expr_df.sample(n=sample_size, random_state=42)
    else:
        expr_sample = expr_df

    X = expr_sample[transcriptomic_genes].values.astype(np.float32)
    gene_mask = (X > 0).sum(axis=0) >= min_cells
    X = X[:, gene_mask]
    genes_filtered = [g for g, m in zip(transcriptomic_genes, gene_mask) if m]

    if HAS_SCANPY:
        adata = AnnData(X, var=pd.DataFrame(index=genes_filtered))
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        if hvg_criterion == "dispersion":
            # Data-driven: genes with normalized dispersion > min_disp (Seurat default)
            sc.pp.highly_variable_genes(
                adata, n_top_genes=None, flavor="seurat",
                min_disp=min_disp, min_mean=0.0125, max_mean=3,
            )
        elif hvg_criterion == "pct":
            n = max(50, int(len(genes_filtered) * hvg_pct))
            sc.pp.highly_variable_genes(adata, n_top_genes=n, flavor="seurat")
        else:
            n = n_top_hvg or 500
            sc.pp.highly_variable_genes(adata, n_top_genes=min(n, len(genes_filtered)), flavor="seurat")

        return adata.var_names[adata.var["highly_variable"]].tolist()

    # Fallback: variance-based selection
    X_norm = X / (X.sum(axis=1, keepdims=True) + 1e-10) * 1e4
    X_log = np.log1p(X_norm)
    mean_per_gene = X_log.mean(axis=0)
    var_per_gene = X_log.var(axis=0)
    dispersion = np.where(mean_per_gene > 1e-6, var_per_gene / (mean_per_gene + 1e-6), 0)

    if hvg_criterion == "dispersion":
        # Keep genes with dispersion >= min_disp (match scanpy/seurat)
        mask = dispersion >= min_disp
        return [genes_filtered[i] for i in np.where(mask)[0]] or [genes_filtered[i] for i in np.argsort(dispersion)[::-1][:200]]
    elif hvg_criterion == "pct":
        n = max(50, int(len(genes_filtered) * hvg_pct))
        top_idx = np.argsort(dispersion)[::-1][:n]
        return [genes_filtered[i] for i in top_idx]
    else:
        n = n_top_hvg or 500
        top_idx = np.argsort(dispersion)[::-1][:n]
        return [genes_filtered[i] for i in top_idx]


def preprocess_fov_cells(
    fov_expr: pd.DataFrame,
    genes_to_use: List[str],
    neg_probes: List[str],
    qc_params: dict,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    QC filter cells for one FOV. Returns (filtered expr dataframe, list of valid cell IDs).
    """
    X = fov_expr[genes_to_use].values
    min_genes = qc_params.get("min_genes", 10)
    max_genes = qc_params.get("max_genes", 8000)
    max_pct_neg = qc_params.get("max_pct_counts_neg_probes", 10.0)
    min_area = qc_params.get("min_area")
    max_area = qc_params.get("max_area")

    n_genes = (X > 0).sum(axis=1)
    mask = (n_genes >= min_genes) & (n_genes <= max_genes)

    if neg_probes and all(c in fov_expr.columns for c in neg_probes):
        neg_counts = fov_expr[neg_probes].sum(axis=1).values
        total_counts = fov_expr[genes_to_use + neg_probes].sum(axis=1).values
        pct_neg = 100 * neg_counts / (total_counts + 1e-10)
        mask = mask & (pct_neg <= max_pct_neg)

    if "Area" in fov_expr.columns:
        area = fov_expr["Area"].values
        if min_area is not None:
            mask = mask & (area >= min_area)
        if max_area is not None:
            mask = mask & (area <= max_area)

    valid_cells = fov_expr.loc[mask, "cell_ID"].tolist()
    return fov_expr[fov_expr["cell_ID"].isin(valid_cells)], valid_cells


def _combine_to_input_data(output_dir: str, input_data_dir: str) -> None:
    """Combine per-run CSVs into single SORBET input_data directory."""
    os.makedirs(input_data_dir, exist_ok=True)
    run_dirs = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d)) and d.startswith("Run")]
    dfs = {k: [] for k in ["cell_profiles", "cell_metadata_profiles", "graph_edges", "graph_labels"]}
    for run in sorted(run_dirs):
        rpath = os.path.join(output_dir, run)
        for name, fname in [("cell_profiles", "cell_profiles.csv"), ("cell_metadata_profiles", "cell_metadata_profiles.csv"),
                            ("graph_edges", "graph_edges.csv"), ("graph_labels", "graph_labels.csv")]:
            fp = os.path.join(rpath, fname)
            if os.path.exists(fp):
                dfs[name].append(pd.read_csv(fp))
    for name, csv_name in [("cell_profiles", "cell_profiles.csv"), ("cell_metadata_profiles", "cell_metadata_profiles.csv"),
                           ("graph_edges", "graph_edges.csv"), ("graph_labels", "graph_labels.csv")]:
        if dfs[name]:
            pd.concat(dfs[name], ignore_index=True).to_csv(os.path.join(input_data_dir, csv_name), index=False)


def load_graph_edges(graph_path: str) -> pd.DataFrame:
    """Load spatial graph edges (fov, cell_ID_1, cell_ID_2)."""
    return pd.read_csv(graph_path)


def build_fov_to_label_map(
    sample_mapping_path: str,
    clinical_metadata_path: str,
    run_id: str,
) -> dict:
    """
    Map FOV (field of view) to graph label (0=non-responder, 1=responder).
    """
    sample_map = pd.read_csv(sample_mapping_path)
    clinical = pd.read_csv(clinical_metadata_path)

    tma_col = "TMA1_5612" if "5612" in str(run_id) else "TMA2_5619"

    mapping = sample_map[["CPID", tma_col]].dropna()
    mapping = mapping[mapping[tma_col] != "X"]
    mapping = mapping.astype({tma_col: int})

    response_map = {"CR": 1, "PR": 1, "SD": 0, "PD": 0}
    clinical["label"] = clinical["BEST_RESPONSE_BY_SCAN"].map(response_map)

    fov_labels = mapping.merge(clinical[["CPID", "label"]], on="CPID", how="left")
    fov_to_label = dict(zip(fov_labels[tma_col], fov_labels["label"]))

    return fov_to_label


def process_run(
    run_name: str,
    expr_path: str,
    metadata_path: str,
    graph_path: str,
    fov_to_label: dict,
    transcriptomic_genes: List[str],
    proteomic_markers: List[str],
    output_dir: str,
    qc_params: dict,
    test_sample: bool = False,
) -> Optional[str]:
    """Process one CosMx run into SORBET format."""
    expr = load_cosmx_expr_mat(expr_path)
    metadata = load_cosmx_metadata(metadata_path)
    edges_df = load_graph_edges(graph_path)

    transcriptomic, neg_probes = get_transcriptomic_and_neg_probe_cols(expr)
    genes_to_use = transcriptomic_genes if transcriptomic_genes else transcriptomic

    expr_meta = expr.merge(
        metadata,
        on=["fov", "cell_ID"],
        how="inner",
    )
    # Remove duplicate columns from merge
    expr_meta = expr_meta.loc[:, ~expr_meta.columns.duplicated()]

    run_output_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_output_dir, exist_ok=True)

    cell_profiles_list = []
    cell_metadata_list = []
    graph_edges_list = []
    graph_labels_list = []

    fovs = sorted(expr_meta["fov"].unique())
    run_id = "5612" if "5612" in run_name else "5619"

    for fov in tqdm(fovs, desc=f"Processing {run_name}"):
        graph_id = f"run_{run_id}_fov_{fov}"

        if fov not in fov_to_label:
            continue

        label = int(fov_to_label[fov])

        fov_expr = expr_meta[expr_meta["fov"] == fov].copy()

        filtered_expr, valid_cells = preprocess_fov_cells(
            fov_expr, genes_to_use, neg_probes, qc_params
        )

        if len(valid_cells) < 50:
            continue

        fov_meta = metadata[(metadata["fov"] == fov) & (metadata["cell_ID"].isin(valid_cells))]
        fov_meta = fov_meta.set_index("cell_ID").loc[filtered_expr["cell_ID"]].reset_index()
        proteomic_data = fov_meta[proteomic_markers].values

        for _, row in filtered_expr.iterrows():
            cid = row["cell_ID"]
            gene_vals = [float(row[g]) for g in genes_to_use]
            cell_profiles_list.append([graph_id, cid] + gene_vals)

        for i, cid in enumerate(filtered_expr["cell_ID"].values):
            meta_row = [graph_id, cid] + proteomic_data[i].tolist()
            cell_metadata_list.append(meta_row)

        fov_edges = edges_df[edges_df["fov"] == fov]
        valid_set = set(valid_cells)
        for _, row in fov_edges.iterrows():
            c1, c2 = row["cell_ID_1"], row["cell_ID_2"]
            if c1 in valid_set and c2 in valid_set:
                graph_edges_list.append([graph_id, c1, c2])

        graph_labels_list.append([graph_id, label])

        if test_sample:
            break

    if not cell_profiles_list:
        return None

    profile_cols = ["Graph_ID", "Cell_ID"] + genes_to_use
    pd.DataFrame(cell_profiles_list, columns=profile_cols).to_csv(
        os.path.join(run_output_dir, "cell_profiles.csv"),
        index=False,
    )

    meta_cols = ["Graph_ID", "Cell_ID"] + proteomic_markers
    pd.DataFrame(cell_metadata_list, columns=meta_cols).to_csv(
        os.path.join(run_output_dir, "cell_metadata_profiles.csv"),
        index=False,
    )

    pd.DataFrame(graph_edges_list, columns=["Graph_ID", "Cell_ID_1", "Cell_ID_2"]).to_csv(
        os.path.join(run_output_dir, "graph_edges.csv"),
        index=False,
    )

    pd.DataFrame(graph_labels_list, columns=["Graph_ID", "Label"]).to_csv(
        os.path.join(run_output_dir, "graph_labels.csv"),
        index=False,
    )

    return run_output_dir


def main():
    parser = argparse.ArgumentParser(description="Preprocess CosMx data for SORBET")
    parser.add_argument(
        "data_root",
        type=str,
        nargs="?",
        default="/banach1/joe/projects/SORBET/data/CosMx",
        help="Root path to CosMx data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/cosmx_processed",
        help="Output directory for SORBET input files",
    )
    parser.add_argument(
        "--test_sample",
        action="store_true",
        help="Test on a single FOV from Run5612_TMA1 only",
    )
    parser.add_argument("--min_genes", type=int, default=10)
    parser.add_argument("--max_genes", type=int, default=8000)
    parser.add_argument("--max_pct_neg_probes", type=float, default=10.0)
    parser.add_argument(
        "--hvg_criterion",
        type=str,
        default="dispersion",
        choices=["dispersion", "pct", "n_top"],
        help="HVG selection: 'dispersion'=min_disp threshold (data-driven, recommended), "
        "'pct'=top %% of genes, 'n_top'=fixed number",
    )
    parser.add_argument("--min_disp", type=float, default=0.5, help="Min normalized dispersion (Seurat default)")
    parser.add_argument("--hvg_pct", type=float, default=0.2, help="Top fraction of genes when hvg_criterion=pct")
    parser.add_argument("--n_top_hvg", type=int, default=500, help="Fixed number when hvg_criterion=n_top")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    raw_data = data_root / "raw_data" / "5 Raw data"
    metadata_dir = data_root / "raw_data" / "8 Metadata"
    processed = data_root / "processed_data"

    qc_params = {
        "min_genes": args.min_genes,
        "max_genes": args.max_genes,
        "max_pct_counts_neg_probes": args.max_pct_neg_probes,
        "min_area": 1000,
        "max_area": 50000,
    }

    proteomic_markers = [
        "Mean.MembraneStain", "Max.MembraneStain", "Mean.S100B", "Max.S100B",
        "Mean.CD45", "Max.CD45", "Mean.CD3", "Max.CD3", "Mean.DAPI", "Max.DAPI",
    ]

    runs = [
        ("Run5612_TMA1", "5612", "graph_tma_1_run5612_dist_delaunay.csv"),
        ("Run5619_TMA2", "5619", "graph_tma_2_run5619_dist_delaunay.csv"),
    ]

    sample_mapping = processed / "TMA_376_sample_mapping_simplified.csv"
    clinical_metadata = metadata_dir / "TMA_376_clinical_metadata.csv"

    transcriptomic_genes = None

    for run_name, run_id, graph_file in runs:
        expr_path = raw_data / run_name / f"{run_name}_exprMat_file.csv"
        meta_path = raw_data / run_name / f"{run_name}_metadata_file.csv"
        graph_path = processed / graph_file

        if not expr_path.exists():
            print(f"Skipping {run_name}: exprMat not found at {expr_path}")
            continue

        if transcriptomic_genes is None:
            expr = load_cosmx_expr_mat(str(expr_path))
            transcriptomic, neg_probes = get_transcriptomic_and_neg_probe_cols(expr)
            transcriptomic_genes = compute_hvg_genes(
                expr, transcriptomic, neg_probes,
                sample_size=50000,
                n_top_hvg=args.n_top_hvg,
                hvg_criterion=args.hvg_criterion,
                min_disp=args.min_disp,
                hvg_pct=args.hvg_pct,
            )
            method = "scanpy" if HAS_SCANPY else "fallback"
            print(f"Selected {len(transcriptomic_genes)} highly variable genes (method={method}, criterion={args.hvg_criterion})")

        fov_to_label = build_fov_to_label_map(
            str(sample_mapping), str(clinical_metadata), run_id
        )

        if args.test_sample and run_name != "Run5612_TMA1":
            continue

        out = process_run(
            run_name=run_name,
            expr_path=str(expr_path),
            metadata_path=str(meta_path),
            graph_path=str(graph_path),
            fov_to_label=fov_to_label,
            transcriptomic_genes=transcriptomic_genes,
            proteomic_markers=proteomic_markers,
            output_dir=args.output_dir,
            qc_params=qc_params,
            test_sample=args.test_sample,
        )

        if args.test_sample:
            print("Test run complete. Use without --test_sample for full dataset.")
            break

    # Combine all runs into single input_data for SORBET tutorial compatibility
    input_data_dir = os.path.join(args.output_dir, "input_data")
    if os.path.exists(args.output_dir) and not args.test_sample:
        _combine_to_input_data(args.output_dir, input_data_dir)
        print(f"SORBET input_data at: {input_data_dir}")

    print(f"Done. Output in {args.output_dir}")


if __name__ == "__main__":
    main()
