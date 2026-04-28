"""Load graph_id -> soft label (CR/PR/SD/PD mapped to [0,1]) from clinical + sample mapping."""
from typing import Dict, Optional
import os
import numpy as np


# Default soft mapping: CR=1, PR=0.75, SD=0.25, PD=0
SOFT_RESPONSE_MAP = {"CR": 1.0, "PR": 0.75, "SD": 0.25, "PD": 0.0}


def load_graph_soft_labels(
    graphs_dir: str,
    sample_mapping_path: Optional[str] = None,
    clinical_metadata_path: Optional[str] = None,
    soft_map: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Build graph_id (filename stem) -> soft label in [0,1].

    Parses graph filenames like run_5612_fov_1.h5py -> run 5612, fov 1.
    Uses sample_mapping (CPID, TMA1_5612, TMA2_5619) and clinical (CPID, BEST_RESPONSE_BY_SCAN).
    If paths are None or files missing, returns empty dict (no soft labels).
    """
    if not sample_mapping_path or not os.path.isfile(sample_mapping_path):
        return {}
    if not clinical_metadata_path or not os.path.isfile(clinical_metadata_path):
        return {}
    try:
        import pandas as pd
    except ImportError:
        return {}

    soft_map = soft_map or SOFT_RESPONSE_MAP
    clinical = pd.read_csv(clinical_metadata_path)
    if "BEST_RESPONSE_BY_SCAN" not in clinical.columns:
        return {}
    clinical["soft_label"] = clinical["BEST_RESPONSE_BY_SCAN"].map(lambda x: soft_map.get(str(x).strip(), 0.5))

    sample_map = pd.read_csv(sample_mapping_path)
    if "CPID" not in sample_map.columns:
        return {}
    merged = sample_map.merge(clinical[["CPID", "soft_label"]], on="CPID", how="left")
    for col in ["TMA1_5612", "TMA2_5619"]:
        if col not in merged.columns:
            merged[col] = np.nan

    out = {}
    for fname in os.listdir(graphs_dir):
        if not fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(fname)[0]
        parts = graph_id.split("_")
        if len(parts) < 4 or parts[0] != "run" or parts[2] != "fov":
            continue
        try:
            run_num = int(parts[1])
            fov_num = int(parts[3])
        except ValueError:
            continue
        tma_col = "TMA1_5612" if run_num == 5612 else "TMA2_5619"
        if tma_col not in merged.columns or merged[tma_col].isna().all():
            continue
        try:
            fov_vals = pd.to_numeric(merged[tma_col], errors="coerce")
        except Exception:
            continue
        row = merged[fov_vals == fov_num]
        if row.empty:
            row = merged[merged[tma_col].astype(str).str.strip() == str(fov_num)]
        if row.empty:
            continue
        out[graph_id] = float(row["soft_label"].iloc[0])
    return out
