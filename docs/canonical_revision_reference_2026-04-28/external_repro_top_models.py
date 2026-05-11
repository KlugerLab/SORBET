from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .cosmx_search import (
    DEFAULT_FULL_CV_SUBGRAPHS,
    DEFAULT_GRAPH_LEVEL_SUBGRAPHS,
    DEFAULT_MARKER,
    DEFAULT_N_HOPS,
    DEFAULT_SCREEN_BATCH_WEIGHT,
    DEFAULT_SCREEN_CV_WEIGHT,
    DEFAULT_THRESHOLD_STRATEGY,
    DEFAULT_FINAL_REPEATS,
)

EXPERIMENT_FAMILY = "external_repro_top_models_v1"
TRACK_A = "track_a_external_splits"
TRACK_A_FIXED_MASKS = "track_a_external_splits_fixed_masks"
TRACK_B = "track_b_canonical_splits"
TRACKS = (TRACK_A, TRACK_A_FIXED_MASKS, TRACK_B)

EXTERNAL_FIXED_SUBGRAPH_MASK = (
    "/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p"
)
EXTERNAL_FIXED_SUBGRAPH_MASK_SHA256 = "07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d"

EXTERNAL_REPRO_TARGETS = {
    "E0_uncertainty_heuristic_external_top": {
        "family": "uncertainty_heuristic",
        "external_mean_auroc": 0.8116666666666669,
        "external_mean_pr_auc": 0.8064,
    },
    "E1_subgraph_attention_external_top": {
        "family": "subgraph_attention",
        "external_mean_auroc": 0.8126666666666664,
        "external_mean_pr_auc": 0.8137,
    },
    "E2_dispersion_shrinkage_external_top": {
        "family": "dispersion_shrinkage",
        "external_mean_auroc": 0.77125,
        "external_mean_pr_auc": 0.7109,
    },
}

CURRENT_PHASE2_REFERENCE = {
    "candidate_id": "F7_report_gw010_soft_labels__T6_global_mean",
    "cv_auroc_mean": 0.7060,
    "batch_holdout_auroc": 0.7008547008547008,
    "final_score": 0.7044564102564103,
}


@dataclass(frozen=True)
class ExternalCandidateSpec:
    candidate_id: str
    family_id: str
    model_family: str
    selected_config: str
    graph_aggregation: str

    def to_manifest_dict(
        self,
        *,
        parameter_space_file: Path,
        hyperparameters_file: Path,
        parameter_payload: Mapping[str, Any],
        hyperparameters_payload: Mapping[str, Any],
        paths: Mapping[str, Any],
    ) -> Dict[str, Any]:
        target = EXTERNAL_REPRO_TARGETS[self.candidate_id]
        return {
            "candidate_id": self.candidate_id,
            "family_id": self.family_id,
            "model_family": self.model_family,
            "template_id": "external_selected_config",
            "normalization_key": "spanorm_to_range",
            "graph_aggregation": self.graph_aggregation,
            "parameter_source": "assets/reproduction_bundle",
            "selected_config": self.selected_config,
            "external_family": target["family"],
            "external_mean_auroc": target["external_mean_auroc"],
            "external_mean_pr_auc": target["external_mean_pr_auc"],
            "parameter_space_file": str(parameter_space_file),
            "hyperparameters_file": str(hyperparameters_file),
            "parameter_payload": dict(parameter_payload),
            "hyperparameters_payload": dict(hyperparameters_payload),
            "graphs_dirpath": str(paths["graphs_dirpath"]),
            "marker": DEFAULT_MARKER,
            "training_seed": int(paths["training_seed"]),
            "n_subgraphs_full_cv": DEFAULT_FULL_CV_SUBGRAPHS,
            "n_subgraphs_graph_level": DEFAULT_GRAPH_LEVEL_SUBGRAPHS,
            "n_hops_per_subgraph": DEFAULT_N_HOPS,
            "use_absolute_expression": False,
            "train_selector": "run_5612",
            "test_selector": "run_5619",
            "subgraphs_masks_fpath": None,
            "no_validation": True,
        }


def external_candidate_specs() -> List[ExternalCandidateSpec]:
    return [
        ExternalCandidateSpec(
            candidate_id="E0_uncertainty_heuristic_external_top",
            family_id="uncertainty_heuristic",
            model_family="external_uncertainty_heuristic",
            selected_config="uncertainty_heuristic.json",
            graph_aggregation="weighted_mean",
        ),
        ExternalCandidateSpec(
            candidate_id="E1_subgraph_attention_external_top",
            family_id="subgraph_attention",
            model_family="external_subgraph_attention",
            selected_config="subgraph_attention.json",
            graph_aggregation="mean",
        ),
        ExternalCandidateSpec(
            candidate_id="E2_dispersion_shrinkage_external_top",
            family_id="dispersion_shrinkage",
            model_family="external_dispersion_shrinkage",
            selected_config="dispersion_shrinkage.json",
            graph_aggregation="dispersion_shrinkage",
        ),
    ]


def candidate_ids() -> Sequence[str]:
    return tuple(spec.candidate_id for spec in external_candidate_specs())
