# IDWS p Selection and TCN Sensitivity 2026-05-13

## Purpose

The IDWS exponent `p` controls how local the inverse-distance weighting is:

- lower `p` values produce smoother, more global scores
- higher `p` values produce more local and more extreme scores

To avoid tuning downstream biology, `p` was selected before examining TCN marker
significance using an upstream anchor-label task.

## Selection Policy

Selection inputs:

- cell embeddings: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/cell_embeddings.npz`
- subgraph embeddings: `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/sg_embeddings.npz`
- p grid: `0.5, 1, 2, 3, 4, 5, 10`
- distance: Euclidean
- PCA dimensions: 10

Selection rule:

1. For each subgraph anchor, predict its held-out label from all other subgraph
   anchors by inverse-distance weighting.
   Anchors from the same graph/FOV are excluded from that prediction so the task
   is not solved by neighboring anchors from the same labeled tissue graph.
2. Pick the `p` with highest leave-one-anchor-out AUROC.
3. If candidate AUROCs are tied within `0.005`, pick the candidate closest to
   the historical/default `p=2`.

This policy does not use TCN significance, marker programs, or manuscript figure
quality to choose `p`.

## Selection Result

All candidate p values achieved anchor AUROC and PR-AUC of `1.0`. Because the
anchor-level task did not distinguish among candidates, the predeclared tie rule
selected:

**Selected IDWS p: `2`**

Recorded outputs:

- `docs/external_top_models_repro/metrics/idws_p_selection_metrics_20260513.csv`
- `docs/external_top_models_repro/metrics/idws_p_cell_distribution_20260513.csv`
- `docs/external_top_models_repro/manifests/idws_p_selection_summary_20260513.json`
- staged run root: `/banach1/shay/submission_ready_20260428/downstream_runs/idws_p_selection_20260513_002`

## Cell-Score Sensitivity

Changing `p` materially changes the number of positive IDWS-scored cells at the
sign threshold:

| p | positive cells | score min | score max |
|---|---:|---:|---:|
| 0.5 | 0 | -0.3534757706 | -0.0740434113 |
| 1 | 0 | -0.5389517538 | -0.0125558329 |
| 2 | 244 | -0.7886465045 | 0.1105118047 |
| 3 | 6,925 | -0.9106051418 | 0.2306346268 |
| 4 | 24,780 | -0.9634700527 | 0.3449466444 |
| 5 | 39,605 | -0.9852468048 | 0.4506968434 |
| 10 | 62,103 | -0.9998365052 | 0.8104264011 |

Higher `p` values would make downstream IDWS/TCN analyses less sparse, but using
that fact to choose `p` would be downstream outcome tuning. The submission-safe
primary analysis therefore keeps the selected `p=2`.

## Selected-p TCN Rerun

The selected-p TCN run was regenerated with explicit p metadata:

- run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_p2_selected_20260513_001`
- selected p: `2`
- IDWS threshold: `0.0`
- marker data key: `non_normalized`

Summary:

- IDWS-significant TCN combinations at BY `q < 0.05`: `0`
- original-label significant TCN combinations at BY `q < 0.05`: `8`
- IDWS signature rows: `0`
- original-label signature rows: `2000`
- generated performance panels: `4`
- chosen-score positive cells: `244`
- chosen-score negative cells: `158533`

Recorded outputs:

- `docs/external_top_models_repro/metrics/tcn_promoted_summary_20260513.csv`
- `docs/external_top_models_repro/manifests/tcn_promoted_artifacts_20260513.csv`

## Paper-Safe Interpretation

Safe:

- `p=2` was selected by an upstream anchor-label rule, not by downstream TCN
  marker significance.
- The selected-p promoted-IDWS TCN result remains empty for BY-significant TCN
  combinations.
- Higher p values make cell scores more extreme and can be reported as
  sensitivity context, but they should not replace the primary p unless a new
  predeclared selection rule is adopted before downstream analysis.

Not safe:

- Do not claim that p was optimized for TCN marker discovery.
- Do not select `p=5` or `p=10` solely because they produce more positive IDWS
  cells or more favorable downstream panels.
- Do not present original-label TCN marker tables as promoted-IDWS discoveries.

## 2026-05-14 Architecture Correction

The 2026-05-13 p-selection result used saved model SE embeddings as IDWS anchors.
That is not geometrically consistent with the manuscript assumption for the
promoted model family, because the selected `uncertainty_heuristic_final` model
uses `set2set` pooling rather than max-pooling. Set2set SEs are learned graph
readout vectors, not guaranteed same-space CNE anchors.

The intermediate correction was therefore not to tune `p` upward for downstream
TCN success. Instead, CPS/IDWS used CNE-space max-pooled anchors with the
manuscript `p=3` convention:

- anchor mode: `cne_max`
- p: `3`
- IDWS threshold: `0.5`
- run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001`

Result:

- IDWS-significant TCN combinations at BY `q < 0.05`: `7`
- original-label significant TCN combinations at BY `q < 0.05`: `8`
- IDWS signature rows: `1,800`
- generated figure/table artifacts: `102`
- CPS score AUROC versus original graph label: `0.9733112470`
- CPS score PR-AUC versus original graph label: `0.9469032103`

Recorded outputs:

- `docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`
- `docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv`
- `docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv`

Paper-safe interpretation after this correction:

- `p=3` should be described as the manuscript/default CPS exponent, not as a
  downstream-optimized parameter.
- The key methodological change is the anchor space, not the IDWS equation.
- Saved set2set SEs should not be described as same-space CPS anchors.
- The CNE-max run is now a sensitivity/sanity-check result rather than the
  primary set2set explainability claim.

## 2026-05-16 Model-Faithful Primary CPS

The primary submission path now keeps the same `p=3` convention but replaces the
CNE-max surrogate with model-faithful attribution-weighted anchors. The
attribution script computes Integrated Gradients at the CNE level through the
trained set2set readout/head and uses label-supporting attribution weights to
build one CNE-space anchor per labeled subgraph.

Primary run roots:

- CPS attribution:
  `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001`
- TCN:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001`

Result:

- IDWS p: `3`
- IDWS-significant TCN combinations at BY `q < 0.05`: `7`
- original-label significant TCN combinations at BY `q < 0.05`: `8`
- IDWS signature rows: `1,800`
- generated figure/table artifacts: `102`
- CPS score AUROC versus original graph label: `0.9835202479`
- CPS score PR-AUC versus original graph label: `0.9791095403`
- targeted occlusion validates faithfulness: top-attribution CNE removal
  produced larger class-logit drops than random or low-attribution removal at
  both 5% and 10% occlusion.

Recorded outputs:

- `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv`

Updated paper-safe interpretation:

- `p=3` remains the manuscript/default CPS exponent and was not selected by
  downstream marker discovery.
- The model-faithful attribution route should be the primary explainability
  result for the promoted set2set model.
- CNE-max should be reported only as a sensitivity/sanity check if included.
