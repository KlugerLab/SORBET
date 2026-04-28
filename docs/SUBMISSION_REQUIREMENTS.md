# Submission Requirements

Generated: 2026-04-28 UTC

## Evidence Status

Primary requested writeup/review source:

- `https://github.com/jmcunnin/SORBET_writeup/commit/a9c58c81ad313c19823fb4b3453f4edfb972e817`

Access result in this environment:

- Public web access returned 404.
- `git ls-remote https://github.com/jmcunnin/SORBET_writeup.git a9c58c81ad313c19823fb4b3453f4edfb972e817` failed because credentials are required.
- The installed GitHub connector also returned 404 for `jmcunnin/SORBET_writeup` at that commit.

Therefore this file records the deliverables that can be inferred from local repo materials and the frozen external experiment, but the exact reviewer-response commitments and figure/table numbering remain blocked until that writeup commit is available locally or via credentials.

Local evidence used:

- `docs/EXTERNAL_TOP_MODELS_AUDIT_REPORT.md`
- `outputs/model_search_10x5_docker/EXTERNAL_REPRO_PROVENANCE_REPORT.md`
- `docs/external_top_models_repro/`
- `docs/canonical_revision_reference_2026-04-28/protocol_risks.md`
- `docs/canonical_revision_reference_2026-04-28/external_repro_fixed_mask_blocker.md`
- repository `README.md` and figure/reasoning scripts under `scripts/`

## Required Deliverables Checklist

| Deliverable | Status | Evidence / output |
|---|---|---|
| Freeze source-of-truth top-model experiment | Done | `docs/SOURCE_OF_TRUTH_MODEL_SEARCH_10X5_DOCKER.md` |
| Validate graph files, fixed mask, splits, configs, raw metrics, and final AUROCs | Done | `scripts/validate_submission_artifacts.py`, `make validate-submission-artifacts` |
| Preserve official final 10 x 5 held-out graph AUROCs | Done | `docs/external_top_models_repro/metrics/final_summary.csv` |
| Prevent validation/rescore AUROC from being reported as final | Done | `docs/LEAKAGE_AND_PROTOCOL_AUDIT.md` |
| Add non-overwriting reproducibility command surface | Done | `Makefile`, `scripts/submission_command_surface.py` |
| Inventory `outputs/` before deletion | Done | `docs/OUTPUTS_CLEANUP_PLAN.md` |
| Run batch holdout as separate robustness analysis | Done | `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv` |
| Document leakage/protocol risks | Done | `docs/LEAKAGE_AND_PROTOCOL_AUDIT.md` |
| Document figure/table deliverable status | Done | `docs/FIGURE_DELIVERABLES_STATUS.md` |
| Final submission audit | Done, with blockers | `docs/SUBMISSION_READY_AUDIT_REPORT.md` |
| Exact reviewer concerns and response commitments from writeup commit | Blocked | Writeup repo inaccessible from this environment |
| Exact paper figure/table numbering and captions from writeup commit | Blocked | Writeup repo inaccessible from this environment |
| End-to-end regeneration of all manuscript figures | Not complete | See `docs/FIGURE_DELIVERABLES_STATUS.md` |

## Claims Required For The Revision

Safe claims supported by the frozen source-of-truth experiment:

- The official final benchmark is the `10 repeats x 5 folds` held-out run in `outputs/model_search_10x5_docker`.
- Final top-model graph AUROCs are:
  - `subgraph_attention_final`: 0.8126666667
  - `uncertainty_heuristic_final`: 0.8116666667
  - `dispersion_shrinkage_final`: 0.77125
- The `0.8223` value is a validation/rescore number for model selection, not the final held-out benchmark.
- Final top-model runs used `data_split_no_val.json`, `--no_validation`, fixed selected configs, the fixed S100B mask, and no `--stochastic_anchors`.
- Exact copied split JSONs, not regenerated split JSONs, are required for reproduction.
- Batch holdout is a separate robustness result and does not replace the official 10 x 5 final metric.

Claims blocked until the writeup commit is available:

- Any exact wording of reviewer responses.
- Any statement that a specific reviewer-requested figure/table has been fully satisfied.
- Exact paper figure/table numbering, panel labels, and final captions.
- Any claim that all manuscript figures were regenerated end to end in this repo.

## Minimum Submission Gate

Before submission, the following must all be true:

- `make validate-submission-artifacts` passes on the target submission machine.
- `docs/FIGURE_DELIVERABLES_STATUS.md` has no blocker for every figure/table required by the actual writeup/review commit.
- The writeup commit is reviewed and this checklist is updated with exact reviewer commitments.
- The paper text reports only final held-out 10 x 5 metrics as final performance.
- Batch holdout is clearly labeled as a separate robustness analysis.
