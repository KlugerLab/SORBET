# Sparse CCA Marker Prioritization Status 2026-05-24

## Scope

This status covers the current Figure 5 regeneration path for the promoted
`uncertainty_heuristic_final` model. The target output root is:

`/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current`

## Implemented Command Surface

- `make run-sparse-cca-combined`
- `make summarize-sparse-cca-marker-programs`
- `make run-sparse-cca-local-moran`
- `make run-scca-marker-subset-performance`
- `make assemble-marker-prioritization-figure`
- `make qa-marker-prioritization`

The combined sparse CCA runner now supports:

- dataset and hop subsets for smoke testing;
- per-hop progress logging;
- per-hop summary writes;
- validated `RESUME=1` reuse of completed hop models;
- loud failure when a hop produces fewer than 5 components, NaNs, or empty
  marker weights.

## Runs

Completed smoke run:

- Root: `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_smoke_20260524c`
- Settings: `--max-cells 50 --max-iters 1`
- Result: CosMx, IMC, and CODEX marker-program tables were generated.
- Local Moran smoke: CosMx, 2 markers, 2 graphs, 5 permutations.

Important smoke finding:

- CosMx selected all 960 markers under the plan definition of selected marker
  as nonzero CCA weight norm.
- Therefore the selected-vs-excluded marker-subset ROC panel remains
  conditional on the full run producing a nonempty excluded-marker set.

Full-run stability test:

- Root: `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_lrtest_20260524`
- Dataset/hop: CosMx hop 0 only.
- Optimizer learning rate `0.01`: failed in the first full attempt with only
  2/5 components.
- Optimizer learning rate `0.001`: completed 5/5 components.
- Summary: 158,777 rows, 960 markers, 64 embedding dimensions, 2,818 nonzero
  marker weights across the five components.

Corrected full run:

- Container: `sorbet_sparse_cca_full_262k_20260524`
- Root: `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current`
- Settings: CV-selected sparse CCA lambdas, optimizer learning rate `0.001`,
  covariance-SVD initialization from a deterministic 10,000-row sample, full-row
  sparse CCA training, optimizer batch size `262144`, hops 0,1,2,3, C=5.
- Status at launch: validated CosMx hop 0 was copied into the canonical root;
  `RESUME=1` reused it and started CosMx hop 1.

Runtime pressure tests:

- `batch_size=4096` was too slow for CosMx hop 1 full-row training.
- `batch_size=131072` completed a one-epoch full-row hop-1 test in
  approximately 25-29 seconds per component.
- `batch_size=262144` completed a one-epoch full-row hop-1 test in
  approximately 23-25 seconds per component and was selected for the durable
  full run.

## Figure 5 Readiness Criteria

Figure 5 remains blocked until all of these exist and pass QA:

- `component_weights_long.csv`
- `marker_weight_norms.csv`
- `ranked_markers_cosmx.csv`
- `ranked_markers_imc.csv`
- `ranked_markers_codex.csv`
- `marker_program_heatmap_source.csv`
- `local_moran_summary.csv`
- `marker_subset_performance.csv`
- `sparse_cca_artifact_manifest.csv`

If the full run selects all CosMx markers, the marker-subset ROC panel cannot
be reported under the original nonzero-weight selected/excluded definition.
The manuscript-safe outcome is to keep that panel blocked or explicitly define
a new prespecified ranking-threshold sensitivity analysis.
