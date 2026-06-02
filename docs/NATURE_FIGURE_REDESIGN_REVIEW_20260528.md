# Nature Figure Redesign Review 2026-05-28

## Scope

This pass responds to the manuscript-facing figure clarity issue, with Figure 3
treated as the first full redesign because it carries the core CPS/tissue
prioritization claim.

## Figure 3 Pressure Test

Original figure intent:

- show how CPS maps model-attributed cell niche embeddings to tissue regions;
- show that CPS is not just a tissue label restatement;
- show representative tissues with both clean and mixed phenotype-associated
  regions;
- connect CPS to cautious immune-neighborhood association analysis.

Problems in the previous regenerated panel:

- all-tissue grids were too dense for a main figure;
- the most important mixed tissue examples were visually buried;
- the set2set model-faithful CPS change was described textually but not shown
  clearly in the figure;
- T-cell panels were miniaturized into an unreadable montage.

Implemented redesign:

- replaced all-sample tissue grids with four selected, documented tissue
  examples:
  - `run_5612_fov_23`: responder, uniform positive CPS;
  - `run_5619_fov_1`: responder, mixed CPS regions;
  - `run_5612_fov_9`: non-responder with responder-like CPS islands;
  - `run_5619_fov_4`: non-responder, uniform negative CPS.
- paired each CPS map with the corresponding raw IF composite image;
- redrew the CPS schematic around set2set attribution back to CNEs;
- rendered the CNE UMAP directly from current model-faithful CPS coordinates
  and scores rather than embedding an inherited raster;
- kept one compact CD8/MHC-I heatmap in the main figure and moved the full
  CD4/CD8, cross-dataset T-cell association packet to the supplement;
- updated the manuscript caption to match the redesigned panels and to use
  cautious association language.

## Outputs

Current regenerated main-figure root:

`/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260528_fig3redesign_001/`

Current manuscript-synced image:

`/home/shay/SORBET_writeup_rev/Wrteup/images/fig.3.tissue_prioritization.png`

Source data:

`/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260528_fig3redesign_001/source_data/fig_3_tissue_prioritization_source_data.csv`

## Validation

- `python -m py_compile scripts/assemble_faithful_figures.py`: passed.
- `python scripts/validate_faithful_figures.py ...`: passed, 0 failures.
- `python scripts/validate_figure_policy.py ... --require-final`: passed.
- `python scripts/validate_writeup_figure_paths.py ...`: passed, 20/20
  manuscript image paths exist.
- manuscript/review grep found no unresolved placeholder, stale shared-space
  IDWS wording, or final-metric `0.8223` use.

## Remaining Figure Work

Figure 3 is now the strongest current main figure. Figures 1, 4, 5, and 6 were
regenerated into the current packet and synced to the manuscript, but they have
not yet received the same hand-designed, panel-by-panel visual redesign. Before
submission, each should be reviewed against its caption and original figure
intent, with the same standard applied:

- remove alternate SORBET variants from manuscript-facing panels;
- preserve only the promoted uncertainty-heuristic model and suitable baselines;
- prioritize a small number of readable biological examples over dense montages;
- keep source-data CSVs and checksum manifests for every final panel.
