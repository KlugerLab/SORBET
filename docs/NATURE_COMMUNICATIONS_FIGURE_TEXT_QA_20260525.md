# Nature Communications Figure And Text QA - 2026-05-25

## Source Guidance

Official Nature figure guidance checked on 2026-05-25:

- Main figures should use editable vector formats where possible, preferably PDF/EPS/AI; text, scale bars, and labels should remain editable.
- Printed figure widths are 89 mm or 183 mm, with maximum height approximately 170 mm.
- Figure text should use a standard sans-serif font, remain legible, and generally stay between 5 pt and 7 pt; panel labels should be bold lower-case letters.
- Graphs should include axes/ticks/units where relevant and use accessible color palettes.
- Nature Communications asks for source data for each figure/table containing relevant data.

References:

- https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
- https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/
- https://www.nature.com/ncomms/submit/how-to-submit

## Committee Review

Three read-only sub-agent reviews were run:

- Visual faithfulness review against `/home/shay/SORBET_writeup_rev/Wrteup/images/`.
- Manuscript/reviewer-response consistency review.
- Figure QA/policy review.

Consensus:

- The figure packet must show one promoted SORBET model, `uncertainty_heuristic_final`, not multiple SORBET architecture variants.
- Baseline visual comparisons should be restricted to same-split, frozen baselines.
- Figure 5 and sparse CCA marker-program supplements were unblocked on 2026-05-27 after full sparse CCA, Local Moran's I source tables, and same-split marker-subset ROC completed; their claims remain constrained because the top-30 selected markers did not outperform all remaining markers.
- Existing QA needed a scientific policy layer, not only file-existence checks.

## Changes Implemented

- Updated `scripts/assemble_promoted_figure_packet.py` so manuscript-facing performance packets no longer generate or display a top-SORBET-model comparison panel.
- Updated `scripts/assemble_faithful_figures.py`:
  - figure packet root can now be supplied explicitly;
  - main performance figures show promoted SORBET versus suitable same-split baselines;
  - Fig. 6 no longer displays SORBET architecture/sensitivity variants in the paper-facing panel;
  - font settings prefer Arial/Helvetica with DejaVu fallback and keep PDF font type 42.
- Added `scripts/validate_figure_policy.py` to fail if final figure packets contain blocked/partial figures, disallowed SORBET variants, incomplete baseline summaries, hash drift, or unsupported final text claims.
- Added `scripts/sync_writeup_figures.py` to copy only ready/faithful regenerated figures into the writeup image directory.
- Fixed `scripts/inventory_writeup_figures.py` and `scripts/validate_writeup_figure_paths.py` so commented-out `\includegraphics` lines are ignored.
- Updated `/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex` and `/home/shay/SORBET_writeup_rev/reviews/nature_communications/round_1/reviews.tex` to use cautious, single-model, fixed-mask, model-faithful CPS language.

## Generated Outputs

Promoted figure packet:

- `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260525T_policyclean_001`

Faithful/Nature-sized figure packet:

- `/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260525_policyclean_001`

Synced into writeup images:

- 11 ready/faithful figures were copied into `/home/shay/SORBET_writeup_rev/Wrteup/images/`.
- 9 figures were intentionally not synced because they are blocked or only partially faithful.

## Current QA Results

Passed:

- `python -m py_compile` for changed scripts.
- `make generate-paper-figures`.
- `make assemble-faithful-main-figures`.
- `make assemble-faithful-supplement-figures`.
- `make validate-writeup-figure-paths`.

Failed as intended:

- `make qa-faithful-figures`.
- `make validate-figure-policy`.

Remaining failures:

- `fig.5.marker_prioritization`: resolved in the 2026-05-27 faithful sparse CCA export; source data are complete and QA passes, but manuscript text must frame the marker-subset ROC as a stress test.
- `sfig.7.marker_programs`: resolved in the 2026-05-27 faithful sparse CCA export.
- `sfig.9.cosmx_qc`: no regenerated CosMx QC renderer/source mapping yet.
- `graph_predictions.validation`: partial; needs a dedicated non-final diagnostic renderer or removal.
- `sfig.10`, `sfig.11`, `sfig.12a`, `sfig.12b`, `sfig.14`: TCN source artifacts exist, but current assembly is still marked only partially faithful to the original layout.

## Scientific Policy

Paper-facing figures should use:

- `uncertainty_heuristic_final` as the only SORBET model.
- Same-split baselines only:
  - CosMx: Augur-SC, CITRUS-SC, SPACE-GM.
  - IMC: Augur-SC, CITRUS-SC, SPACE-GM.
  - CODEX: Augur-SC, SPACE-GM.
- No final figure/table should report the 0.8223 validation/rescore value.
- Variant or sensitivity results remain reviewer/audit material unless the full same-split protocol is complete and explicitly promoted.

## Next Blockers

1. Let CODEX sparse CCA hop 2 and hop 3 finish, then merge sparse CCA summaries.
2. Run sparse CCA marker-program summarization, Local Moran's I, and marker-subset ROC.
3. Reassemble and QA Fig. 5 and `sfig.7`.
4. Build a regenerated CosMx QC supplement renderer.
5. Convert the TCN SVG/CSV artifacts into faithful multi-panel supplement montages rather than placeholder source-count panels.
6. Decide whether to retain or remove `graph_predictions.validation` as a non-final diagnostic.
