# Faithful Nature Figure Regeneration Status

## Packet

Current faithful figure packet:

`/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260521_001`

Repo-side manifests:

- Layout specification: `docs/external_top_models_repro/manifests/faithful_figure_layout_spec_20260521.csv`
- Figure packet manifest: `docs/external_top_models_repro/manifests/faithful_nature_figure_manifest_20260521.csv`
- Strict QA output: `docs/external_top_models_repro/manifests/faithful_nature_figure_qa_20260521.csv`
- Sparse CCA status: `docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_status_20260521.csv`

## What Changed

- Added a faithful figure inventory over the 21 manuscript `\includegraphics`
  paths in `/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex`.
- Added a faithful figure assembler that writes every manuscript figure path as
  PNG/PDF with per-figure source-data CSVs and checksums.
- Added strict QA that fails when a figure is blocked or still only partially
  faithful to the original layout.
- Added sparse CCA marker-prioritization command surfaces for combined CCA,
  Local Moran's I, and sCCA-marker subset performance.

## Ready In The Faithful Packet

- Main Fig. 1: promoted model overview/performance with refreshed CosMx CV and
  batch-holdout metrics.
- Main Fig. 3: model-faithful CPS/IDWS tissue-prioritization layout.
- Main Fig. 4: model-faithful TCN main figure.
- Main Fig. 6: IMC/CODEX performance, CPS/tissue, and sensitivity summary.
- Supplementary tissue/embedding figures for CosMx, IMC, and CODEX.
- Supplementary T-cell-style association panel.
- Supplementary PCA/mislabeling panel.

## Still Blocking Strict Figure QA

Strict QA intentionally fails for these items:

- `fig.5.marker_prioritization`: resolved in the 2026-05-27 faithful sparse
  CCA export after combined sparse CCA marker programs, Local Moran's I source
  tables, and same-split marker-subset ROC completed.
- `sfig.7.marker_programs`: resolved in the same 2026-05-27 faithful sparse CCA
  export.
- `sfig.9.cosmx_qc`: no regenerated CosMx QC panel is currently mapped.
- `graph_predictions.validation`: retained only as a non-final validation
  diagnostic.
- `sfig.10` through `sfig.14`: regenerated TCN source artifacts exist, but the
  exact original-style supplemental heatmap/montage assembly is still marked
  partially faithful.

## Commands Run

```bash
make inventory-writeup-figures
python -m py_compile scripts/inventory_writeup_figures.py scripts/assemble_faithful_figures.py scripts/validate_faithful_figures.py scripts/run_sparse_cca_marker_prioritization.py
make assemble-faithful-main-figures DRY_RUN=1 FAITHFUL_FIGURE_OUTPUT_ROOT=/tmp/sorbet_faithful_figures_test
make run-sparse-cca-combined
python scripts/assemble_faithful_figures.py --figure-set all --output-root /tmp/sorbet_faithful_figures_test2 --layout-spec docs/external_top_models_repro/manifests/faithful_figure_layout_spec_20260521.csv --repo-manifest /tmp/sorbet_faithful_manifest2.csv
python scripts/validate_faithful_figures.py --manifest /tmp/sorbet_faithful_manifest2.csv --output /tmp/sorbet_faithful_qa2_strict.csv
python scripts/validate_faithful_figures.py --manifest /tmp/sorbet_faithful_manifest2.csv --output /tmp/sorbet_faithful_qa2_permissive.csv --allow-blocked --allow-partial
make assemble-faithful-main-figures FAITHFUL_FIGURE_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260521_001
make assemble-faithful-supplement-figures FAITHFUL_FIGURE_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260521_001
make qa-faithful-figures
python scripts/validate_faithful_figures.py --manifest docs/external_top_models_repro/manifests/faithful_nature_figure_manifest_20260521.csv --output /tmp/faithful_nature_figure_qa_permissive.csv --allow-blocked --allow-partial
make summarize-sparse-cca-marker-programs
make assemble-marker-prioritization-figure DRY_RUN=1 FAITHFUL_FIGURE_OUTPUT_ROOT=/tmp/sorbet_fig5_dryrun
make run-sparse-cca-local-moran
make run-scca-marker-subset-performance
```

Expected failures:

- `make qa-faithful-figures` fails until the blockers listed above are resolved.
- `make summarize-sparse-cca-marker-programs` reports missing sparse CCA marker
  outputs until the combined marker-prioritization pipeline is executed.
