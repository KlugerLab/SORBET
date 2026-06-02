# Nature-Ready Figure Packet 2026-05-21

## Output Root

The current Nature-sized figure packet is:

`/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_20260521_005`

A newer manuscript-faithful packet was added on 2026-05-21:

`/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_faithful_20260521_001`

The faithful packet writes all 21 manuscript `\includegraphics` paths as
PNG/PDF/source-data outputs and is now the preferred packet for
manuscript-facing review. Strict QA still fails until Fig. 5 sparse CCA marker
prioritization, CosMx QC, and the remaining partial supplemental TCN montages
are resolved.

This packet was assembled from regenerated promoted-model metrics, model-faithful
CPS/IDWS outputs, TCN tables, T-cell-style association panels, and source
figure inputs. The old writeup images in
`/home/shay/SORBET_writeup_rev/Wrteup/images/` were treated as layout
references only.

## Command Surface

```bash
make assemble-nature-figures \
  NATURE_FIGURE_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_20260521_005

make qa-nature-figures
```

The assembly command writes PNG/PDF figure files and per-figure source data. The
QA command verifies PNG/PDF/source-data presence and 183 mm, 300 dpi equivalent
canvas width.

## Generated Figures

| Figure | PNG/PDF | Status | Notes |
|---|---|---|---|
| `fig.1.overview_perf` | `images/fig.1.overview_perf.{png,pdf}` | Ready | Promoted `uncertainty_heuristic_final`, CosMx 10 x 5 CV, sequencing-run holdout, and promotion rationale. |
| `fig.3.tissue_prioritization` | `images/fig.3.tissue_prioritization.{png,pdf}` | Ready | Model-faithful CPS/IDWS p=3 embedding and tissue-region panels. |
| `fig.4.tcn_analysis` | `images/fig.4.tcn_analysis.{png,pdf}` | Ready | Model-faithful TCN yield, marker effects, and selected marker signature. |
| `fig.5.marker_prioritization` | `images/fig.5.marker_prioritization.{png,pdf}` | Blocked | Rendered only as sparse-CCA QC. Combined marker-program fits are not paper-safe yet. |
| `fig.6.additional_datasets` | `images/fig.6.additional_datasets.{png,pdf}` | Ready | IMC/CODEX promoted and baseline summaries plus the completed full 10 x 5 reviewer sensitivity/ablation sweep. |
| `sfig.1.model_calibration` | `images/sfig.1.model_calibration.{png,pdf}` | Ready | Brier and ECE from operating-point metrics. |
| `sfig.8.tcell_analysis` | `images/sfig.8.tcell_analysis.{png,pdf}` | Ready | Association-only T-cell/MHC-style biology panel. |
| `sfig.9.pca_center` | `images/sfig.9.pca_center.{png,pdf}` | Ready | CosMx PCA/mislabeling figure inputs from model-faithful CPS packet. |

## Manifests

- Figure manifest:
  `docs/external_top_models_repro/manifests/nature_ready_figure_manifest_20260521.csv`
- QA manifest:
  `docs/external_top_models_repro/manifests/nature_ready_figure_qa_20260521.csv`

QA result:

- 8 figures validated.
- 7 figures passed technical QA.
- 1 figure, `fig.5.marker_prioritization`, is intentionally marked
  `science_status_blocked`.

## Remaining Figure Gaps

Before replacing the images in the writeup, the following manuscript-facing
decisions remain:

1. Decide whether Fig. 5 stays in the paper. It should not be used for a
   marker-program claim until the sparse CCA combined fits are completed or the
   text is narrowed to cross-validation/QC only.
2. Update manuscript captions to match model-faithful CPS/IDWS language,
   fixed-mask final evaluation, and association-only T-cell wording.
3. Copy or symlink the approved final figure files into
   `/home/shay/SORBET_writeup_rev/Wrteup/images/` only after the above science
   decisions are made.
