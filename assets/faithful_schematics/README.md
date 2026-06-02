# Faithful schematic assets

Reused, publication-quality mechanism illustrations cropped from the original
manuscript figures and composited as panel art by
`scripts/assemble_faithful_figures.py` (Fig. 1, 3, 4, 5).

## Provenance

Each PNG is a fixed fractional crop of an original manuscript figure from
**SORBET_writeup commit `a9c58c8`** (`Wrteup/images/`), vendored here under
`assets/manuscript_source_figures/`. The exact crop boxes (and the `fig3_g`
panel-letter white-out) are encoded in `scripts/extract_faithful_schematics.py`.

| Asset | Source figure | Region |
|---|---|---|
| `fig1_a_workflow.png` | fig.1.overview_perf | full-width workflow band |
| `fig1_b_subgraph.png` | fig.1.overview_perf | subgraph extraction |
| `fig1_c_architecture.png` | fig.1.overview_perf | model architecture |
| `fig3_a_idws.png` | fig.3.tissue_prioritization | IDWS/CPS scoring mechanism |
| `fig3_g_tcell.png` | fig.3.tissue_prioritization | T-cell/MHC proximity test (baked "g" removed) |
| `fig4_a_tcn.png` | fig.4.tcn_analysis | TCN definition |
| `fig4_b_cascade.png` | fig.4.tcn_analysis | analysis cascade |
| `fig5_a_scca.png` | fig.5.marker_prioritization | sparse-CCA marker program schematic |

## Regenerate

```bash
make extract-faithful-schematics          # preview (non-destructive)
make extract-faithful-schematics FORCE=1  # overwrite these committed crops
```

These crops are the **canonical, review-approved** assets. Regenerate only if the
source manuscript figures change; trim margins can shift by a few pixels with
source resolution.
