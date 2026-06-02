# Manuscript source figures

Full-resolution original manuscript figures, vendored so the reused schematic
crops in `assets/faithful_schematics/` can be regenerated from a clean clone.

**Provenance:** SORBET_writeup commit `a9c58c8`, `Wrteup/images/`. These are the
curated, review-approved figures from the original manuscript; only the four
figures that contribute schematic panel art are vendored here.

| File | Used by |
|---|---|
| `fig.1.overview_perf.png` | `fig1_a_workflow`, `fig1_b_subgraph`, `fig1_c_architecture` |
| `fig.3.tissue_prioritization.png` | `fig3_a_idws`, `fig3_g_tcell` |
| `fig.4.tcn_analysis.png` | `fig4_a_tcn`, `fig4_b_cascade` |
| `fig.5.marker_prioritization.png` | `fig5_a_scca` |

Consumed only by `scripts/extract_faithful_schematics.py`.
