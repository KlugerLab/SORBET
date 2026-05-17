# IMC/CODEX T-cell-Style Biology Pass

Generated: 2026-05-17 UTC

## Goal

Run the T-cell/MHC-style CPS association workflow on IMC and CODEX using the
current regenerated graphs and model-faithful CPS scores. This extends the CosMx
T-cell/MHC recovery pass as a dataset-specific association screen, not as a
shared causal activation assay.

## Inputs

| Dataset | Graphs | CPS scores | Cell annotations |
|---|---|---|---|
| IMC | `/banach1/shay/submission_ready_20260428/regenerated/IMC/graphs` | `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_by_dataset_20260516_001/imc/attribution_weighted_idws_scores.npz` | `data/IMC/373Cohort1_IMCPanel1_all_data-AllCutpoints.txt` |
| CODEX | `/banach1/shay/submission_ready_20260428/regenerated/CODEX/graphs` | `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_by_dataset_20260516_001/codex/attribution_weighted_idws_scores.npz` | `/banach1/joe/projects/SORBET/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` |

CODEX uses `ClusterName` as the per-cell annotation. The `neighborhood name`
and `neighborhood number final` columns are retained as tissue-neighborhood
context metadata, not treated as cell-type labels.

## Command Surface

```bash
make run-tcell-style-biology-smoke
make run-tcell-style-biology
make assemble-tcell-panel
```

The run targets are non-overwriting by default and support:

```bash
DRY_RUN=1
ALLOW_EXISTING=1
TCELL_STYLE_OUTPUT_ROOT=/path/to/new/root
TCELL_STYLE_PANEL_ROOT=/path/to/new/panel/root
```

## Statistical Contract

- score: model-faithful attribution-weighted CPS/IDWS, averaged per physical
  cell
- neighborhood: 3 graph hops around each scored T cell
- test: two-sided Mann-Whitney U
- effect size: Cliff's delta
- uncertainty: bootstrap median-difference CI
- multiple testing: Benjamini-Yekutieli across all tested
  T-cell/APC/marker/label comparisons within each dataset
- IMC exposure definition: graph-wise marker-high call using the 75th percentile
  of the marker in that graph
- CODEX exposure definition: marker expression `> 0`

The IMC quantile threshold is required because a zero/nonzero threshold made all
available APC/tumor neighbors marker-positive for the selected marker panel,
leaving no valid exposed/unexposed contrasts.

## Outputs

| Output | Path |
|---|---|
| Full IMC/CODEX output root | `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_style_biology_imc_codex_20260517_002` |
| Combined panel root | `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002` |
| Repo summary | `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv` |
| Repo test table | `docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_tests_20260517.csv` |
| Repo artifact manifest | `docs/external_top_models_repro/manifests/tcell_style_biology_imc_codex_artifacts_20260517.csv` |
| Panel manifest | `docs/external_top_models_repro/manifests/tcell_style_biology_panel_artifacts_20260517.csv` |

Panel artifacts:

- `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png`
- `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.svg`

## Result Summary

| Dataset | Graphs | Scored annotated cells | T-cell centers | Event rows | Tested comparisons | BY-significant q <= 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| IMC | 29 | 16,365 | 1,524 | 13,426 | 53 | 1 |
| CODEX | 35 | 254,599 | 38,032 | 852,320 | 127 | 19 |

Top corrected associations:

| Dataset | Label | T-cell group | Neighbor group | Marker | Median CPS shift | Cliff's delta | BY q |
|---|---:|---|---|---|---:|---:|---:|
| CODEX | 1 | CD8_all | B_cell | HLA-DR | 0.027473 | 0.343178 | 5.77e-18 |
| CODEX | 1 | CD4_all | B_cell | HLA-DR | 0.016792 | 0.232274 | 1.06e-11 |
| CODEX | 1 | CD8_all | Vasculature | PD-L1 | 0.019125 | 0.271732 | 2.21e-07 |
| CODEX | 1 | CD8_all | B_cell | ICOS | 0.049337 | 0.519848 | 1.63e-06 |
| IMC | 1 | CD8_all | CK_tumor | VISTA | -0.230203 | -0.247886 | 0.035857 |

## Manuscript Language

Use cautious language:

> T-cell CPS scores were associated with nearby antigen-presentation or
> immune-regulatory marker expression in dataset-specific cell compartments.
> These analyses provide marker-proximity hypotheses about model-prioritized
> tissue regions and should not be interpreted as direct measurements of T-cell
> activation or TCR engagement.

Do not claim:

- a causal T-cell activation mechanism
- a single shared T-cell biology assay across CosMx, IMC, and CODEX
- that CODEX `neighborhood name` is a cell-type label
- that IMC is fully annotated beyond the typed CK/CD68/CD4/CD8 subset supplied
  in the cutpoint file

## Validation Commands Run

```bash
python -m py_compile scripts/run_tcell_style_biology.py scripts/assemble_tcell_biology_panel.py
make -n run-tcell-style-biology-smoke
make -n run-tcell-style-biology
make -n assemble-tcell-panel
make run-tcell-style-biology-smoke
make run-tcell-style-biology
make assemble-tcell-panel
```

