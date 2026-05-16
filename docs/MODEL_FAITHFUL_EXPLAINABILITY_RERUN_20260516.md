# Model-Faithful Explainability Rerun 2026-05-16

## Purpose

The promoted `uncertainty_heuristic_final` model uses `set2set` pooling, so the
old SE-anchor IDWS/CPS plots are not aligned to the classifier architecture.
This rerun replaces those IDWS-dependent artifacts with model-faithful CNE
attributions and attribution-weighted CNE anchors.

## Commands

Smoke:

```bash
make run-model-faithful-explainability-smoke EXECUTE=1
```

Full all-dataset IDWS/tissue rerun:

```bash
make run-model-faithful-explainability EXECUTE=1
```

CosMx TCN rerun against the same regenerated CPS scores:

```bash
make run-tcn-analysis-model-faithful \
  TCN_MODEL_FAITHFUL_CPS_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_by_dataset_20260516_001/cosmx \
  TCN_MODEL_FAITHFUL_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001 \
  EXPLAINABILITY_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001
```

Figure input packet refresh:

```bash
make generate-paper-figures \
  FIGURE_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001
```

The final figure-packet refresh was rerun with `--allow-existing` after the
CosMx PCA/mislabeling panels were regenerated.

## Outputs

| Artifact | Path |
|---|---|
| All-dataset model-faithful CPS summary | `docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv` |
| All-dataset model-faithful explainability manifest | `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv` |
| CosMx model-faithful TCN summary from all-dataset CPS root | `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv` |
| CosMx model-faithful TCN artifact manifest from all-dataset CPS root | `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_by_dataset_artifacts_20260516.csv` |
| Refreshed figure packet manifest | `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv` |

Large staged roots:

- `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_by_dataset_20260516_001`
- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`
- `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001`
- `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`

## CPS/IDWS Results

| Dataset | Subgraphs | Cell rows | CPS AUROC vs graph label | CPS PR-AUC vs graph label | CPS >= 0.5 | CPS <= -0.5 | Per-graph plots |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx | 430 | 158,777 | 0.9835202479 | 0.9791095403 | 60,937 | 91,009 | 47/47 |
| IMC | 378 | 52,286 | 0.8419617858 | 0.7970147354 | 20,955 | 18,545 | 29/29 |
| CODEX | 1,255 | 512,614 | 0.9813206775 | 0.9729010012 | 225,420 | 251,748 | 35/35 |

## CosMx TCN Result

The CosMx TCN rerun used the newly regenerated all-dataset CPS score file:

- IDWS-significant TCN combinations: `6`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `1,620`
- original-label signature rows: `2,000`
- performance panel count: `6`

This supersedes the earlier single-dataset TCN root for manuscript figure
assembly because it is tied to the same all-dataset model-faithful IDWS packet.
The earlier single-dataset model-faithful TCN run remains a reproducibility
cross-check and produced 7 IDWS-significant combinations.

## CCA And TCN Scope

Sparse CCA does not consume IDWS/CPS scores; it uses CNE embeddings and matched
marker features. Because this IDWS architecture correction did not change the
CNE embeddings, the existing full sparse-CCA CV results remain the current
paper-safe CCA evidence. Combined marker-program fits remain blocked by the
dense multi-hour implementation and should not be claimed as regenerated.

TCN is paper-safe for CosMx only in the current packet because CosMx has named
h5ad cell-type annotations. IMC and CODEX only have old numeric cluster pickles
under `/banach1/joe/projects/SORBET/baselines/{IMC,CODEX}/cell_types.p`; those
can support exploratory cluster-neighborhood checks, but not named biological
TCN claims without a cell-type mapping or explicit manuscript decision.

## Validation

- `python -m py_compile scripts/3_1_plot_idws_embeddings.py scripts/run_model_faithful_explainability.py scripts/run_model_faithful_cps_attribution.py scripts/assemble_promoted_figure_packet.py`
- `make run-model-faithful-explainability-smoke EXECUTE=1`
- `make run-model-faithful-explainability EXECUTE=1`, then resumed with `RESUME=1` after fixing single-p plotting
- `make summarize-tcn-analysis-model-faithful ...`
- Figure packet manifest status: `132/132` generated, `0` missing
