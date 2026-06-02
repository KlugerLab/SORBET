# Downstream Analyses Pre-Text Status

Generated: 2026-05-11 UTC

This document records the last downstream-analysis pass before manuscript/response
text edits. The goal was to either run each remaining analysis from the promoted
artifact packet or formally block it with an exact reason.

Primary promoted model:

- `uncertainty_heuristic_final`

Promoted reasoning artifact root:

- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`

Model-faithful IDWS/tissue artifact root:

- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`

Latest promoted figure packet:

- `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001`
- Manifest: `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`

## Commands Run

Summary refresh:

```bash
make summarize-top-models
make summarize-promoted-other-datasets
make summarize-submission-baselines
```

Figure packet assembly:

```bash
make generate-paper-figures
```

Model-faithful IDWS/tissue rerun:

```bash
make run-model-faithful-explainability-smoke EXECUTE=1
make run-model-faithful-explainability EXECUTE=1
make run-model-faithful-explainability EXECUTE=1 RESUME=1
```

T-cell/MHC recovery pass:

```bash
python -m py_compile scripts/run_tcell_activation_recovery.py
make -n run-tcell-activation-recovery-smoke
make -n run-tcell-activation-recovery
make run-tcell-activation-recovery-smoke
make run-tcell-activation-recovery
```

IMC/CODEX T-cell-style association pass and combined panel:

```bash
python -m py_compile scripts/run_tcell_style_biology.py scripts/assemble_tcell_biology_panel.py
make -n run-tcell-style-biology-smoke
make -n run-tcell-style-biology
make -n assemble-tcell-panel
make run-tcell-style-biology-smoke
make run-tcell-style-biology
make assemble-tcell-panel
```

The full run was executed before the Make targets were tightened to require
`ALLOW_EXISTING=1` for an already-populated output root. Use
`ALLOW_EXISTING=1` for an intentional rerun into the same dated root.

Mislabeling/PCA run:

```bash
docker run --rm --user 6063:6063 \
  -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace \
  -v /banach1:/banach1 \
  -w /workspace \
  sorbet:latest \
  python scripts/3_3_sub_pca_mislabelling.py \
    /banach1/shay/CosMx_graphs \
    spanorm_to_range \
    /banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001/cosmx \
    -p 3.0 \
    --idw_scores_filename model_faithful_idw_scores.npz
```

Entry-point checks:

```bash
python -m py_compile \
  scripts/3_3_sub_pca_mislabelling.py \
  scripts/3_3_sub_tcell_analysis.py \
  scripts/5_1_fit_sparse_cca_cv.py \
  scripts/5_2_fit_sparse_cca_combined.py \
  scripts/4_tcn_analysis_combined_script.py

docker run --rm --user 6063:6063 -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace -v /banach1:/banach1 -w /workspace \
  sorbet:latest python scripts/3_3_sub_pca_mislabelling.py --help

docker run --rm --user 6063:6063 -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace -v /banach1:/banach1 -w /workspace \
  sorbet:latest python scripts/3_3_sub_tcell_analysis.py --help

docker run --rm --user 6063:6063 -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace -v /banach1:/banach1 -w /workspace \
  sorbet:latest python scripts/5_1_fit_sparse_cca_cv.py --help

docker run --rm --user 6063:6063 -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace -v /banach1:/banach1 -w /workspace \
  sorbet:latest python scripts/5_2_fit_sparse_cca_combined.py --help

docker run --rm --user 6063:6063 -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace -v /banach1:/banach1 -w /workspace \
  sorbet:latest python scripts/4_tcn_analysis_combined_script.py --help
```

## Status Matrix

| Analysis | Status before text edits | Evidence | Remaining action |
|---|---|---|---|
| Embeddings | Done | Promoted CosMx/IMC/CODEX CNE and SE embeddings regenerated under the promoted reasoning root | Assemble final multi-panel manuscript figures |
| IDWS/CPS plots | Done with model-faithful correction | Promoted CosMx/IMC/CODEX IDWS/CPS plots and per-graph tissue plots regenerated from Integrated-Gradients attribution-weighted CNE anchors and copied into the latest figure packet | Assemble final multi-panel manuscript figures |
| Cell/subgraph visualization | Done as figure inputs | Latest figure packet includes unchanged CNE/SE UMAPs plus regenerated model-faithful IDWS UMAPs, positive/negative IDWS subset plots, and per-graph tissue plots | Final layout/export only |
| Mislabeling/PCA | Done for CosMx promoted packet | Four CosMx PCA/mislabeling artifacts regenerated with model-faithful p=3 scores and copied into the latest figure packet | Final layout/export only |
| Sparse CCA | Regenerated/claim constrained | Full-data CV and combined fits completed for CosMx, IMC, and CODEX; IDWS correction does not change CCA inputs because CCA uses CNE embeddings and marker features; marker rankings now use the declared top-30 CosMx rank-thresholded selection rule; same-split marker-subset ROC and Local Moran source tables complete | Use the regenerated Fig. 5/Supplementary Fig. 7 packet and state that marker-subset ROC is a stress test, not evidence of reduced-panel superiority |
| TCN | Regenerated for CosMx; text update required | h5ad cell-typing inputs were found under `/banach1/shay/cosmx_cell_typing_notebook`; the current all-dataset-score model-faithful CPS/TCN run produced 6 promoted-IDWS combinations and 1,620 IDWS signature rows; IMC/CODEX only have numeric cluster pickles, not named TCN cell-type annotations | Assemble final Figure 4/supplement panels and update methods to describe model-faithful attribution-weighted CNE anchors for set2set classifier variants |
| T-cell analysis | Recovered for CosMx, IMC, and CODEX; manuscript wording drafted | CosMx recovery completed with current graphs, h5ad cell typing, and model-faithful CPS scores: 47 graphs, 16,296 T-cell centers, 174,430 event rows, 172 tested comparisons, and 15 BY-significant q <= 0.05 associations. IMC/CODEX association pass completed from regenerated graphs and dataset-specific annotation files: IMC 53 tested comparisons with 1 BY-significant association; CODEX 127 tested comparisons with 19 BY-significant associations. Combined panel assembled at `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002/tcell_style_biology_panel.png` | Final manuscript image placement/export only; describe as T-cell/MHC marker-proximity association, not causal activation |
| Reviewer ablations/sensitivity | Formally blocked except completed baseline and transfer summaries | Same-split Augur/CITRUS/Space-GM summaries are complete where supported; whole graph, permutation, marker/k/MS/sampling, aggregation, baseline batch holdout, CIs/effect sizes are not frozen | Decide which ablations are required for the response and run them with smoke-first wrappers |

## Generated Mislabeling/PCA Artifacts

| Artifact | Size bytes | SHA256 |
|---|---:|---|
| `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/plots/idws_nonmatched_center_cell_pca12_propensity.svg` | 28017715 | `9259f8d35b8194457bf840b1a9f93976a44cb7539f33f1e723b9fd81f6dc1b87` |
| `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/plots/idws_nonmatched_center_cell_pca12_propensity.png` | 455980 | `90b9dab8b76030ddd4ddfc30f879a2c6791acdeadf069c5dbb731efaa33010cc` |
| `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/plots/idws_nonmatched_center_cell_top_5_pca_biplot.svg` | 282582804 | `0ceecd829aa2eda9220d1b69bb0d2ba100d8b0760b02aaaa07f30b6babb3cc67` |
| `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/plots/idws_nonmatched_center_cell_top_5_pca_biplot.png` | 4404334 | `6ef1d4ca97b626299abde33b738341bc0ea718d44167716a2cebe65cc13303be` |

The latest figure packet includes these as:

- `explainability/cosmx/pca_mislabeling_propensity.png`
- `explainability/cosmx/pca_mislabeling_propensity.svg`
- `explainability/cosmx/pca_mislabeling_top5_biplot.png`
- `explainability/cosmx/pca_mislabeling_top5_biplot.svg`

## 2026-05-16 All-Dataset Model-Faithful IDWS/Tissue Rerun

The IDWS-dependent figure inputs were rerun for all three promoted datasets from
the current `uncertainty_heuristic_final` combined models:

| Dataset | Cell rows | Subgraphs | CPS AUROC vs graph label | CPS PR-AUC vs graph label | Per-graph tissue plots |
|---|---:|---:|---:|---:|---:|
| CosMx | 158,777 | 430 | 0.9835202479 | 0.9791095403 | 47/47 |
| IMC | 52,286 | 378 | 0.8419617858 | 0.7970147354 | 29/29 |
| CODEX | 512,614 | 1,255 | 0.9813206775 | 0.9729010012 | 35/35 |

Recorded outputs:

- `docs/MODEL_FAITHFUL_EXPLAINABILITY_RERUN_20260516.md`
- `docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_by_dataset_artifacts_20260516.csv`

The refreshed figure packet manifest has `132/132` generated sources and no
missing entries.

## 2026-05-16/17 T-cell/MHC Recovery Pass

The legacy `scripts/3_3_sub_tcell_analysis.py` path remains unsuitable as a
runtime path, but a new auditable recovery script completed one CosMx pass using
the current submission artifacts:

- Script: `scripts/run_tcell_activation_recovery.py`
- Run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_activation_model_faithful_cps_20260516_001`
- Summary: `docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv`
- Tests: `docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv`
- Manifest: `docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv`
- Detailed audit: `docs/TCELL_ACTIVATION_RECOVERY_20260516.md`

Result:

| Metric | Value |
|---|---:|
| Graphs processed | 47 |
| CPS score rows | 158,777 |
| Unique scored cells | 88,660 |
| T-cell centers processed | 16,296 |
| Event rows | 174,430 |
| Tested comparisons | 172 |
| BY-significant q <= 0.05 comparisons | 15 |

Interpretation:

- The strongest positive-label effects were CD8 T cells near
  HLA-B/HLA-C-expressing endothelial cells.
- The old macrophage-naive CD4 headline is weak under the recovered analysis:
  one `CD4_Naive`/`Macrophage`/`HLA-DPB1` label-0 comparison is BY-significant,
  but the median CPS difference is very small.
- This supports a cautious T-cell/MHC association panel, not a causal activation
  claim.

The IMC/CODEX extension was then run with dataset-specific annotation files:

- Script: `scripts/run_tcell_style_biology.py`
- Panel assembler: `scripts/assemble_tcell_biology_panel.py`
- Run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_style_biology_imc_codex_20260517_002`
- Panel root: `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002`
- Detailed audit: `docs/TCELL_STYLE_BIOLOGY_IMC_CODEX_20260517.md`

| Dataset | Tested comparisons | BY-significant q <= 0.05 |
|---|---:|---:|
| IMC | 53 | 1 |
| CODEX | 127 | 19 |

The combined CosMx/IMC/CODEX T-cell-style panel is assembled as both PNG and
SVG. The manuscript language should still describe these results as
marker-proximity associations, not direct activation measurements.

## Paper-Safe Statement

Before text edits, the repo has regenerated the promoted performance summaries,
same-split baseline summaries, promoted figure input packet, CosMx
mislabeling/PCA artifacts, model-faithful CPS/TCN artifacts, and CosMx/IMC/CODEX
T-cell/MHC-style recovery tables plus a combined panel. Sparse CCA CV is complete, but sparse CCA
marker programs and the remaining reviewer ablations are not paper-safe unless
the blocked steps above are completed or the claims are removed/scoped in the
manuscript and response. The T-cell result is paper-safe only with cautious
association language.

## 2026-05-12 Reference Search and Sparse CCA Update

Additional reference searched:

- `/banach1/joe/share/SORBET`

Result:

- This path is a code checkout and does not contain the blocked downstream input packets.
- Detailed inventory and missing-file list: `docs/BLOCKED_ANALYSES_REFERENCE_SEARCH_20260512.md`.

Sparse CCA CV outputs:

- Summary: `docs/external_top_models_repro/metrics/sparse_cca_cv_summary_20260512.csv`
- Manifest: `docs/external_top_models_repro/manifests/sparse_cca_cv_artifacts_20260512.csv`

Best CV lambdas:

| Dataset | Best lambda X | Best CV correlation | Status |
|---|---:|---:|---|
| CosMx | `0.01` | `0.9012901179279409` | CV complete; combined fit not launched after slow CV runtime |
| IMC | `1.0` | `0.47755389933587244` | CV complete; combined fit interrupted after partial hop 0-2 outputs |
| CODEX | `0.01` | `0.9946736942188101` | CV complete; combined fit interrupted before completed model output |

The partial IMC combined CCA artifacts are not paper-safe and should not be used
for manuscript marker-program claims.

## 2026-05-13 TCN Update

Cell-typing inputs were found under `/banach1/shay/cosmx_cell_typing_notebook`
and validated with:

- `docs/external_top_models_repro/manifests/cosmx_cell_typing_inputs_20260513.csv`

TCN run summary:

- `docs/external_top_models_repro/metrics/tcn_promoted_summary_20260513.csv`
- `docs/external_top_models_repro/manifests/tcn_promoted_artifacts_20260513.csv`
- `docs/IDWS_P_SELECTION_AND_TCN_SENSITIVITY_20260513.md`
- Detailed interpretation: `docs/TCN_ANALYSIS_STATUS_20260513.md`

Result:

- Selected IDWS p: `2`
- Promoted-IDWS significant TCN combinations: `0`
- Original-label significant TCN combinations: `8`
- Performance panels generated: `4`

This makes TCN technically runnable but not paper-safe as an IDWS/CPS discovery
figure without text/caption changes.

## 2026-05-14 TCN Architecture Correction

The empty promoted-IDWS TCN run above was traced to a CPS anchor-space mismatch.
The manuscript assumes max-pooled SE anchors share CNE space, but the promoted
`uncertainty_heuristic_final` model uses `set2set` pooling. The TCN/IDWS script
now supports CNE-space anchors, and the manuscript-aligned candidate was rerun
with:

- anchor mode: `cne_max`
- p: `3`
- IDWS threshold: `0.5`
- run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001`

Result:

- Promoted-IDWS significant TCN combinations: `7`
- Original-label significant TCN combinations: `8`
- IDWS signature rows: `1,800`
- Original-label signature rows: `2,000`
- Generated figure/table artifacts: `102`

Recorded outputs:

- `docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`
- `docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv`
- `docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv`

This resolves the immediate TCN blocker if the manuscript methods are updated to
state that CPS anchors for set2set classifier variants are recomputed by
max-pooling CNEs over each labeled subgraph.

## 2026-05-16 Model-Faithful TCN Update

The primary submission candidate now uses model-faithful CNE attributions rather
than the CNE-max surrogate. `scripts/run_model_faithful_cps_attribution.py`
computes Integrated Gradients through the trained set2set readout/head, builds
label-supporting attribution-weighted CNE anchors, validates them by targeted
occlusion, and exports aligned IDWS/CPS scores for TCN.

Completed outputs:

- attribution run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001`
- TCN run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001`
- promoted-IDWS significant TCN combinations: `7`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `1,800`
- original-label signature rows: `2,000`
- generated figure/table artifacts: `102`
- 5% top-attribution occlusion drop: `0.8075460922`, versus random
  `0.5266514250` and low-attribution `0.2384153876`
- 10% top-attribution occlusion drop: `1.6532154505`, versus random
  `1.0532479102` and low-attribution `0.5119006201`

Recorded outputs:

- `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv`

This supersedes CNE-max as the primary set2set explainability route. The CNE-max
run remains useful as a sensitivity/sanity check showing that a same-space CNE
surrogate recovers a similar non-empty TCN signal.
