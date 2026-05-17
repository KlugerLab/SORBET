# T-cell Activation Recovery Pass

Generated: 2026-05-16 UTC

## Goal

Recover one fast, auditable CosMx T-cell/MHC downstream analysis using the files
currently available in the submission packet, without reviving the broken legacy
`scripts/3_3_sub_tcell_analysis.py` path.

This is a targeted association analysis, not a mechanistic activation proof.

## Inputs

| Input | Path |
|---|---|
| Current CosMx graphs | `/banach1/shay/CosMx_graphs` |
| Model-faithful CPS/IDWS scores | `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_by_dataset_20260516_001/cosmx/attribution_weighted_idws_scores.npz` |
| Cell typing, run 5612 | `/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad` |
| Cell typing, run 5619 | `/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad` |

## Plan

1. Load current `.h5py` CosMx graphs from `/banach1/shay/CosMx_graphs`.
2. Load h5ad `obs["predicted_cell_type"]` labels and map local h5ad IDs to
   graph IDs with explicit run overrides for `5612` and `5619`.
3. Aggregate model-faithful CPS rows by physical cell using the mean score.
4. For each scored CD4/CD8 T cell, collect APC neighbors within 3 graph hops.
5. Test whether T cells near MHC-expressing APCs have shifted CPS distributions.
6. Write small CSV summaries/manifests to git and large event/figure outputs
   outside git.

## Pressure Test

The legacy script was not reused as the runtime path because it still contains
unresolved defects: stale graph paths, missing imports, a `record` variable used
before assignment, and typos in runtime variables. A small purpose-built script
is safer for review because every input and statistical comparison is explicit.

The main scrutiny risk is interpretation. The manuscript's older wording
suggested a distinct macrophage-naive CD4+ activation interaction. The recovered
analysis can test proximity associations between T-cell CPS and MHC-expressing
APCs, but it cannot establish causal activation. CD4 subtype assignment is also
weak because the subtype marker medians over `non_normalized` counts are all
zero, so subtype calls are effectively sparse detection/non-detection flags.

## Implementation

New command surface:

```bash
make run-tcell-activation-recovery-smoke
make run-tcell-activation-recovery
```

The Make targets support:

```bash
DRY_RUN=1
ALLOW_EXISTING=1
TCELL_ACTIVATION_OUTPUT_ROOT=/path/to/new/root
```

Script:

- `scripts/run_tcell_activation_recovery.py`

Statistical defaults:

- marker data key: `non_normalized`
- T-cell neighborhood: 3 graph hops
- exposure: any APC neighbor with selected MHC marker expression `> 0`
- score aggregation: mean model-faithful CPS per physical cell
- test: two-sided Mann-Whitney U
- effect size: Cliff's delta
- uncertainty: bootstrap median-difference CI
- multiple testing: Benjamini-Yekutieli across all tested
  T-cell/APC/MHC/graph-label comparisons

## Commands Run

```bash
python -m py_compile scripts/run_tcell_activation_recovery.py
make -n run-tcell-activation-recovery-smoke
make -n run-tcell-activation-recovery
make run-tcell-activation-recovery-smoke
make run-tcell-activation-recovery
```

The run was executed before the Make targets were tightened to require
`ALLOW_EXISTING=1` for existing output roots. The current equivalent rerun
commands are:

```bash
make run-tcell-activation-recovery-smoke ALLOW_EXISTING=1
make run-tcell-activation-recovery ALLOW_EXISTING=1
```

## Outputs

| Output | Path |
|---|---|
| Full output root | `/banach1/shay/submission_ready_20260428/downstream_runs/tcell_activation_model_faithful_cps_20260516_001` |
| Repo summary | `docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv` |
| Repo test table | `docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv` |
| Repo artifact manifest | `docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv` |

## Result Summary

| Metric | Value |
|---|---:|
| Graphs processed | 47 |
| CPS score rows | 158,777 |
| Unique scored cells | 88,660 |
| T-cell centers processed | 16,296 |
| Event rows | 174,430 |
| Tested comparisons | 172 |
| BY-significant comparisons at q <= 0.05 | 15 |

Cell typing counts in the h5ad inputs:

| Cell type | Count |
|---|---:|
| Mal | 38,349 |
| T.CD8 | 12,745 |
| T.CD4 | 5,419 |
| T.cell | 5,340 |
| B.cell | 4,210 |
| CAF | 5,024 |
| Macrophage | 3,112 |
| Endo. | 567 |
| NK | 169 |
| ? | 7,839 |

Most significant label-0 findings are statistically detectable but numerically
small because CPS values are saturated near `-1`. The strongest more
interpretable positive-label signals are CD8 T cells near class-I-expressing
endothelial cells:

| T-cell group | APC | MHC | Label | n exposed | n unexposed | Median diff | Cliff's delta | BY q |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CD8_all | Endo. | HLA-B | 1 | 1,090 | 54 | 0.048455 | 0.398267 | 0.0001495 |
| CD8_all | Endo. | HLA-C | 1 | 1,098 | 46 | 0.043124 | 0.388097 | 0.0011304 |
| CD4_Naive | Macrophage | HLA-DPB1 | 0 | 464 | 228 | 0.000205 | 0.175439 | 0.0142738 |

## Manuscript Recommendation

Do not use the old manuscript claim as a strong headline:

> distinct Macrophage-Naive CD4+ T cell interaction indicative of response to
> immunotherapy

Safer replacement:

> A targeted T-cell/MHC recovery analysis using model-faithful CPS scores
> identified BY-significant associations between CPS distributions and nearby
> MHC-expressing APCs. The strongest positive-label effects were observed for
> CD8+ T cells near HLA-B/HLA-C-expressing endothelial cells, while CD4+ T cells
> showed weaker class-II APC-associated shifts, including a naive-CD4/macrophage
> HLA-DPB1 comparison. These results support tissue-context prioritization but
> should be interpreted as association signals rather than causal activation
> mechanisms.

## Limitations

- This recovery pass is CosMx-only. A separate IMC/CODEX T-cell-style
  association pass now exists in `docs/TCELL_STYLE_BIOLOGY_IMC_CODEX_20260517.md`,
  using dataset-specific annotation files rather than CosMx h5ad cell typing.
- CD4 subtype labels are sparse marker-derived calls, not a validated cell-state
  classifier.
- The output supplies CosMx figure inputs and statistical tables; the combined
  CosMx/IMC/CODEX panel has been assembled under
  `/banach1/shay/submission_ready_20260428/paper_figures/tcell_style_biology_20260517_002`.
- The result supports a cautious T-cell/MHC association panel, but the original
  macrophage-naive CD4+ activation wording should be softened or removed.
