# CPS/IDWS Architecture Audit 2026-05-14

## Question

The promoted `uncertainty_heuristic_final` classifier has good graph-level
performance, but the original CPS/IDWS TCN run produced nearly all-negative cell
scores and zero promoted-IDWS TCN combinations. The user-facing symptom was that
the CNE embedding colored by original tissue label looked well separated, while
the same embedding colored by IDWS did not show the expected smooth responder
gradient.

## Manuscript Assumption

The writeup commit `a9c58c81ad313c19823fb4b3453f4edfb972e817` describes CPS/IDWS
under a max-pooling architecture:

- CNEs are pooled with max-pooling into SEs.
- By construction, the SEs and CNEs share a coordinate system.
- CPS extends subgraph phenotype likelihood to cells by inverse-distance
  weighting from each CNE to labeled SE anchors.
- The manuscript text uses `p=3` and a threshold such as `|CPS| > 0.5` for TCN
  analyses.

That assumption is not true for the promoted top-model family as implemented.
The selected top models use `pooling_fn = set2set`, and `Set2SetPool` applies a
learned projection after PyG set2set pooling. Those SEs can be highly predictive
for graph labels while no longer occupying the same geometric support as CNEs.

## Root Cause

The classifier is not the main failure mode. Recomputed promoted model subgraph
predictions were effectively perfect on the combined explainability packet
(subgraph AUROC/AP `1.0`), but model-SE IDWS anchors were geometrically inverted
or displaced relative to CNEs.

Observed old promoted-IDWS TCN run:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_p2_selected_20260513_001`
- anchor mode: saved model SEs
- selected p: `2`
- IDWS threshold: `0.0`
- IDWS-significant TCN combinations: `0`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `0`
- chosen-score positive cells: `244`
- chosen-score negative cells: `158,533`

## Tested Fix

Instead of changing the classifier, CPS/IDWS now supports CNE-space anchors:

- `model_se`: historical behavior; use saved model SE embeddings.
- `cne_max`: manuscript-aligned behavior; for each labeled subgraph, max-pool
  the CNE embeddings belonging to that subgraph and use that pooled vector as
  the labeled IDWS anchor.
- `cne_mean` and `cne_median`: sensitivity modes, not the primary manuscript
  choice.

The implemented command-line switch is:

```bash
--idws-anchor-mode cne_max
```

## CNE-Max Result

Completed run:

```bash
docker run --rm --gpus all --user 6063:6063 \
  -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace \
  -v /banach1:/banach1 \
  -w /workspace \
  sorbet:latest \
  python scripts/4_tcn_analysis_combined_script.py \
    --from-raw \
    --mode all \
    --outdir /banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001/figures \
    --cache-dir /banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001/cache \
    --h5ad-5612 /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad \
    --h5ad-5619 /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad \
    --cell-embedding-npz /banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/cell_embeddings.npz \
    --subgraph-embedding-npz /banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/sg_embeddings.npz \
    --graphs-dir /banach1/shay/CosMx_graphs \
    --marker-data-key non_normalized \
    --chosen-p 3 \
    --idws-anchor-mode cne_max \
    --cell-types Mal,T.CD8,T.CD4,T.cell,B.cell,Macrophage,CAF \
    --q-threshold 0.05 \
    --idws-thresh 0.5 \
    --min-cells 100 \
    --min-patients 10
```

Summary:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001`
- anchor mode: `cne_max`
- p: `3`
- IDWS threshold: `0.5`
- IDWS-significant TCN combinations: `7`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `1,800`
- original-label signature rows: `2,000`
- generated figure/table artifacts: `102`
- score range: `[-0.9554144189, 0.8762333181]`
- score mean/std: `-0.2880442859 / 0.7005386990`
- all-cell sign split: `65,103` positive, `93,674` negative
- all-cell threshold split: `47,311` CPS-positive, `89,948` CPS-negative,
  `21,518` ambiguous
- AUROC of CPS score versus original graph label: `0.9733112470`
- PR-AUC of CPS score versus original graph label: `0.9469032103`

Recorded summaries:

- `docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv`
- `docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv`

## 2026-05-16 Model-Faithful CPS Result

The safer reviewer-facing path is now implemented and validated: explain the
actual `set2set` classifier rather than replacing it with a max-pooling
surrogate for CPS. The new script computes Integrated Gradients at the CNE level
through the trained set2set readout/head, then builds one attribution-weighted
CNE-space anchor per labeled subgraph. This keeps the final classifier unchanged
and makes the cell scores faithful to the model used for prediction.

Primary command:

```bash
make run-model-faithful-cps \
  FAITHFUL_CPS_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001

make run-tcn-analysis-model-faithful \
  TCN_MODEL_FAITHFUL_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001
```

Attribution run:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001`
- method: Integrated Gradients over CNEs, then label-support-weighted CNE anchor
  pooling
- model: promoted `uncertainty_heuristic_final` combined CosMx model
- subgraphs/cells: `430` subgraphs, `158,777` cell rows
- IG steps/baseline: `24`, zero baseline
- IDWS p: `3`
- CPS AUROC/PR-AUC versus original graph label: `0.9835202479` /
  `0.9791095403`
- score range: `[-0.9999821918, 0.9994567359]`
- all-cell sign split: `64,478` positive, `94,299` negative
- all-cell threshold split at `|CPS| >= 0.5`: `60,937` CPS-positive,
  `91,009` CPS-negative, `6,831` ambiguous

Faithfulness validation by targeted occlusion:

| Occluded CNE fraction | Top-attribution class-logit drop | Random drop | Low-attribution drop | Top > random | Top > low |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.8075460922 | 0.5266514250 | 0.2384153876 | 0.9883720930 | 1.0000000000 |
| 0.10 | 1.6532154505 | 1.0532479102 | 0.5119006201 | 0.9976744186 | 1.0000000000 |

TCN rerun from the model-faithful CPS scores:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001`
- IDWS-significant TCN combinations: `7`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `1,800`
- original-label signature rows: `2,000`
- generated TCN figure/table artifacts: `102`

Recorded summaries:

- `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv`

## 2026-05-16 All-Dataset IDWS/Tissue Rerun

The model-faithful CPS correction was then applied to all promoted combined
reasoning datasets, not only CosMx. The rerun uses the same Integrated-Gradients
attribution-weighted CNE anchors and writes replacement IDWS UMAP/tissue plots
without overwriting the old promoted explainability packet.

Completed command surface:

```bash
make run-model-faithful-explainability-smoke EXECUTE=1
make run-model-faithful-explainability EXECUTE=1
```

All-dataset CPS/IDWS summary:

| Dataset | Subgraphs | Cells | CPS AUROC vs graph label | CPS PR-AUC vs graph label | CPS >= 0.5 | CPS <= -0.5 |
|---|---:|---:|---:|---:|---:|---:|
| CosMx | 430 | 158,777 | 0.9835202479 | 0.9791095403 | 60,937 | 91,009 |
| IMC | 378 | 52,286 | 0.8419617858 | 0.7970147354 | 20,955 | 18,545 |
| CODEX | 1,255 | 512,614 | 0.9813206775 | 0.9729010012 | 225,420 | 251,748 |

Tissue plot validation:

- CosMx: `47/47` per-graph plots regenerated.
- IMC: `29/29` per-graph plots regenerated.
- CODEX: `35/35` per-graph plots regenerated.

The CosMx TCN analysis was also rerun against the all-dataset CPS score file:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_by_dataset_20260516_001`
- IDWS-significant TCN combinations: `6`
- original-label significant TCN combinations: `8`
- IDWS signature rows: `1,620`
- original-label signature rows: `2,000`
- generated TCN figure/table artifacts: `97`

Recorded summaries:

- `docs/MODEL_FAITHFUL_EXPLAINABILITY_RERUN_20260516.md`
- `docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_by_dataset_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_by_dataset_artifacts_20260516.csv`

Sparse CCA is not rerun by this correction because CCA uses CNE embeddings and
marker features, not IDWS scores. IMC/CODEX biological TCN analyses remain
blocked because only numeric cluster pickles were found for those datasets.

## Recommendation

Keep `uncertainty_heuristic_final` as the promoted classifier, but revise CPS/IDWS
for the set2set architecture:

1. Do not use saved set2set SE embeddings as CPS anchors for the paper.
2. Use the Integrated-Gradients, attribution-weighted CNE anchors as the primary
   CPS definition because this explains the actual set2set classifier used for
   prediction and is supported by targeted occlusion validation.
3. Treat `cne_max` as a useful sensitivity/sanity-check run, not the primary
   submission claim, because it restores the old max-pooling premise but does
   not directly explain the set2set readout.
4. Use `p=3` and `|CPS| >= 0.5` for the primary TCN analysis because that matches
   the manuscript's stated CPS/TCN convention and was not chosen by optimizing
   downstream marker significance.
5. Report `cne_max`, `cne_mean`, and `cne_median` only as sensitivity analyses
   if included.
6. Update manuscript methods to say that for set2set classifier variants, CPS
   anchors are attribution-weighted CNE-space summaries of each labeled
   subgraph; the learned set2set graph embedding is used for classification,
   not as the CPS anchor.

## Claims Not Safe

- It is not safe to claim the saved set2set SEs and CNEs share a coordinate
  system by construction.
- It is not safe to present the old model-SE IDWS run as the promoted CPS/TCN
  result.
- It is not safe to choose `p` by downstream TCN marker discovery.

## Claims Safe After Text Update

- The promoted classifier remains `uncertainty_heuristic_final`.
- CPS/IDWS can be made model-faithful for the set2set classifier by using
  CNE-level Integrated Gradients through the trained readout and
  attribution-weighted CNE anchors.
- Under that corrected CPS definition, targeted occlusion confirms that highly
  attributed CNEs affect the class logit more than random or low-attribution
  CNEs, and the regenerated TCN pipeline produces non-empty BY-significant IDWS
  TCN combinations and marker signatures.
