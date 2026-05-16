# TCN Analysis Status 2026-05-13

## Inputs

Cell-typing inputs were found under:

- `/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad`
- `/banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad`

The files are too large for git, so git tracks a validation manifest instead:

- `docs/external_top_models_repro/manifests/cosmx_cell_typing_inputs_20260513.csv`

Validation command:

```bash
make validate-cell-typing-inputs
```

Important alignment result:

- Promoted CosMx cell embeddings contain 88,660 unique `(run, fov, cell)` centers.
- The h5ad packet provides non-unknown cell types for 64,405 of those centers.
- 24,255 promoted embedding centers are either missing from the h5ad packet or typed as `?`.
- The TCN run therefore represents the typed-cell subset, not every promoted embedding center.

## Code Changes

The TCN code now supports the submission graph format:

- Current graph root: `/banach1/shay/CosMx_graphs`
- Graph format: `.h5py` OmicsGraph files
- Marker expression source: graph node-data key `non_normalized`

The legacy hard-coded `data/CosMx/graphs_py/complete/*.p` path is no longer required for TCN construction.

## Run

Completed command:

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
    --outdir /banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_p2_selected_20260513_001/figures \
    --cache-dir /banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_p2_selected_20260513_001/cache \
    --h5ad-5612 /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad \
    --h5ad-5619 /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad \
    --cell-embedding-npz /banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/cell_embeddings.npz \
    --subgraph-embedding-npz /banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001/cosmx/sg_embeddings.npz \
    --graphs-dir /banach1/shay/CosMx_graphs \
    --marker-data-key non_normalized \
    --chosen-p 2 \
    --cell-types Mal,T.CD8,T.CD4,T.cell,B.cell,Macrophage,CAF \
    --q-threshold 0.05 \
    --idws-thresh 0.0 \
    --min-cells 100 \
    --min-patients 10
```

The original notebook threshold `|IDWS| > 0.5` is not appropriate for the current promoted run because the IDWS score distribution is compressed:

- min: `-0.7886465`
- max: `0.1105118`
- cells with score `> 0.5`: `0`
- cells with score `> 0.0`: `244`

The completed reproducible target is:

```bash
make run-tcn-analysis
```

## Results

Summary:

- `docs/external_top_models_repro/metrics/tcn_promoted_summary_20260513.csv`

Artifact manifest:

- `docs/external_top_models_repro/manifests/tcn_promoted_artifacts_20260513.csv`

Run root:

- `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_p2_selected_20260513_001`

IDWS p-selection audit:

- `docs/IDWS_P_SELECTION_AND_TCN_SENSITIVITY_20260513.md`
- selected p: `2`
- selection rule: leave-one-anchor-out subgraph-label AUROC, with ties resolved
  toward the historical/default `p=2`; same-graph/FOV anchors are excluded from
  each held-out anchor prediction

Key result:

- IDWS-significant TCN combinations at BY `q < 0.05`: `0`
- Original-label significant TCN combinations at BY `q < 0.05`: `8`
- Generated performance panels: `4`

Generated figure artifacts include:

- `performance/marker_ct_clf_10.svg`
- `performance/marker_ct_clf_25.svg`
- `performance/marker_ct_clf_50.svg`
- `performance/marker_ct_clf_100.svg`
- `signature_originL.csv`
- empty/header-only IDWS signature tables documenting that no IDWS-significant marker panels were available

## Paper-Safe Interpretation

Safe:

- The TCN pipeline now runs from the available h5ad cell-typing files, promoted CosMx embeddings, and current `.h5py` graph files.
- The current promoted `uncertainty_heuristic_final` IDWS/CPS scores do **not** yield BY-significant TCN combinations under the tested thresholds.
- Original tissue labels do yield TCN/marker signal, which is useful as a diagnostic comparison but should not be presented as an IDWS/CPS discovery result.

Not safe:

- Do not claim regenerated IDWS/CPS TCN marker programs exist for the promoted model.
- Do not use the original-label TCN marker tables as if they were promoted-IDWS results.
- Do not assemble manuscript Figure 4 as originally written unless the text/caption is changed to reflect the empty promoted-IDWS TCN result, or a reviewer-approved alternative TCN policy is selected.

## 2026-05-14 CNE-Max CPS Update

The empty promoted-IDWS result above was traced to an architecture/protocol
mismatch. The manuscript CPS equation assumes max-pooled SE anchors share the
CNE coordinate system, but the promoted `uncertainty_heuristic_final` model uses
`set2set` pooling plus a learned projection. Saved set2set SEs are useful for
classification but are not a safe CPS anchor space.

The TCN pipeline now supports explicit IDWS anchor modes. The manuscript-aligned
submission candidate uses CNE-space max-pooled anchors:

- anchor mode: `cne_max`
- p: `3`
- IDWS threshold: `0.5`
- run root: `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_cne_max_cps_20260514_001`

Summary:

- IDWS-significant TCN combinations at BY `q < 0.05`: `7`
- original-label significant TCN combinations at BY `q < 0.05`: `8`
- IDWS signature rows: `1,800`
- original-label signature rows: `2,000`
- generated figure/table artifacts: `102`
- score range: `[-0.9554144189, 0.8762333181]`
- all-cell threshold split at `|CPS| >= 0.5`: `47,311` CPS-positive,
  `89,948` CPS-negative, `21,518` ambiguous

Recorded outputs:

- `docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`
- `docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv`
- `docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv`

Updated paper-safe interpretation:

- It is safe to keep `uncertainty_heuristic_final` as the promoted classifier.
- It is safe to present CPS/TCN results only after the methods text states that
  CPS anchors are recomputed in CNE space by max-pooling CNEs over each labeled
  subgraph for set2set classifier variants.
- It is not safe to claim saved set2set SE embeddings share CNE space by
  construction.

## 2026-05-16 Model-Faithful CPS Update

The primary submission route now uses model-faithful CNE attributions rather
than the CNE-max surrogate. The implementation computes Integrated Gradients
through the trained set2set readout and classifier head, then forms
label-supporting attribution-weighted CNE anchors for IDWS/CPS.

Completed commands:

```bash
make run-model-faithful-cps \
  FAITHFUL_CPS_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/model_faithful_cps_20260516_001

make run-tcn-analysis-model-faithful \
  TCN_MODEL_FAITHFUL_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001

make summarize-tcn-analysis-model-faithful \
  TCN_MODEL_FAITHFUL_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001
```

Attribution/IDWS summary:

- subgraphs/cells: `430` / `158,777`
- IG steps/baseline: `24` / zero baseline
- CPS AUROC/PR-AUC versus original graph label: `0.9835202479` /
  `0.9791095403`
- score range: `[-0.9999821918, 0.9994567359]`
- all-cell threshold split at `|CPS| >= 0.5`: `60,937` CPS-positive,
  `91,009` CPS-negative, `6,831` ambiguous

Occlusion validation:

- 5% top-attribution CNE occlusion class-logit drop: `0.8075460922`, versus
  random `0.5266514250` and low-attribution `0.2384153876`.
- 10% top-attribution CNE occlusion class-logit drop: `1.6532154505`, versus
  random `1.0532479102` and low-attribution `0.5119006201`.
- Top-attribution occlusion exceeded random occlusion in `98.84%` and `99.77%`
  of subgraphs at 5% and 10%, respectively.

TCN summary:

- run root:
  `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_model_faithful_cps_20260516_001`
- IDWS-significant TCN combinations at BY `q < 0.05`: `7`
- original-label significant TCN combinations at BY `q < 0.05`: `8`
- IDWS signature rows: `1,800`
- original-label signature rows: `2,000`
- generated figure/table artifacts: `102`

Recorded outputs:

- `docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv`
- `docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv`
- `docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv`

Updated paper-safe interpretation:

- Use the model-faithful CPS/TCN run as the primary set2set explainability
  result.
- Keep the CNE-max run as a sensitivity/sanity-check result showing that a
  same-space CNE surrogate also recovers non-empty TCN signal.
- Do not present the old model-SE IDWS run or the CNE-max surrogate as the
  primary explanation of the promoted set2set classifier.
