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
