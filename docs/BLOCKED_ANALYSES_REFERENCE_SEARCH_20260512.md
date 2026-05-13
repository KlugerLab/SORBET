# Blocked Analyses Reference Search 2026-05-12

## Scope

User request:

- Search `/banach1/joe/share/SORBET` for the files needed to unblock sparse CCA, TCN, T-cell analysis, and reviewer ablations/sensitivity.
- If the needed files are present, run the analyses for CosMx, IMC, and CODEX.
- If files are absent, report exactly what is missing.

Reference searched:

- `/banach1/joe/share/SORBET`

Result:

- The reference path is a code checkout, not a downstream artifact/data packet.
- Excluding `.git`, it contains 167 files: scripts, package code, notebooks, and tutorial scaffolding.
- Targeted search found no `.h5ad`, `.h5py`, `.npz`, `results.pkl`, `signature_idws.csv`, `signature_originL.csv`, `top_markers_effect_sizes*.csv`, or frozen cell-typing CSV artifacts.
- The only cell-typing hits were baseline code files:
  - `/banach1/joe/share/SORBET/SORBET/baselines/archive/cell_typed_meta_method.py`
  - `/banach1/joe/share/SORBET/SORBET/baselines/archive/cell_typed_method.py`

## Sparse CCA

The reference checkout did not contain sparse CCA input/output artifacts. However,
the regenerated promoted reasoning outputs in `/banach1/shay` contain the inputs
needed for sparse CCA CV for all three datasets.

Input roots used:

| Dataset | Reasoning root | Graphs | Data key |
|---|---|---|---|
| CosMx | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/cosmx` | `/home/shay/SORBET/data/CosMx/graphs` | `spanorm_to_range` |
| IMC | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/imc` | `/banach1/shay/submission_ready_20260428/regenerated/IMC/graphs` | `z-normalize` |
| CODEX | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/codex` | `/banach1/shay/submission_ready_20260428/regenerated/CODEX/graphs` | `to-range` |

Commands run:

```bash
docker run --rm --gpus all --user 6063:6063 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace \
  -v /banach1:/banach1 \
  -w /workspace \
  sorbet:latest \
  python scripts/5_1_fit_sparse_cca_cv.py \
    /banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/cosmx \
    /workspace/data/CosMx/graphs \
    spanorm_to_range \
    -r 0.000001 0.0001 0.01 1.0 \
    --cv-folds 2 \
    --seed 20260512 \
    --max-iters 50 \
    --batch-size 8192

docker run --rm --gpus all --user 6063:6063 \
  -e CUDA_VISIBLE_DEVICES=1 \
  -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace \
  -v /banach1:/banach1 \
  -w /workspace \
  sorbet:latest \
  python scripts/5_1_fit_sparse_cca_cv.py \
    /banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/imc \
    /banach1/shay/submission_ready_20260428/regenerated/IMC/graphs \
    z-normalize \
    -r 0.000001 0.0001 0.01 1.0 \
    --cv-folds 2 \
    --seed 20260512 \
    --max-iters 50 \
    --batch-size 8192

docker run --rm --gpus all --user 6063:6063 \
  -e CUDA_VISIBLE_DEVICES=2 \
  -e PYTHONPATH=/workspace \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  -v /home/shay/SORBET:/workspace \
  -v /banach1:/banach1 \
  -w /workspace \
  sorbet:latest \
  python scripts/5_1_fit_sparse_cca_cv.py \
    /banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/codex \
    /banach1/shay/submission_ready_20260428/regenerated/CODEX/graphs \
    to-range \
    -r 0.000001 0.0001 0.01 1.0 \
    --cv-folds 2 \
    --seed 20260512 \
    --max-iters 50 \
    --batch-size 8192
```

CV outputs:

| Dataset | Best lambda X | Best correlation | Best NNZ | Output |
|---|---:|---:|---:|---|
| CosMx | `0.01` | `0.9012901179279409` | `1024.0` | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/cosmx/plots/kfold_cv.csv` |
| IMC | `1.0` | `0.47755389933587244` | `92.5` | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/imc/plots/kfold_cv.csv` |
| CODEX | `0.01` | `0.9946736942188101` | `113.5` | `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_promoted_20260512_full_001/codex/plots/kfold_cv.csv` |

Committed summaries:

- `docs/external_top_models_repro/metrics/sparse_cca_cv_summary_20260512.csv`
- `docs/external_top_models_repro/manifests/sparse_cca_cv_artifacts_20260512.csv`

Combined sparse CCA status:

- Combined sparse CCA was attempted for IMC and CODEX using the CV-selected lambdas.
- The dense combined implementation projected into multi-hour runtime and was stopped.
- IMC produced partial hop 0-2 model artifacts before stop. These are explicitly **not paper-safe** because hop 3 did not finish and the run was interrupted.
- CODEX produced no completed combined model artifact before stop.
- CosMx combined sparse CCA was not launched after CosMx CV showed the 960-marker dense implementation was already slow: CV alone took about 66 minutes.

Conclusion:

- Sparse CCA CV is now complete for all three datasets.
- Sparse CCA marker-program figures remain blocked until a streaming or deliberately sampled combined-fit wrapper is implemented and run to completion.

## TCN

No TCN input packet was found in `/banach1/joe/share/SORBET`.

2026-05-13 update:

- The from-raw h5ad packet was later found under `/banach1/shay/cosmx_cell_typing_notebook`.
- Validation manifest: `docs/external_top_models_repro/manifests/cosmx_cell_typing_inputs_20260513.csv`.
- The TCN pipeline was updated to read current `.h5py` graph files instead of legacy `graphs_py/complete/*.p` files.
- Completed run: `/banach1/shay/submission_ready_20260428/downstream_runs/tcn_promoted_20260513_idws0_001`.
- Summary: `docs/external_top_models_repro/metrics/tcn_promoted_summary_20260513.csv`.
- Artifact manifest: `docs/external_top_models_repro/manifests/tcn_promoted_artifacts_20260513.csv`.
- Result: no promoted-IDWS significant TCN combinations at BY `q<0.05`; original-label diagnostic combinations exist, but they are not promoted-IDWS discovery results.

The current TCN script can run in two modes. To unblock it, provide one of the
following packets.

From-raw packet:

- `adata_combined_fovs_scvi_1.h5ad`
- `adata_combined_fovs_scvi_2.h5ad`
- Both h5ad files must include `obs["predicted_cell_type"]`.
- The cell IDs in the h5ad obs names must match the promoted CosMx cell embedding/subgraph IDs.

Precomputed packet:

- `results.pkl`
- `significance_scores.npz`
- `signature_idws.csv`
- `signature_originL.csv` if the original-label comparison is required
- `cell_idws.pkl` if performance panels are required
- `patient_idws.pkl` if performance panels are required
- `top_markers_effect_sizes_<CELLTYPE>.csv` for marker effect-size panels, if those panels are required

Dataset scope:

- The current TCN script is CosMx-oriented. It parses run/FOV IDs and expects CosMx-style h5ad typing inputs.
- IMC/CODEX TCN runs would need dataset-specific cell typing and ID parsing support before they are submission-grade.

## T-Cell Analysis

No frozen T-cell input file was found in `/banach1/joe/share/SORBET`.

Missing required input:

- A CSV or equivalent frozen typing table mapping promoted reasoning rows back to cell types:
  - `graph_id`
  - `cell_id` or graph vertex ID
  - `cell_type`

CosMx required cell-type names for the current script:

- `T.CD4`
- `T.CD8`
- `Macrophage`
- `B.cell`
- `Mal`
- `CAF`
- `Endo.`

Additional blocker:

- The reference T-cell script in `/banach1/joe/share/SORBET` is identical to the current problematic script; it does not fix the runtime issues.
- Runtime defects still need repair after the cell typing file is available:
  - `record` is used before assignment.
  - imports are missing (`csv`, `pandas`, `tqdm`, `scipy.stats`, `SORBET.data_handling`).
  - internal variables are inconsistent (`subgraphs_ids` vs `subgraph_ids`, `cd4_t` vs `cd4_t_subset`, `cd8_subset_signifs_per_ct` vs `cd8_signifs_per_ct`).
  - old graph path assumptions remain in helper code.

## Reviewer Ablations / Sensitivity

No frozen reviewer-ablation output packets were found in `/banach1/joe/share/SORBET`.

Still missing if the response needs these claims:

- whole-graph/no-subgraph ablation outputs
- label-permutation outputs
- marker sensitivity outputs with non-leaky marker sets
- k/minimum-size/sampling-density sensitivity outputs
- aggregation/pooling sensitivity outputs aligned to the promoted model
- baseline batch-holdout outputs
- confidence interval/effect-size tables
- operating-point metrics beyond AUROC/PR-AUC/Brier/ECE

The reference checkout contains scripts that hint at command intent, but not
submission-ready outputs or manifests for these analyses.
