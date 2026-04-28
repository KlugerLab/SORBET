# Other Datasets Results

Generated: 2026-04-28 UTC

## Status

Fresh promoted-architecture IMC/CODEX runs are blocked in this checkout because the local graph directories are empty:

- `data/IMC/graphs`: 0 `.h5py` files
- `data/CODEX/graphs`: 0 `.h5py` files

Shared storage was also checked via `docs/SHARED_STORAGE_ASSET_INVENTORY.md`; it contains previous learning outputs but no IMC/CODEX graph `.h5py` files, no dataset masks, and no raw source CSVs required by the preprocessing scripts.

The table below summarizes existing inherited output roots. These results should be treated as previous-protocol context, not as final promoted-architecture results from this submission pass.

Summary CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

## Existing Inherited Results

| Dataset | Output root | Model/output dir | Protocol | Splits | Mean AUROC | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `outputs/imc_learning_external` | `pdcd1_variant_soft_labels_fixed` | inherited 10 x 5 graph CV | 50 | 0.3516666667 | 0.4383888889 | 0.4784021451 | 0.5232182928 | Not final; poor inherited result |
| IMC NSCLC | `outputs/imc_learning_external` | `pdcd1_variant_uncertainty_heuristic_fixed` | inherited 10 x 5 graph CV | 50 | 0.3516666667 | 0.4383888889 | 0.4784021451 | 0.5232182928 | Not final; poor inherited result |
| CODEX CRC | `outputs/codex_learning_external` | `pdcd1_variant_soft_labels_fixed` | inherited 10 x 5 graph CV | 50 | 0.7659722222 | 0.7997817460 | 0.2752346687 | 0.3139522086 | Context only |
| CODEX CRC | `outputs/codex_learning_external` | `pdcd1_variant_uncertainty_heuristic_fixed` | inherited 10 x 5 graph CV | 50 | 0.7659722222 | 0.7997817460 | 0.2752346687 | 0.3139522086 | Context only |

## Interpretation

- IMC inherited results are not manuscript-ready support for the promoted CosMx architecture.
- CODEX inherited results look plausible as context, but they still are not fresh promoted-architecture reruns.
- The manuscript figure `images/fig.6.additional_datasets.png` and related claims should not be updated from this pass unless the graph/mask inputs are restored and fresh runs complete.

## Required To Mark Final

- Restore or regenerate IMC/CODEX graph files and masks.
- If regenerating, first restore IMC/CODEX raw CSV inputs; they were not found locally or under `/banach1/joe/share`.
- Run smoke test repeat 0 split 0 for each dataset.
- Run 10 repeats x 5 folds for the promoted `uncertainty_heuristic_final` model and, if needed, the top-CV `subgraph_attention_final` comparator.
- Compare against existing paper baselines.
- Update this file and `docs/FIGURE_DELIVERABLES_STATUS.md` with final artifact paths and hashes.
