# Obsolete Baseline Results Archive

Generated: 2026-05-04 UTC

## Reason

The following old baseline output roots were removed from active `outputs/` because they are not valid submission-facing fair-comparison results under the current policy:

- baseline outputs must be generated under the current known-version baseline command surface
- baseline split JSONs must match the promoted SORBET split packet for the dataset
- old split-compatible results are reference-only unless regenerated in the current baseline pass

## Archived Roots

Moved to:

- `/banach1/shay/obsolete_baseline_results_20260504/`

| Original active path | Archived path | Size | Reason excluded |
|---|---|---:|---|
| `outputs/baselines_vs_sorbet` | `/banach1/shay/obsolete_baseline_results_20260504/baselines_vs_sorbet` | 15G | old CosMx baseline run; split-compatible but not current known-version generated |
| `outputs/imc_learning_external` | `/banach1/shay/obsolete_baseline_results_20260504/imc_learning_external` | 123M | old IMC baseline run; split JSONs differ from promoted IMC splits |
| `outputs/codex_learning_external` | `/banach1/shay/obsolete_baseline_results_20260504/codex_learning_external` | 184M | old CODEX baseline run; split JSONs differ from promoted CODEX splits |

## Current Submission-Facing Baseline Results

Only these committed CSVs should be used for current baseline claims:

- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`
- `docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv`

As of this archive, those CSVs contain only the current known-version IMC CITRUS 10 x 5 result.

## Note

The official CosMx split packet remains preserved under:

- `docs/external_top_models_repro/splits/`

The old `outputs/baselines_vs_sorbet` root is no longer required for submission-facing baseline metrics.
