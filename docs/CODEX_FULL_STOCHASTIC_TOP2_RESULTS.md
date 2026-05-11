# CODEX Full Stochastic Top-2 Results

Date: 2026-05-11

## Scope

This run promoted the weak-repeat CODEX stochastic signal to a full 10 repeats x 5 folds evaluation for the two models that improved in the targeted diagnostic:

- `subgraph_attention_stochastic`
- `dispersion_shrinkage_stochastic`

The run reused the exact CODEX split JSONs from the dataset-normalized other-dataset packet.

## Artifact Roots

- Stochastic run root: `/banach1/shay/submission_ready_20260428/other_dataset_runs/codex_full_stochastic_top2_20260511_001`
- Split source root: `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`
- Summary CSV: `docs/external_top_models_repro/metrics/codex_full_stochastic_top2_20260511.csv`

## Protocol

- Dataset: regenerated CODEX CRC graphs
- Normalization: `to-range`
- Marker for stochastic anchors: `Cytokeratin`
- Sampling: `--stochastic_anchors --n_subgraphs 20`
- Unrestricted sampling: no
- Evaluation: 10 repeats x 5 folds, `--no_validation`
- Same split JSONs as the fixed-mask CODEX runs

## Results

| Method | Splits | AUROC | AUROC SD | PR-AUC | Brier | Delta vs fixed |
|---|---:|---:|---:|---:|---:|---:|
| `subgraph_attention_final` | 50 | 0.7325 | 0.1886 | 0.8117 | 0.4003 | - |
| `subgraph_attention_stochastic` | 50 | 0.7717 | 0.1628 | 0.8357 | 0.4047 | +0.0392 |
| `dispersion_shrinkage_final` | 50 | 0.7724 | 0.1908 | 0.7804 | 0.3132 | - |
| `dispersion_shrinkage_stochastic` | 50 | 0.8157 | 0.1678 | 0.8455 | 0.3331 | +0.0433 |
| `uncertainty_heuristic_final` | 50 | 0.7299 | 0.1878 | 0.7825 | 0.3020 | - |
| Augur | 50 | 0.8374 | - | 0.8624 | - | - |
| Space-GM | 50 | 0.6782 | - | 0.7389 | - | - |

## Interpretation

Full CODEX stochastic sampling confirms the weak-repeat signal:

- `dispersion_shrinkage_stochastic` is now the strongest SORBET CODEX transfer variant tested.
- `subgraph_attention_stochastic` also improves over its fixed-mask CODEX run.
- The improvement is real but does not surpass the same-split Augur baseline.
- This does not change the primary paper model recommendation, because `uncertainty_heuristic_final` remains the CosMx robustness choice and the best top-3 IMC transfer model.

## Paper-Safe Claim

Safe:

> On CODEX, stochastic subgraph sampling improved the strongest SORBET transfer variants, with `dispersion_shrinkage_stochastic` reaching AUROC 0.8157, although Augur remained the strongest same-split baseline at AUROC 0.8374.

Not safe:

> SORBET dominates CODEX baselines.

> Stochastic sampling should replace the validated CosMx fixed-mask final protocol.
