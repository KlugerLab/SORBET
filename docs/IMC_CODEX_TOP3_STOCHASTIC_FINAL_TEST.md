# IMC/CODEX Top-3 Transfer and Stochastic Subgraph Test

Date: 2026-05-10

## Scope

This final test ran the remaining CosMx top-3 fixed-config families on the regenerated IMC/CODEX artifacts, using the same split JSONs as the promoted `uncertainty_heuristic_final` IMC/CODEX run.

- Fixed-mask root: `/banach1/shay/submission_ready_20260428/other_dataset_runs/top3_fixed_transfer_20260510_001`
- Stochastic weak-repeat root: `/banach1/shay/submission_ready_20260428/other_dataset_runs/top3_stochastic_weak_repeats_20260510_001`
- Split source: `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`
- Summary CSV: `docs/external_top_models_repro/metrics/top3_other_datasets_fixed_and_stochastic_weak_repeats_20260510.csv`

Stochastic runs used marker-weighted per-split anchor sampling with `n_subgraphs=20`, `--stochastic_anchors`, and no `--stochastic_unrestricted`.

## Fixed 10x5 Results

| Dataset | Model | AUROC | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| IMC | `uncertainty_heuristic_final` | 0.7175 | 0.7078 | 0.2674 |
| IMC | `subgraph_attention_final` | 0.6375 | 0.6084 | 0.2446 |
| IMC | `dispersion_shrinkage_final` | 0.6550 | 0.5293 | 0.2126 |
| CODEX | `uncertainty_heuristic_final` | 0.7299 | 0.7825 | 0.3020 |
| CODEX | `subgraph_attention_final` | 0.7325 | 0.8117 | 0.4003 |
| CODEX | `dispersion_shrinkage_final` | 0.7724 | 0.7804 | 0.3132 |

Interpretation:
- IMC: the promoted `uncertainty_heuristic_final` remains the best of the top-3 transfer models.
- CODEX: `dispersion_shrinkage_final` is the best of the top-3 transfer models.
- The top-3 CosMx models do not produce one universal winner across IMC and CODEX.

## Weak Repeats Selected

Weak repeats were selected from the full fixed-mask `subgraph_attention_final` transfer run:

| Dataset | Weak repeats | Fixed weak-repeat AUROC |
|---|---|---:|
| IMC | 1, 7 | 0.4958 |
| CODEX | 5, 7 | 0.6069 |

## Stochastic Weak-Repeat Results

| Dataset | Model | Stochastic AUROC | Fixed AUROC on same repeats | Delta |
|---|---:|---:|---:|---:|
| IMC | `uncertainty_heuristic` | 0.6792 | 0.7125 | -0.0333 |
| IMC | `subgraph_attention` | 0.3833 | 0.4958 | -0.1125 |
| IMC | `dispersion_shrinkage` | 0.5167 | 0.6500 | -0.1333 |
| CODEX | `uncertainty_heuristic` | 0.6896 | 0.7049 | -0.0153 |
| CODEX | `subgraph_attention` | 0.7347 | 0.6069 | +0.1278 |
| CODEX | `dispersion_shrinkage` | 0.7819 | 0.6764 | +0.1056 |

Interpretation:
- Stochastic sampling hurts the selected weak IMC repeats for all three models.
- Stochastic sampling helps the selected weak CODEX repeats for `subgraph_attention` and `dispersion_shrinkage`, but not for `uncertainty_heuristic`.
- This is not enough to replace the official fixed-mask/full 10x5 results; it is a targeted diagnostic on the weakest attention repeats.

## Submission Implication

The most defensible IMC/CODEX statement is now:

- `uncertainty_heuristic_final` is still the promoted overall paper model because of CosMx CV/batch robustness and strongest IMC transfer among the top-3.
- `dispersion_shrinkage_final` should be reported as the strongest fixed-mask CODEX transfer variant among the CosMx top-3.
- Stochastic subgraph sampling is not uniformly beneficial: it improves weak CODEX repeats for two models but worsens weak IMC repeats.

## Full CODEX Follow-Up

Completed on 2026-05-11:

- root: `/banach1/shay/submission_ready_20260428/other_dataset_runs/codex_full_stochastic_top2_20260511_001`
- summary: `docs/external_top_models_repro/metrics/codex_full_stochastic_top2_20260511.csv`

| Model | Fixed CODEX AUROC | Full stochastic CODEX AUROC | Delta |
|---|---:|---:|---:|
| `subgraph_attention` | 0.7325 | 0.7717 | +0.0392 |
| `dispersion_shrinkage` | 0.7724 | 0.8157 | +0.0433 |

Conclusion:

- The CODEX stochastic signal replicated at full 10 x 5 scale.
- `dispersion_shrinkage_stochastic` is now the strongest tested SORBET CODEX transfer variant.
- It still trails the same-split Augur baseline, so it is not dominance evidence.
