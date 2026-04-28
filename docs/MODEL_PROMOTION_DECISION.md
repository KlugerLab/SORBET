# Model Promotion Decision

Generated: 2026-04-28 UTC

Decision version: `2026-04-28.v1`

## Recommendation

Promote `subgraph_attention_final` as the primary CosMx model for the official final 10 x 5 held-out benchmark.

Report `uncertainty_heuristic_final` as a required robustness comparator, because it is essentially tied in 10 x 5 CV and is stronger in the separate batch holdout.

## Evidence

Official final 10 repeats x 5 folds held-out CosMx benchmark:

| Model | Mean graph AUROC | Rank |
|---|---:|---:|
| `subgraph_attention_final` | 0.8126666667 | 1 |
| `uncertainty_heuristic_final` | 0.8116666667 | 2 |
| `dispersion_shrinkage_final` | 0.77125 | 3 |

Separate batch holdout, train `run_5612` and test `run_5619`:

| Model | Graph AUROC | Rank |
|---|---:|---:|
| `uncertainty_heuristic_final` | 0.7435897436 | 1 |
| `dispersion_shrinkage_final` | 0.7264957265 | 2 |
| `subgraph_attention_final` | 0.6752136752 | 3 |

## Rationale

The primary benchmark requested for the high-performing external model-search run is the final held-out 10 x 5 CV result. On that benchmark, `subgraph_attention_final` is the top model, albeit by only 0.001 mean AUROC over `uncertainty_heuristic_final`.

Reviewer expectations also emphasize batch/site robustness. On the separate batch holdout, `uncertainty_heuristic_final` is clearly stronger than `subgraph_attention_final`. This means the manuscript should not present `subgraph_attention_final` as uniformly superior or as proven cross-batch robust. The most defensible policy is:

- primary performance model: `subgraph_attention_final`
- robustness/sensitivity model to report alongside it: `uncertainty_heuristic_final`
- deployment/generalization conclusion: unresolved pending stronger external validation

## Paper-Safe Language

Safe:

- "The best final 10 x 5 held-out CosMx model was `subgraph_attention_final` with mean graph AUROC 0.8127."
- "`uncertainty_heuristic_final` was nearly tied in 10 x 5 CV and performed better in the separate run_5612 to run_5619 batch holdout."
- "The batch holdout results temper claims of cross-batch generalization and motivate reporting both models."

Not safe:

- "`subgraph_attention_final` is the best model under all evaluation protocols."
- "The promoted model generalizes cross-batch at 0.81 AUROC."
- "The batch holdout replaces the final 10 x 5 benchmark."

## Change-Control Rule

Do not silently change the promoted model. Any future change must create a new decision version in this file with:

- the new promoted model
- the benchmark being prioritized
- the exact metric evidence
- the paper/reviewer claim that motivates the change
