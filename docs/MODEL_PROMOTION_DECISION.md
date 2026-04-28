# Model Promotion Decision

Generated: 2026-04-28 UTC

Decision version: `2026-04-28.v2`

## Recommendation

Promote `uncertainty_heuristic_final` as the primary CosMx paper model.

Report `subgraph_attention_final` alongside it as the top 10 x 5 CV model, because it has the highest official final held-out AUROC by 0.001.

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

The official final held-out 10 x 5 CV benchmark remains the primary CosMx performance estimate. On that benchmark, `subgraph_attention_final` is the top model by only 0.001 mean AUROC over `uncertainty_heuristic_final`.

Reviewer expectations also emphasize robustness, batch/site generalization, and honest limitations. On the separate batch holdout, `uncertainty_heuristic_final` is materially stronger than `subgraph_attention_final`. The 0.001 CV gap is too small to justify preferring the weaker batch-holdout model as the paper's primary model.

The most defensible policy is:

- primary promoted model: `uncertainty_heuristic_final`
- top-CV comparator to report alongside it: `subgraph_attention_final`
- deployment/generalization conclusion: improved batch-holdout evidence for the promoted model, but still unresolved pending stronger external validation and baseline batch-holdout comparisons

## Paper-Safe Language

Safe:

- "`uncertainty_heuristic_final` is the primary promoted model because it is near-tied in final 10 x 5 CV and materially stronger in the separate run_5612 to run_5619 batch holdout."
- "`subgraph_attention_final` remains the top final 10 x 5 held-out CosMx model by mean graph AUROC, 0.8127 versus 0.8117."
- "The batch holdout supports prioritizing robustness over the 0.001 CV AUROC difference, while still requiring cautious cross-batch claims."

Not safe:

- "`uncertainty_heuristic_final` is the best model under all evaluation protocols."
- "`subgraph_attention_final` is the promoted paper model."
- "The promoted model generalizes cross-batch at 0.81 AUROC."
- "The batch holdout replaces the final 10 x 5 benchmark."

## Change-Control Rule

Do not silently change the promoted model. Any future change must create a new decision version in this file with:

- the new promoted model
- the benchmark being prioritized
- the exact metric evidence
- the paper/reviewer claim that motivates the change
