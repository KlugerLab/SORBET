# Differential HPO vs Fixed Experiment — Results Summary

**Experiment:** Same design as the spanorm HPO vs fixed run (10 repeats, 5 folds per repeat) on **differential-markers graphs** (`data/CosMx/graphs_differential`) for three configs: `diff_subgraph_gnn_add`, `preprocessing_spanorm_differential`, and `diff_set2set`.

**Output:** `outputs/diff_hpo_vs_fixed/` (all 60 tasks completed successfully.)

## Graph-level test AUROC

Metric: mean test AUROC over 5 splits per repeat, then summary over 10 repeats.

| Config | Mode | Mean | Std | Min | Max |
|--------|------|------|-----|-----|-----|
| differential_subgraph_gnn_add | hpo | 0.8338 | 0.0448 | 0.7683 | 0.9200 |
| differential_subgraph_gnn_add | fixed | **0.8585** | 0.0402 | 0.7667 | 0.9000 |
| differential_preprocessing_spanorm | hpo | 0.7508 | 0.0608 | 0.6783 | 0.8750 |
| differential_preprocessing_spanorm | fixed | **0.7798** | 0.0288 | 0.7233 | 0.8233 |
| differential_set2set | hpo | 0.8467 | 0.0483 | 0.7800 | 0.9300 |
| differential_set2set | fixed | **0.8565** | 0.0350 | 0.7950 | 0.9000 |

## HPO vs fixed (same config)

- **differential_subgraph_gnn_add:** HPO 0.8338 vs Fixed **0.8585** (Δ = −0.0247)
- **differential_preprocessing_spanorm:** HPO 0.7508 vs Fixed **0.7798** (Δ = −0.0290)
- **differential_set2set:** HPO 0.8467 vs Fixed **0.8565** (Δ = −0.0098)

## Takeaways

1. **Differential graphs perform well:** All six (config × mode) conditions achieve mean AUROC ~0.75–0.86, consistent with the earlier worst-split analysis where differential configs reached ~0.60–0.70 on the hard split.
2. **Fixed configs match or slightly beat HPO** on average for all three configs. Fixed runs use a 2-way split (more training data) and no validation-based early stopping; HPO uses a 3-way split and 50 evals per fold. The fixed configs (including `spanorm_global_mean_differential.json` from the worst-split run) are already well-suited to this setup.
3. **Best overall:** `differential_set2set` and `differential_subgraph_gnn_add` in fixed mode (mean ~0.855–0.859); `differential_preprocessing_spanorm` is lower but still strong (~0.78 fixed).
4. **Variance:** HPO tends to have higher repeat-to-repeat variance (e.g. preprocessing_spanorm std 0.061 vs 0.029 for fixed).

To reproduce the table:  
`python scripts/analyze_diff_hpo_vs_fixed.py`
