# Two-Stage Graph Readout (Classic ML)

When subgraph-level predictions are **diverse** within a graph (high variance), a simple **mean** over subgraphs may dilute the signal. Stage 2 learns how to combine subgraph predictions into a graph-level score using **fixed-size summary features** and **classic ML** (small sample size → avoid deep models).

## Pipeline

1. **Stage 1** (existing): GNN predicts per subgraph → we have a list of subgraph predictions per graph.
2. **Features**: From each graph’s list of subgraph predictions, compute a fixed-size vector:
   - `mean`, `std`, `min`, `max`, `median`, `q25`, `q75`, `n_subgraphs`, `frac_above_0.5`.
3. **Stage 2**: Train a classic ML model on (features → graph label). Evaluate with leave-one-split-out (same splits as stage 1).

## Why classic ML (no deep learning)

- **Very limited samples**: ~37–40 graphs for training in each fold (47 total, 5 splits).
- Deep nets would overfit; we need **few parameters** and **regularization**.
- Classic models are **interpretable** (e.g. LR coefficients, RF feature importance) and **fast** to tune.

## Suggested stage-2 models (and why they fit)

| Model | Why it fits |
|-------|--------------|
| **Logistic regression (LR)** | Few parameters, interpretable (which summary stats matter), works well with little data. Use `C=0.5` and `class_weight='balanced'`. |
| **Random forest (RF)** | Shallow trees (`max_depth=3`, `min_samples_leaf=2`) limit overfitting; captures simple non-linear rules (e.g. “if max > 0.8 and std > 0.2 → positive”). |
| **k-NN** | No trainable parameters; predicts from similar graphs in feature space. `k=5`, `weights='distance'` to emphasize nearby points. |
| **Linear SVM** | Linear decision boundary with regularization (`C=0.1`); similar role to LR, sometimes more robust. Use `probability=True` for AUROC. |
| **XGBoost (shallow)** | If you want a bit more flexibility: `max_depth=2`, `n_estimators=30`, strong `reg_alpha` to keep it small. Optional (depends on `xgboost`). |

All features are **standard-scaled** before training. The script uses leave-one-split-out so each fold’s test set matches the stage-1 splits.

## Usage

From repo root, after you have perf JSONs (e.g. from `run_baseline_export_perf.py`):

```bash
# Default: LR, RF, k-NN, SVC, XGBoost (if installed)
PYTHONPATH=. python scripts/two_stage_graph_readout.py --perf_dir outputs/cosmx_training/repeat_0/perf/base_run

# Subset of models
PYTHONPATH=. python scripts/two_stage_graph_readout.py --perf_dir outputs/cosmx_training/repeat_0/perf/base_run --models lr,rf,knn
```

Output: AUROC per split and mean for **baseline (mean of subgraph preds)** and for each **stage-2 model**. If stage-2 mean AUROC is clearly higher than baseline, the learned combination is helping.

## Features used

- **mean**: Same as current pipeline (baseline).
- **std**: Diversity of subgraph predictions (high when a subset of subgraphs drives the signal).
- **min / max**: Range; e.g. one very high subgraph might be enough for positive.
- **median, q25, q75**: Robust to a few extreme subgraphs.
- **n_subgraphs**: Graph size (can matter for confidence).
- **frac_above_0.5**: Fraction of subgraphs voting “positive”.

These are all derived from the existing subgraph predictions; no extra data or stage-1 changes are required.
