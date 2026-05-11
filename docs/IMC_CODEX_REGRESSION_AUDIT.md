# IMC/CODEX Regression Audit

Generated: 2026-05-09 UTC

## Bottom Line

The IMC/CODEX reversal is real under current regenerated artifacts and same-split baselines. The current CosMx-promoted `uncertainty_heuristic_final` remains the best current-code SORBET variant tested on IMC/CODEX, but it does not dominate the strongest same-split baselines.

The historical IMC/CODEX dominance is not recovered by restoring the obvious old pipeline factors tested here: singleton-removed graph semantics, historical simple architecture, one-draw stochastic masks, or historical-style dynamic per-epoch subgraph resampling. Do not reuse the old IMC/CODEX dominance claim unless the exact old code path is reproduced end-to-end on known splits and then compared fairly to baselines on those same splits.

## Current Evidence

| Dataset | Historical simple/default AUROC | Current promoted `uncertainty_heuristic` AUROC | Current same-split strongest baseline | Interpretation |
|---|---:|---:|---:|---|
| IMC | 0.7600 from raw historical JSON aggregation; historical summary file reports 0.7825 | 0.7175 | Space-GM 0.7947 | Current promoted run is weaker than old SORBET behavior and weaker than current Space-GM. |
| CODEX | 0.8286 from historical `perf/default` JSONs | 0.7299 | Augur 0.8374 | Current promoted run loses the old CODEX strength; this is the sharpest regression. |

Completed control run using current promoted `uncertainty_heuristic_final` on regenerated old-semantics graphs:

| Dataset | Splits | AUROC | PR-AUC | Brier | ECE-10 | Output |
|---|---:|---:|---:|---:|---:|---|
| IMC | 50 | 0.7117 | 0.6960 | 0.2788 | 0.3089 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/promoted_uncertainty_old_semantics_20260507_full/imc` |
| CODEX | 50 | 0.7176 | 0.7784 | 0.3153 | 0.3575 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/promoted_uncertainty_old_semantics_20260507_full/codex` |

This control does not rescue the current promoted architecture. It is slightly weaker than the existing paper-aligned regenerated run on both datasets (`z-normalize` IMC AUROC 0.7175; `to-range` CODEX AUROC 0.7299). Singleton removal plus historical-style SpaNorm is not sufficient by itself.

Completed current-code historical-simple rescue runs on matched current splits:

| Dataset | Graph semantics | Subgraph policy | Splits | AUROC | PR-AUC | Output |
|---|---|---|---:|---:|---:|---|
| IMC | current regenerated | fixed dataset mask | 50 | 0.5275 | 0.5598 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_sorbet_variant_rescue_20260509_full_001/imc` |
| IMC | current regenerated | one-draw stochastic mask | 50 | 0.4892 | 0.5403 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_sorbet_variant_rescue_20260509_full_001/imc` |
| IMC | current regenerated | dynamic per-epoch resampling | 50 | 0.4583 | 0.4890 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_dynamic_resampling_rescue_20260509_full_001/imc` |
| IMC | old-semantics regenerated | dynamic per-epoch resampling | 50 | 0.4417 | 0.4740 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_dynamic_resampling_old_semantics_20260509_full_001/imc` |
| CODEX | current regenerated | fixed dataset mask | 50 | 0.4788 | 0.5837 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_sorbet_variant_rescue_20260509_full_001/codex` |
| CODEX | current regenerated | one-draw stochastic mask | 50 | 0.4993 | 0.6203 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_sorbet_variant_rescue_20260509_full_001/codex` |
| CODEX | current regenerated | dynamic per-epoch resampling | 50 | 0.5092 | 0.6310 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_dynamic_resampling_rescue_20260509_codex_serial_001/codex` |
| CODEX | old-semantics regenerated | dynamic per-epoch resampling | 50 | 0.5060 | 0.6192 | `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_dynamic_resampling_old_semantics_20260509_full_001/codex` |

Regression matrix:

- `docs/external_top_models_repro/metrics/imc_codex_sorbet_regression_matrix_20260509.csv`

Historical default aggregation used:

- `/banach1/joe/projects/SORBET/outputs/IMC/learning/repeat_*/perf/default/split_*.json`
- `/banach1/joe/projects/SORBET/outputs/CODEX/learning/repeat_*/perf/default/split_*.json`

Current promoted run:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`

Current same-split baseline summary:

- `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`

## Graph Differences

Current regenerated IMC/CODEX graph filenames, labels, and edges match historical graph files, but node counts do not. The difference is consistent with current `OmicsGraph` preserving isolated vertices while historical `OmicsGraph.__init__` removed them.

| Dataset | Matched graphs | Node delta current-minus-historical | Edge delta current-minus-historical | Label mismatches | Node-data keys |
|---|---:|---:|---:|---:|---|
| IMC | 29/29 | min 0, mean 28.379, max 106; 28/29 nonzero | 0 for all graphs | 0 | Current has `spanorm_to_range`; historical has `spanorm`. |
| CODEX | 35/35 | min 4, mean 19.543, max 61; 35/35 nonzero | 0 for all graphs | 0 | Current has `spanorm_to_range`; historical has `spanorm`. |

Examples:

- IMC `ROI001_S12_21644.h5py`: current 680 nodes / 732 edges; historical 585 nodes / 732 edges.
- IMC `ROI005_S11_32143.h5py`: current 1422 nodes / 3033 edges; historical 1369 nodes / 3033 edges.
- CODEX `patient_11_label_1.h5py`: current 5918 nodes / 29587 edges; historical 5857 nodes / 29587 edges.
- CODEX `patient_17_label_1.h5py`: current 10530 nodes / 52697 edges; historical 10499 nodes / 52697 edges.

Mask summaries are close but not a proof of equivalence because masks index different vertex universes:

| Dataset | Current mask selected entries | Historical mask selected entries |
|---|---:|---:|
| IMC | 436 total selected across dict entries; max entry 378 | 436 total selected across dict entries; max entry 378 |
| CODEX | 1325 total selected across dict entries; max entry 1255 | 1324 total selected across dict entries; max entry 1254 |

## Code Differences Found

Historical IMC/CODEX preprocessing scripts add SpaNorm directly:

```python
data_handling.normalize_graph_spatial_neighbor_median(graph)
```

The current IMC/CODEX preprocessing scripts do not make that direct call. Current regenerated graphs contain `spanorm_to_range`, while historical graphs contain `spanorm`.

Historical `SORBET/data_handling/graph_model.py` called `_remove_singletons()` inside `OmicsGraph.__init__`. Current `SORBET/data_handling/graph_model.py` does not. This is a substantive graph-generation change, not a cosmetic serialization change.

## Split Differences

The current regenerated IMC/CODEX splits are not the historical paper splits.

| Dataset | 3-way folds equal | Test folds equal | Mean test-set Jaccard |
|---|---:|---:|---:|
| IMC | 0/50 | 0/50 | 0.130 |
| CODEX | 0/50 | 0/50 | 0.142 |

This means old SORBET results, current promoted SORBET results, and current baselines cannot be mixed unless each method is rerun on the same split JSONs.

## Model Differences

Historical IMC/CODEX simple/default runs used dataset-specific `global_max` configs:

| Dataset | Historical config | Historical train params |
|---|---|---|
| IMC | `input_dims=29`, `pooling_fn=global_max`, 3 x 128 conv, dropout 0.1 | 5 epochs, learning rate 0.0001, batch size 256, seed 42 |
| CODEX | `input_dims=56`, `pooling_fn=global_max`, 3 x 128 conv, dropout 0.3 | 5 epochs, learning rate 0.0001, batch size 256, seed 42 |

Current promoted other-dataset runs use the CosMx-promoted `uncertainty_heuristic` config:

- `pooling_fn=set2set`
- 50 epochs
- learning rate 0.001
- graph loss weight 0.2
- uncertainty weighting `heuristic`

So the current result is not a clean test of whether the old SORBET method still works on IMC/CODEX. It is a test of whether the CosMx-promoted architecture transfers to IMC/CODEX under current regenerated artifacts.

## Subgraph And SpaNorm Policy

The historical simple/default IMC/CODEX script used random/resampled subgraphs from a marker-weighted cell sampling distribution. The current promoted pipeline uses fixed precomputed masks. This factor has now been isolated in current code with dynamic per-epoch resampling and did not rescue either dataset.

SpaNorm is not required for IMC/CODEX. It should be treated as an ablation branch only:

- IMC paper-aligned normalization remains `z-normalize` unless a same-split ablation proves another key is better.
- CODEX paper-aligned normalization remains `to-range` unless a same-split ablation proves another key is better.
- `spanorm` or `spanorm_to_range` should not be forced onto IMC/CODEX if it hurts held-out performance on matched splits.

## Ablation Status

Completed:

1. Current promoted `uncertainty_heuristic` on current regenerated graphs and current same splits.
2. Current same-split baselines on current regenerated inputs.
3. Current promoted `uncertainty_heuristic` on old-semantics regenerated graphs and current same splits.
4. Historical-simple architecture on current regenerated graphs with fixed masks.
5. Historical-simple architecture on current regenerated graphs with one-draw stochastic masks.
6. Historical-simple architecture on current regenerated graphs with dynamic per-epoch resampling.
7. Historical-simple architecture on old-semantics regenerated graphs with dynamic per-epoch resampling.

Still not completed because the exact historical runner is too slow in this Docker/runtime:

1. Exact historical simple/default script on all 50 historical-split folds.
2. Exact historical simple/default script on all 50 regenerated-old-semantics folds.

Interpretation:

- The current-code rescue branches do not recover the historical IMC/CODEX dominance.
- The remaining discrepancy is likely in the exact old training stack, exact historical split policy, or another old-code detail not represented by the current fixed-config runner.
- For the revision, IMC/CODEX should be reported as current same-split results with limitations, not as dominance evidence.

## Added Command Surface

Prepare historical-semantics regenerated artifacts:

```bash
make prepare-imc-codex-regression-artifacts
```

Run the old simple/default diagnostic smoke:

```bash
make run-imc-codex-regression-smoke EXECUTE=1
```

The smoke uses the historical dataset-specific script where needed:

- IMC: `1_1_fit_model_imc.py`, because `z-normalize` PanCK values include negatives and the generic historical script cannot use them as sampling probabilities.
- CODEX: `1_1_fit_model.py`.

Run the old simple/default diagnostic full protocol:

```bash
make run-imc-codex-regression-full EXECUTE=1
```

The naive repeat-level full rerun was attempted on 2026-05-07:

```bash
python scripts/run_imc_codex_regression_experiments.py --execute \
  --artifact-root /banach1/shay/submission_ready_20260428/regression_audit/artifacts \
  --output-root /banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_20260507_full \
  --docker-image sorbet:latest \
  --gpus 1,2,5,6 \
  --max-parallel 4
```

It was stopped before producing metrics because the historical CODEX script took 31 minutes for only the first of four nested-validation folds inside split 0. At that rate, the exact repeat-level rerun is a multi-day CPU-heavy job in this Docker/runtime. The output root is retained as an execution log, not as a result source.

Use the safer split-parallel/thread-capped mode for follow-up pilots:

```bash
make run-imc-codex-regression-full EXECUTE=1 \
  REGRESSION_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_split_jobs_<run_id> \
  REGRESSION_SPLIT_JOBS=1 \
  REGRESSION_REPEATS=0 \
  REGRESSION_SPLITS=0 \
  REGRESSION_THREADS_PER_WORKER=8 \
  GPUS=1,2,5,6 \
  MAX_PARALLEL=4
```

Scale beyond `REGRESSION_REPEATS=0 REGRESSION_SPLITS=0` only after the thread-capped pilot has a measured per-split runtime.

Summarize a completed run:

```bash
make summarize-imc-codex-regression REGRESSION_EXISTING_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/regression_audit/runs/<run_id>
```

Run the current-code dynamic-resampling rescue branch:

```bash
make run-imc-codex-sorbet-variants-full EXECUTE=1 \
  SORBET_VARIANT_VARIANTS=historical_simple_dynamic_resampling \
  SORBET_VARIANT_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/other_dataset_runs/<run_id>
```

For CODEX, serial execution is preferred because concurrent dynamic k-hop extraction causes severe CPU/I/O contention:

```bash
make run-imc-codex-sorbet-variants-full EXECUTE=1 \
  SORBET_VARIANT_DATASETS=codex \
  SORBET_VARIANT_VARIANTS=historical_simple_dynamic_resampling \
  GPUS=1 \
  MAX_PARALLEL=1 \
  SORBET_VARIANT_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/other_dataset_runs/<run_id>
```

## Smoke Results

Smoke status as of 2026-05-07:

| Experiment | Dataset | Graph AUROC | Splits | Output |
|---|---|---:|---:|---|
| Old simple/default on historical reference graphs | IMC | 0.7500 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_20260507T150327Z_smoke` |
| Old simple/default on historical reference graphs | CODEX | 0.5625 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_20260507T150327Z_smoke` |
| Old simple/default on regenerated old-semantics graphs | IMC | 0.7500 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_20260507T150327Z_smoke_regenerated_retry2` |
| Old simple/default on regenerated old-semantics graphs | CODEX | 0.5000 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/old_simple_20260507T150327Z_smoke_regenerated_retry2` |
| Current promoted `uncertainty_heuristic` on regenerated old-semantics graphs | IMC | 0.5000 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/promoted_uncertainty_old_semantics_20260507T1512_smoke` |
| Current promoted `uncertainty_heuristic` on regenerated old-semantics graphs | CODEX | 0.8750 | 1 | `/banach1/shay/submission_ready_20260428/regression_audit/runs/promoted_uncertainty_old_semantics_20260507T1512_smoke` |

Committed smoke summary files:

- `docs/external_top_models_repro/metrics/imc_codex_regression_smoke_historical_reference.csv`
- `docs/external_top_models_repro/metrics/imc_codex_regression_smoke_regenerated_old_semantics.csv`
- `docs/external_top_models_repro/metrics/promoted_old_semantics_smoke.csv`

These smoke numbers are not final. They prove that the diagnostic commands run and that singleton-removal graph semantics can be tested. Full 10 x 5 runs are still required before using this in the paper.

## Full Promoted Old-Semantics Control

Status as of 2026-05-07: complete.

| Dataset | Model | Splits | AUROC | PR-AUC | Brier | ECE-10 | Missing splits |
|---|---|---:|---:|---:|---:|---:|---:|
| IMC | `uncertainty_heuristic_final` | 50 | 0.7116666667 | 0.6960000000 | 0.2788308026 | 0.3089442694 | 0 |
| CODEX | `uncertainty_heuristic_final` | 50 | 0.7176388889 | 0.7783888889 | 0.3153435459 | 0.3575469597 | 0 |

Summary file:

- `docs/external_top_models_repro/metrics/promoted_old_semantics_full.csv`

Run root:

- `/banach1/shay/submission_ready_20260428/regression_audit/runs/promoted_uncertainty_old_semantics_20260507_full`

Interpretation:

- The old-semantics regenerated graph control is not enough to explain the old-to-current performance reversal.
- The promoted CosMx architecture still does not reproduce the historical simple/default IMC/CODEX dominance.
- The next decisive test is the full historical simple/default run on matched historical and regenerated-old-semantics artifacts.

Implementation notes:

- The first smoke attempt on GPU 0 failed because GPU 0 had about 33.5 GB already in use. Subsequent smoke runs used GPU 1.
- The generic historical script cannot run IMC with `z-normalize` marker sampling because PanCK z-scores include negative values. The IMC diagnostic therefore uses the historical `1_1_fit_model_imc.py`, which applies absolute marker weights.
- Regenerated old-semantics graphs must write labels with historical-compatible shape `(1, 1)`. The preparation script now enforces this.
- The exact historical CODEX script is CPU-heavy in this runtime. A naive repeat-level full run was stopped after one nested-validation fold required 31 minutes. Future full reruns should use split-level jobs and thread caps.

## Reproducible Command

```bash
make audit-imc-codex-regression
```

This prints the graph, mask, split, historical-result, promoted-result, and current-baseline comparison.

## Paper Safety

Safe:

- Say that CosMx-promoted `uncertainty_heuristic` is strong on CosMx and more robust than `subgraph_attention` in batch holdout.
- Say that current same-split IMC/CODEX results do not show SORBET dominance over the strongest baselines.
- Say that the current CosMx-promoted `uncertainty_heuristic` is the best current-code SORBET IMC/CODEX variant tested so far, but it is below Space-GM on IMC and below Augur on CODEX.
- Say that SpaNorm is optional for IMC/CODEX and should only be reported as a matched-split sensitivity branch if it helps.
- Report current same-split baselines only against methods rerun on the same split JSONs.

Not safe:

- Do not claim the current IMC/CODEX promoted-model run represents the older paper SORBET result.
- Do not claim SORBET dominates on IMC/CODEX under the current fair-comparison packet.
- Do not mix historical SORBET results with current baseline results unless the exact same graph files, split JSONs, and seeds are used.
- Do not force SpaNorm into the IMC/CODEX main protocol if it hurts matched-split held-out performance.
