# Leakage And Protocol Audit

Generated: 2026-04-28 UTC

## Scope

This audit covers the source-of-truth external top-model run:

- `outputs/model_search_10x5_docker`

It also records the separate batch holdout run:

- `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`

## Final Stage Uses `data_split_no_val.json`

Status: pass.

Evidence:

- `docs/external_top_models_repro/manifests/final_command_audit.json`
- `scripts/run_baseline_export_perf.py` selects `data_split_no_val.json` when `--no_validation` is present.
- `make validate-submission-artifacts` validates every `repeat_{0..9}/data_split_no_val.json`.

All final top-model commands include:

- `--fixed_config`
- `--no_validation`
- `--splits 0,1,2,3,4`

## Train/Test Graph Separation

Status: pass for stored split JSONs.

The validator checks that for every repeat and fold:

- `data_split.json` train, validation, and test sets are disjoint.
- `data_split_no_val.json` train equals `train U val` from `data_split.json`.
- `data_split_no_val.json` test equals the original test fold.
- no-validation train and test sets are disjoint.
- each repeat's test folds partition the same 47-graph universe.

Command:

```bash
make validate-submission-artifacts
```

## Validation/Rescore Numbers Are Not Final Metrics

Status: pass in documentation and command surface.

The final paper-safe metric source is:

- `outputs/model_search_10x5_docker/final_summary.csv`
- `docs/external_top_models_repro/metrics/final_summary.csv`

The validation/rescore `0.8223` value is selection-stage evidence for `dispersion_shrinkage`, not the final held-out benchmark. The final held-out top score is `subgraph_attention_final = 0.8126666667`.

## Fixed Masks Before Fold Subsetting

Status: caveat, not an obvious label leak.

Final top-model runs used:

- `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256 `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`

The mask was generated before fold subsetting and covers all 47 graphs. This is not a fold-local preprocessing pipeline. However, the local audit indicates the mask extraction is deterministic and per graph: it derives subgraphs from each graph's own S100B values and topology, not from response labels or cross-graph statistics. The paper should describe this as a fixed precomputed mask dependency and avoid implying fold-local mask generation.

## No Stochastic Anchors In Final Top-Model Runs

Status: pass.

Evidence:

- `docs/external_top_models_repro/manifests/final_command_audit.json`
- `any_use_stochastic_anchors = false`
- `all_use_fixed_mask = true`
- `all_use_no_validation = true`

## Batch Leakage / Batch Claims

Status: no batch-isolated claim should be made from the official 10 x 5 metric.

Facts:

- The source-of-truth 10 x 5 CV run mixes `run_5612` and `run_5619` across folds.
- It is a final held-out graph-level CV benchmark, not a cross-batch holdout benchmark.
- No source-of-truth batch-holdout metric files existed in `outputs/model_search_10x5_docker`.

Separate batch holdout was run on 2026-04-28:

| Family | Train | Test | Test graphs | Test positives | Graph AUROC | Graph PR-AUC |
|---|---|---|---:|---:|---:|---:|
| `subgraph_attention` | `run_5612` | `run_5619` | 22 | 9 | 0.6752136752 | 0.7538645088 |
| `uncertainty_heuristic` | `run_5612` | `run_5619` | 22 | 9 | 0.7435897436 | 0.7106227106 |
| `dispersion_shrinkage` | `run_5612` | `run_5619` | 22 | 9 | 0.7264957265 | 0.8240740741 |

Summary file:

- `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv`

Interpretation:

- Report these as separate robustness results.
- Do not use them to replace the official final 10 x 5 metric unless a future decision explicitly changes the benchmark definition.
- The batch holdout results are lower than the best 10 x 5 AUROC, so cross-batch generalization should be described cautiously.

## Remaining Protocol Caveats

- The run depends on a dirty external repo state documented in `outputs/model_search_10x5_docker/reproduction_bundle/git_state/`.
- The copied split JSONs are required for exact reproduction and do not regenerate from the current splitter.
- GPU determinism is not bitwise guaranteed because PyTorch Geometric warns that `scatter_reduce_cuda` lacks a deterministic implementation.
- Exact reviewer-specific protocol commitments are blocked until the writeup/review commit is accessible.
