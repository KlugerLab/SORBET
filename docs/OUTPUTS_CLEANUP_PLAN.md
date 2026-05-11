# Outputs Cleanup Plan

Generated: 2026-04-28 UTC

## Rule

Do not delete anything from `outputs/` until this plan is reviewed. The only source-of-truth experiment for the 0.8+ CosMx top-model claim is `outputs/model_search_10x5_docker`.

## Classification Key

- `source-of-truth`: required for the official final top-model result.
- `useful comparison`: keep available for baselines, split provenance, or reviewer context.
- `obsolete but keep`: older exploratory work; not used for final claims but useful for traceability.
- `safe-to-archive`: can be moved to cold storage after review; do not delete immediately.
- `unknown`: needs owner review before archive/delete.

## Top-Level Inventory

| Path | Size | Classification | Reason / proposed action |
|---|---:|---|---|
| `outputs/model_search_10x5_docker` | 489G | source-of-truth | Primary external top-model run; keep online until submission is complete. |
| `outputs/baselines_vs_sorbet` | 157G | useful comparison | Split source for the top-model run and baseline comparison material; keep. |
| `outputs/codex_learning_external` | 19G | useful comparison | External dataset comparison output; keep until figure/table requirements are settled. |
| `outputs/imc_learning_external` | 1.2G | useful comparison | IMC external comparison output; keep. |
| `outputs/baselines_vs_sorbet_joe_cytocommunity` | 164M | useful comparison | Baseline comparison provenance; keep. |
| `outputs/hpo_vs_fixed` | 204M | useful comparison | HPO versus fixed-config comparison; keep for methods/context. |
| `outputs/best_combo_experiment` | 73M | useful comparison | Earlier high-performing configuration comparison; keep. |
| `outputs/diff_hpo_vs_fixed` | 26M | useful comparison | Differential preprocessing and HPO comparison; keep for protocol discussion. |
| `outputs/diff_preprocessing_comparison` | 20M | useful comparison | Useful for preprocessing risk discussion; keep. |
| `outputs/master_experiment_89` | 11M | useful comparison | Master experiment summary context; keep. |
| `outputs/three_model_10x5` | 5.1M | useful comparison | 10 x 5 comparison surface; keep until final tables are fixed. |
| `outputs/scvi_50_100_experiment` | 5.7M | useful comparison | scVI comparison context; keep. |
| `outputs/mnn_experiment` | 1.7M | useful comparison | Normalization comparison context; keep. |
| `outputs/regularization_experiment` | 3.0M | useful comparison | Regularization context; keep. |
| `outputs/baselines_vs_sorbet_all_datasets_logs` | 5.4M | useful comparison | Logs for multi-dataset baselines; keep while additional dataset tables are checked. |
| `outputs/four_methods_comparison_experiment` | 2.2M | obsolete but keep | Exploratory methods comparison; not final top-model evidence. |
| `outputs/five_methods_plus_multiscale_experiment` | 2.1M | obsolete but keep | Exploratory multiscale comparison; not final evidence. |
| `outputs/pdcd1_variants_experiment` | 1.8M | obsolete but keep | PDCD1 exploratory variants; keep for traceability only. |
| `outputs/spanorm_variations` | 1.8M | obsolete but keep | Normalization exploration; not final evidence. |
| `outputs/optimization_experiments` | 2.9M | obsolete but keep | Optimization exploration; not final evidence. |
| `outputs/cosmx_training` | 22M | obsolete but keep | Legacy CosMx training output; keep until manuscript figure lineage is resolved. |
| `outputs/scvi_embedding_experiment` | 764K | obsolete but keep | scVI embedding exploration; keep if any figure uses it. |
| `outputs/binary_stratified_s100b_pdcd1_experiment` | 992K | obsolete but keep | Older stratified S100B/PDCD1 experiment. |
| `outputs/compare_marker_sets` | 120K | obsolete but keep | Marker-set exploration; not final evidence. |
| `outputs/cosmx_learned_agg_test` | 60K | obsolete but keep | Small learned aggregation test. |
| `outputs/cosmx_training_novae_test` | 32K | obsolete but keep | Small Novae test. |
| `outputs/scvi_latent_experiment` | 12K | obsolete but keep | Small scVI latent test. |
| `outputs/model_search_10x5` | 16K | safe-to-archive | Incomplete/non-Docker model-search output; archive after review. |
| `outputs/experiment_logs` | 8K | safe-to-archive | Legacy root logs; archive after review. |
| `outputs/imc_codex_external_logs` | 636K | safe-to-archive | Logs only; archive after external dataset status is confirmed. |
| `outputs/preprocessing_discovery` | 3.8M | unknown | Needs owner review; may be exploratory or linked to a figure. |
| `outputs/learned_aggregators_full` | 3.9M | unknown | Needs owner review; may overlap with final model family story. |
| `outputs/joe_three_plus_three` | 3.7M | unknown | Needs owner review; provenance unclear from local docs. |
| `outputs/sublabel_classweight_experiment` | 4.4M | unknown | Needs owner review before archive. |

Root-level `outputs/*.log` and `outputs/*nohup.log` files are generally `safe-to-archive` after confirming their corresponding experiment directories are preserved or intentionally archived.

## Source-Of-Truth Keep List

Keep online:

- `outputs/model_search_10x5_docker/final_summary.csv`
- `outputs/model_search_10x5_docker/selected_configs_summary.csv`
- `outputs/model_search_10x5_docker/manifest.json`
- `outputs/model_search_10x5_docker/reproduction_bundle/`
- `outputs/model_search_10x5_docker/repeat_{0..9}/data_split*.json`
- `outputs/model_search_10x5_docker/repeat_{0..9}/perf/{subgraph_attention_final,uncertainty_heuristic_final,dispersion_shrinkage_final}/`

Large intermediate directories under `outputs/model_search_10x5_docker/_subgraphs_tmp` are not needed for the small tracked provenance package, but keep them until the paper is submitted or the raw metric JSONs and graph/mask hashes are independently backed up.

## Proposed Archive Order

1. Archive root-level logs and `outputs/model_search_10x5` after review.
2. Archive small obsolete exploratory directories after confirming no figure/table references them.
3. Archive large comparison outputs only after `docs/FIGURE_DELIVERABLES_STATUS.md` is complete.
4. Keep `outputs/model_search_10x5_docker` online through submission and review response.

## Cleanup Executed 2026-05-11

The review gate above has now been acted on for local disk hygiene. Non-primary local output directories were moved to:

- `/banach1/shay/SORBET_submission_cleanup_20260511/outputs`

Kept locally:

- `outputs/model_search_10x5_docker`
- `outputs/model_search_10x5_docker_batch_holdout_20260428T102100Z`
- `outputs/submission_ready_artifacts_20260428`

No unique legacy result directory was irreversibly deleted in this pass. The cleanup intent was to remove local clutter while preserving future access to old experiments in cold storage.

Manifest:

- `docs/external_top_models_repro/manifests/submission_cleanup_20260511.csv`
