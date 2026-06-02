PYTHON ?= python
SUBMISSION_OUTPUT_ROOT ?= outputs/model_search_10x5_docker
BATCH_HOLDOUT_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_batch_holdout_$(shell date -u +%Y%m%dT%H%M%SZ)
REPRO_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_repro_$(shell date -u +%Y%m%dT%H%M%SZ)
SUBMISSION_STAGE_ROOT ?= /banach1/shay/submission_ready_20260428
REGENERATED_ARTIFACT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/regenerated
OTHER_DATASETS_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_$(shell date -u +%Y%m%dT%H%M%SZ)
PROMOTED_OTHER_DATASETS_RESULT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001
EXPLAINABILITY_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001
EXPLAINABILITY_DATASETS ?= cosmx imc codex
FAITHFUL_EXPLAINABILITY_ROOT ?= $(SUBMISSION_STAGE_ROOT)/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001
FAITHFUL_CPS_BY_DATASET_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/model_faithful_cps_by_dataset_20260516_001
FAITHFUL_EXPLAINABILITY_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/model_faithful_cps_by_dataset_summary_20260516.csv
FAITHFUL_EXPLAINABILITY_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/model_faithful_explainability_by_dataset_artifacts_20260516.csv
FIGURE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/paper_figures/promoted_uncertainty_heuristic_$(shell date -u +%Y%m%dT%H%M%SZ)
PROMOTED_FIGURE_PACKET_ROOT ?= $(SUBMISSION_STAGE_ROOT)/paper_figures/promoted_uncertainty_heuristic_20260525T_policyclean_001
NATURE_FIGURE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/nature_ready_figures/promoted_uncertainty_heuristic_$(shell date -u +%Y%m%dT%H%M%SZ)
NATURE_FIGURE_MANIFEST ?= docs/external_top_models_repro/manifests/nature_ready_figure_manifest_20260521.csv
NATURE_FIGURE_QA ?= docs/external_top_models_repro/manifests/nature_ready_figure_qa_20260521.csv
FAITHFUL_FIGURE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/nature_ready_figures/promoted_uncertainty_heuristic_faithful_$(shell date -u +%Y%m%dT%H%M%SZ)
FAITHFUL_FIGURE_LAYOUT_SPEC ?= docs/external_top_models_repro/manifests/faithful_figure_layout_spec_20260521.csv
FAITHFUL_FIGURE_MANIFEST ?= docs/external_top_models_repro/manifests/faithful_nature_figure_manifest_20260521.csv
FAITHFUL_FIGURE_QA ?= docs/external_top_models_repro/manifests/faithful_nature_figure_qa_20260521.csv
FIGURE_POLICY_QA ?= docs/external_top_models_repro/manifests/faithful_nature_figure_policy_qa_20260521.csv
FAITHFUL_SCHEMATIC_DIR ?= assets/faithful_schematics
MANUSCRIPT_SOURCE_FIGURE_DIR ?= assets/manuscript_source_figures
PCA_PROPENSITY_CACHE_NPZ ?= assets/explainability_cache/cosmx_pca_propensity.npz
SCHEMATIC_FORCE_FLAG := $(if $(filter 1 true yes,$(FORCE)),--force,)
WRITEUP_IMAGE_ROOT ?= /home/shay/SORBET_writeup_rev/Wrteup/images
SYNC_WRITEUP_EXECUTE_FLAG := $(if $(filter 1 true yes,$(EXECUTE)),--execute,)
SPARSE_CCA_MARKER_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/sparse_cca_marker_prioritization_current
SPARSE_CCA_MARKER_COMMAND_LOG ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_commands_20260521.csv
SPARSE_CCA_MARKER_COMBINED_COMMAND_LOG ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_combined_commands_20260521.csv
SPARSE_CCA_MARKER_PARALLEL_COMMAND_LOG ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_parallel_commands_20260525.csv
SPARSE_CCA_MARKER_LOCAL_MORAN_COMMAND_LOG ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_local_moran_commands_20260521.csv
SPARSE_CCA_MARKER_SUBSET_COMMAND_LOG ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_marker_subset_commands_20260521.csv
SPARSE_CCA_MARKER_STATUS ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_status_20260521.csv
SPARSE_CCA_MARKER_QA ?= docs/external_top_models_repro/manifests/sparse_cca_marker_prioritization_qa_20260521.csv
SPARSE_CCA_DOCKER_IMAGE ?= sorbet:latest
SPARSE_CCA_PYTHON := $(if $(SPARSE_CCA_DOCKER_IMAGE),docker run --rm --gpus all --shm-size=16g --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/matplotlib -e XDG_CACHE_HOME=/tmp/.cache -e NUMBA_CACHE_DIR=/tmp/numba-cache -v $(CURDIR):/workspace -v $(CURDIR):$(CURDIR) -v /banach1:/banach1 -w /workspace $(SPARSE_CCA_DOCKER_IMAGE) python,PYTHONPATH=$(CURDIR) $(PYTHON))
SPARSE_CCA_COMBINED_ARGS ?=
SPARSE_CCA_PARALLEL_ARGS ?=
SPARSE_CCA_LOCAL_MORAN_ARGS ?=
SPARSE_CCA_MARKER_SUBSET_ARGS ?=
COSMX_GRAPH_ROOT ?= /banach1/shay/CosMx_graphs
CELL_TYPING_H5AD_5612 ?= /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_1.h5ad
CELL_TYPING_H5AD_5619 ?= /banach1/shay/cosmx_cell_typing_notebook/adata_combined_fovs_scvi_2.h5ad
TCN_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/tcn_cne_max_cps_$(shell date -u +%Y%m%dT%H%M%SZ)
TCN_IDWS_THRESH ?= 0.5
TCN_Q_THRESHOLD ?= 0.05
TCN_DOCKER_IMAGE ?= sorbet:latest
TCN_CHOSEN_P ?= 3.0
TCN_IDWS_ANCHOR_MODE ?= cne_max
TCN_PRECOMPUTED_SCORES_NPZ ?=
TCN_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/tcn_cne_max_cps_summary_20260514.csv
TCN_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/tcn_cne_max_cps_artifacts_20260514.csv
TCN_MODEL_FAITHFUL_CPS_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/model_faithful_cps_20260516_001
TCN_MODEL_FAITHFUL_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/tcn_model_faithful_cps_$(shell date -u +%Y%m%dT%H%M%SZ)
TCN_MODEL_FAITHFUL_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/tcn_model_faithful_cps_summary_20260516.csv
TCN_MODEL_FAITHFUL_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/tcn_model_faithful_cps_artifacts_20260516.csv
TCELL_ACTIVATION_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/tcell_activation_model_faithful_cps_20260516_001
TCELL_ACTIVATION_SMOKE_OUTPUT_ROOT ?= $(TCELL_ACTIVATION_OUTPUT_ROOT)_smoke
TCELL_ACTIVATION_SCORES_NPZ ?= $(FAITHFUL_CPS_BY_DATASET_ROOT)/cosmx/attribution_weighted_idws_scores.npz
TCELL_ACTIVATION_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/tcell_activation_recovery_summary_20260516.csv
TCELL_ACTIVATION_TESTS_CSV ?= docs/external_top_models_repro/metrics/tcell_activation_recovery_tests_20260516.csv
TCELL_ACTIVATION_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/tcell_activation_recovery_artifacts_20260516.csv
TCELL_STYLE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/tcell_style_biology_imc_codex_20260517_002
TCELL_STYLE_PANEL_ROOT ?= $(SUBMISSION_STAGE_ROOT)/paper_figures/tcell_style_biology_20260517_002
TCELL_STYLE_IMC_METADATA ?= data/IMC/373Cohort1_IMCPanel1_all_data-AllCutpoints.txt
TCELL_STYLE_CODEX_METADATA ?= /banach1/joe/projects/SORBET/data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv
TCELL_STYLE_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_summary_20260517.csv
TCELL_STYLE_TESTS_CSV ?= docs/external_top_models_repro/metrics/tcell_style_biology_imc_codex_tests_20260517.csv
TCELL_STYLE_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/tcell_style_biology_imc_codex_artifacts_20260517.csv
TCELL_STYLE_PANEL_MANIFEST ?= docs/external_top_models_repro/manifests/tcell_style_biology_panel_artifacts_20260517.csv
FAITHFUL_CPS_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/model_faithful_cps_$(shell date -u +%Y%m%dT%H%M%SZ)
FAITHFUL_CPS_DOCKER_IMAGE ?= sorbet:latest
FAITHFUL_CPS_IG_STEPS ?= 24
FAITHFUL_CPS_BASELINE ?= zero
FAITHFUL_CPS_RANDOM_TRIALS ?= 5
FAITHFUL_CPS_SUMMARY_CSV ?= docs/external_top_models_repro/metrics/model_faithful_cps_summary_20260516.csv
FAITHFUL_CPS_ARTIFACT_MANIFEST ?= docs/external_top_models_repro/manifests/model_faithful_cps_artifacts_20260516.csv
IDWS_P_SELECTION_ROOT ?= $(SUBMISSION_STAGE_ROOT)/downstream_runs/idws_p_selection_$(shell date -u +%Y%m%dT%H%M%SZ)
IDWS_P_VALUES ?= 0.5 1 2 3 4 5 10
IDWS_P_TIE_TOLERANCE ?= 0.005
IDWS_P_SELECTION_METRICS ?= docs/external_top_models_repro/metrics/idws_p_selection_metrics_20260513.csv
IDWS_P_SELECTION_DISTRIBUTION ?= docs/external_top_models_repro/metrics/idws_p_cell_distribution_20260513.csv
IDWS_P_SELECTION_SUMMARY ?= docs/external_top_models_repro/manifests/idws_p_selection_summary_20260513.json
BASELINE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/baseline_runs/submission_baselines_same_splits_20260429_001
BASELINE_DATASETS ?= imc codex
BASELINE_METHODS ?= citrus augur spacegm
BASELINE_AUGUR_WORKERS ?= 1
BASELINE_AUGUR_SUBSAMPLE_SIZE ?= 20
BASELINE_AUGUR_N_SUBSAMPLES ?= 50
BASELINE_AUGUR_N_TREES ?= 1000
BASELINE_SPACEGM_NUM_ITERATIONS ?= 50
BASELINE_SPACEGM_NUM_EVAL_ITERATIONS ?= 10
BASELINE_CYTOCOMMUNITY_EPOCHS ?= 100
BASELINE_SMOKE_AUGUR_SUBSAMPLE_SIZE ?= 5
BASELINE_SMOKE_AUGUR_N_SUBSAMPLES ?= 2
BASELINE_SMOKE_AUGUR_N_TREES ?= 25
BASELINE_SMOKE_SPACEGM_NUM_ITERATIONS ?= 2
BASELINE_SMOKE_SPACEGM_NUM_EVAL_ITERATIONS ?= 1
BASELINE_SMOKE_CYTOCOMMUNITY_EPOCHS ?= 2
BASELINE_SUMMARY_EXTRA ?=
BASELINE_DOCKER_IMAGE ?=
BASELINE_PYTHON := $(if $(BASELINE_DOCKER_IMAGE),docker run --rm --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba -v $(CURDIR):/workspace -v /banach1:/banach1 --workdir /workspace $(BASELINE_DOCKER_IMAGE) python,$(PYTHON))
REVIEWER_ABLATION_MASK_ROOT ?= $(SUBMISSION_STAGE_ROOT)/reviewer_ablation_masks
REVIEWER_ABLATION_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/reviewer_ablation_runs/promoted_uncertainty_heuristic_ablation_$(shell date -u +%Y%m%dT%H%M%SZ)
REVIEWER_ABLATION_SUMMARY_ROOT ?= $(SUBMISSION_STAGE_ROOT)/reviewer_ablation_runs
REVIEWER_ABLATION_DATASETS ?= imc codex
REVIEWER_ABLATION_ARGS ?=
REVIEWER_ABLATION_SUMMARY ?= docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv
REVIEWER_ABLATION_IMC_MARKER ?= Cell_148Nd_PANCK
REVIEWER_ABLATION_CODEX_MARKER ?= Cytokeratin
REVIEWER_ABLATION_IMC_ALT_MARKER ?= Cell_170Er_CD3
REVIEWER_ABLATION_CODEX_ALT_MARKER ?= CD45
REVIEWER_ABLATION_SENSITIVITY_K_LOW ?= 5
REVIEWER_ABLATION_SENSITIVITY_K_HIGH ?= 15
REVIEWER_ABLATION_SENSITIVITY_MS_LOW ?= 25
REVIEWER_ABLATION_SENSITIVITY_MS_HIGH ?= 100
REVIEWER_ABLATION_SENSITIVITY_OVERLAP ?= 2
OPERATING_POINT_PER_SPLIT ?= docs/external_top_models_repro/metrics/operating_point_metrics_per_split_20260518.csv
OPERATING_POINT_SUMMARY ?= docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv
SUBGRAPH_OVERLAP_PER_GRAPH ?= docs/external_top_models_repro/metrics/subgraph_mask_overlap_per_graph_20260518.csv
SUBGRAPH_OVERLAP_SUMMARY ?= docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv
EFFECT_SIZE_SUMMARY ?= docs/external_top_models_repro/metrics/effect_size_summary_20260518.csv
EFFECT_SIZE_MANIFEST ?= docs/external_top_models_repro/manifests/effect_size_artifacts_20260518.csv
WRITEUP_TEX ?= /home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex
WRITEUP_FIGURE_MANIFEST ?= docs/external_top_models_repro/manifests/writeup_figure_paths_20260518.csv
REGRESSION_DOCKER_IMAGE ?= sorbet:latest
REGRESSION_ARTIFACT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/regression_audit/artifacts
REGRESSION_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/regression_audit/runs/old_simple_$(shell date -u +%Y%m%dT%H%M%SZ)
REGRESSION_EXISTING_OUTPUT_ROOT ?=
REGRESSION_SPLITS ?=
REGRESSION_REPEATS ?=
REGRESSION_THREADS_PER_WORKER ?=
REGRESSION_SPLIT_JOBS ?=
SORBET_VARIANT_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/other_dataset_runs/submission_sorbet_variant_rescue_$(shell date -u +%Y%m%dT%H%M%SZ)
SORBET_VARIANT_SPLIT_SOURCE_ROOT ?= $(PROMOTED_OTHER_DATASETS_RESULT_ROOT)
SORBET_VARIANT_DATASETS ?= imc codex
SORBET_VARIANT_VARIANTS ?= historical_simple_fixed_mask historical_simple_stochastic historical_simple_dynamic_resampling
SORBET_VARIANT_REPEATS ?=
SORBET_VARIANT_SPLITS ?=
PROMOTED_FAMILY ?= uncertainty_heuristic
GPUS ?= 0
MAX_PARALLEL ?= 1
EXECUTE ?=
RESUME ?=
DRY_RUN ?=
ALLOW_EXISTING ?=
EXECUTE_FLAG := $(if $(EXECUTE),--execute,)
RESUME_FLAG := $(if $(RESUME),--resume,)
DRY_RUN_FLAG := $(if $(DRY_RUN),--dry-run,)
ALLOW_EXISTING_FLAG := $(if $(ALLOW_EXISTING),--allow-existing,)
TCN_PRECOMPUTED_SCORES_ARG := $(if $(TCN_PRECOMPUTED_SCORES_NPZ),--precomputed-scores-npz $(TCN_PRECOMPUTED_SCORES_NPZ),)

.PHONY: validate-submission-artifacts summarize-top-models reproduce-top-models audit-cosmx-graph-source audit-cosmx-graph-pipeline audit-imc-codex-regression prepare-imc-codex-regression-artifacts run-imc-codex-regression-smoke run-imc-codex-regression-full summarize-imc-codex-regression run-imc-codex-sorbet-variants-smoke run-imc-codex-sorbet-variants-full inventory-all-references inventory-shared-assets regenerate-dataset-artifacts validate-other-dataset-inputs validate-regenerated-artifacts run-other-datasets run-promoted-other-datasets run-promoted-other-datasets-smoke run-promoted-other-datasets-full summarize-other-datasets summarize-promoted-other-datasets run-promoted-explainability run-model-faithful-explainability-smoke run-model-faithful-explainability validate-cell-typing-inputs select-idws-p run-tcn-analysis summarize-tcn-analysis run-tcn-analysis-model-faithful summarize-tcn-analysis-model-faithful run-tcell-activation-recovery-smoke run-tcell-activation-recovery run-tcell-style-biology-smoke run-tcell-style-biology assemble-tcell-panel run-model-faithful-cps-smoke run-model-faithful-cps run-submission-baselines-smoke run-submission-baselines-full summarize-submission-baselines create-reviewer-ablation-masks create-reviewer-ablation-sensitivity-masks run-reviewer-ablation-smoke run-reviewer-ablation-full run-reviewer-ablation-core-full run-reviewer-ablation-sensitivity-full run-reviewer-ablation-whole-graph-smoke run-reviewer-ablation-whole-graph-full run-reviewer-ablation-permutation-smoke run-reviewer-ablation-permutation-full run-reviewer-ablation-readout-mean-smoke run-reviewer-ablation-readout-mean-full run-reviewer-ablation-readout-max-smoke run-reviewer-ablation-readout-max-full run-reviewer-ablation-k-low-full run-reviewer-ablation-k-high-full run-reviewer-ablation-ms-low-full run-reviewer-ablation-ms-high-full run-reviewer-ablation-overlap-full run-reviewer-ablation-marker-alt-full summarize-reviewer-ablations summarize-operating-point-metrics summarize-subgraph-overlap collect-effect-size-artifacts validate-writeup-figure-paths inventory-writeup-figures generate-paper-figures assemble-nature-figures qa-nature-figures assemble-faithful-main-figures assemble-faithful-supplement-figures assemble-marker-prioritization-figure qa-faithful-figures validate-figure-policy sync-writeup-figures submission-figure-qa run-sparse-cca-combined run-sparse-cca-combined-parallel summarize-sparse-cca-marker-programs run-sparse-cca-local-moran run-scca-marker-subset-performance qa-marker-prioritization regenerate-figures submission-audit batch-holdout-top-models reviewer-ablation-status

validate-submission-artifacts:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)

summarize-top-models:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT) --summarize-only

reproduce-top-models:
	$(PYTHON) scripts/submission_command_surface.py reproduce-top-models --output-root $(REPRO_OUTPUT_ROOT)

audit-cosmx-graph-source:
	$(PYTHON) scripts/audit/verify_cosmx_graph_source.py

audit-cosmx-graph-pipeline:
	$(PYTHON) scripts/audit/cosmx_graph_generation_pipeline_audit.py

audit-imc-codex-regression:
	$(PYTHON) scripts/audit/imc_codex_regression_audit.py

prepare-imc-codex-regression-artifacts:
	docker run --rm --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/matplotlib -e XDG_CACHE_HOME=/tmp/.cache -e NUMBA_CACHE_DIR=/tmp/numba-cache -v $(CURDIR):/workspace -v /banach1:/banach1 -w /workspace $(REGRESSION_DOCKER_IMAGE) python scripts/prepare_imc_codex_regression_artifacts.py --regenerated-root $(REGENERATED_ARTIFACT_ROOT) --output-root $(REGRESSION_ARTIFACT_ROOT) --allow-existing

run-imc-codex-regression-smoke:
	$(PYTHON) scripts/run_imc_codex_regression_experiments.py --smoke --artifact-root $(REGRESSION_ARTIFACT_ROOT) --output-root $(REGRESSION_OUTPUT_ROOT)_smoke --docker-image $(REGRESSION_DOCKER_IMAGE) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(if $(REGRESSION_THREADS_PER_WORKER),--threads-per-worker $(REGRESSION_THREADS_PER_WORKER),) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-imc-codex-regression-full:
	$(PYTHON) scripts/run_imc_codex_regression_experiments.py --artifact-root $(REGRESSION_ARTIFACT_ROOT) --output-root $(REGRESSION_OUTPUT_ROOT) --docker-image $(REGRESSION_DOCKER_IMAGE) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(if $(REGRESSION_REPEATS),--repeats $(REGRESSION_REPEATS),) $(if $(REGRESSION_SPLITS),--splits $(REGRESSION_SPLITS),) $(if $(REGRESSION_SPLIT_JOBS),--split-jobs,) $(if $(REGRESSION_THREADS_PER_WORKER),--threads-per-worker $(REGRESSION_THREADS_PER_WORKER),) $(EXECUTE_FLAG) $(RESUME_FLAG)

summarize-imc-codex-regression:
	$(PYTHON) scripts/summarize_imc_codex_regression_results.py --root $(if $(REGRESSION_EXISTING_OUTPUT_ROOT),$(REGRESSION_EXISTING_OUTPUT_ROOT),$(REGRESSION_OUTPUT_ROOT))

run-imc-codex-sorbet-variants-smoke:
	$(PYTHON) scripts/run_imc_codex_sorbet_variants.py --smoke --output-root $(SORBET_VARIANT_OUTPUT_ROOT)_smoke --artifact-root $(REGENERATED_ARTIFACT_ROOT) --split-source-root $(SORBET_VARIANT_SPLIT_SOURCE_ROOT) --datasets $(SORBET_VARIANT_DATASETS) --variants $(SORBET_VARIANT_VARIANTS) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-imc-codex-sorbet-variants-full:
	$(PYTHON) scripts/run_imc_codex_sorbet_variants.py --output-root $(SORBET_VARIANT_OUTPUT_ROOT) --artifact-root $(REGENERATED_ARTIFACT_ROOT) --split-source-root $(SORBET_VARIANT_SPLIT_SOURCE_ROOT) --datasets $(SORBET_VARIANT_DATASETS) --variants $(SORBET_VARIANT_VARIANTS) $(if $(SORBET_VARIANT_REPEATS),--repeats $(SORBET_VARIANT_REPEATS),) $(if $(SORBET_VARIANT_SPLITS),--splits $(SORBET_VARIANT_SPLITS),) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-other-datasets:
	$(PYTHON) scripts/run_promoted_other_datasets.py --output-root $(OTHER_DATASETS_OUTPUT_ROOT) --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --family $(PROMOTED_FAMILY) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-promoted-other-datasets: run-other-datasets

run-promoted-other-datasets-smoke:
	$(PYTHON) scripts/run_promoted_other_datasets.py --smoke --output-root $(OTHER_DATASETS_OUTPUT_ROOT)_smoke --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --family $(PROMOTED_FAMILY) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-promoted-other-datasets-full: run-other-datasets

summarize-other-datasets:
	$(PYTHON) scripts/summarize_other_dataset_results.py --dataset-root imc=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/imc --dataset-root codex=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/codex

summarize-promoted-other-datasets:
	$(PYTHON) scripts/summarize_other_dataset_results.py --dataset-root imc=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/imc --dataset-root codex=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/codex

run-promoted-explainability:
	$(PYTHON) scripts/run_promoted_explainability.py --output-root $(EXPLAINABILITY_OUTPUT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --datasets $(EXPLAINABILITY_DATASETS) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-model-faithful-explainability-smoke:
	$(PYTHON) scripts/run_model_faithful_explainability.py --source-explainability-root $(EXPLAINABILITY_OUTPUT_ROOT) --cps-root $(FAITHFUL_CPS_BY_DATASET_ROOT)_smoke --output-root $(FAITHFUL_EXPLAINABILITY_ROOT)_smoke --datasets $(EXPLAINABILITY_DATASETS) --max-subgraphs 5 --ig-steps 8 --random-trials 2 --skip-plots $(EXECUTE_FLAG) $(RESUME_FLAG)

run-model-faithful-explainability:
	$(PYTHON) scripts/run_model_faithful_explainability.py --source-explainability-root $(EXPLAINABILITY_OUTPUT_ROOT) --cps-root $(FAITHFUL_CPS_BY_DATASET_ROOT) --output-root $(FAITHFUL_EXPLAINABILITY_ROOT) --datasets $(EXPLAINABILITY_DATASETS) --write-summary $(FAITHFUL_EXPLAINABILITY_SUMMARY_CSV) --write-manifest $(FAITHFUL_EXPLAINABILITY_ARTIFACT_MANIFEST) $(EXECUTE_FLAG) $(RESUME_FLAG)

validate-cell-typing-inputs:
	$(PYTHON) scripts/validate_cell_typing_inputs.py --dataset cosmx --h5ad 5612=$(CELL_TYPING_H5AD_5612) --h5ad 5619=$(CELL_TYPING_H5AD_5619) --graphs-dir $(COSMX_GRAPH_ROOT) --cell-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/cell_embeddings.npz --allow-extra-h5ad-fovs --allow-missing-embedding-cell-types --write-manifest docs/external_top_models_repro/manifests/cosmx_cell_typing_inputs_20260513.csv

select-idws-p:
	$(PYTHON) scripts/select_idws_p.py --cell-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/cell_embeddings.npz --subgraph-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/sg_embeddings.npz --output-dir $(IDWS_P_SELECTION_ROOT) --p-values $(IDWS_P_VALUES) --default-p 2.0 --tie-tolerance $(IDWS_P_TIE_TOLERANCE) --n-pcs 10 --distance euclidean --idws-threshold $(TCN_IDWS_THRESH) --write-metrics $(IDWS_P_SELECTION_METRICS) --write-distribution $(IDWS_P_SELECTION_DISTRIBUTION) --write-summary $(IDWS_P_SELECTION_SUMMARY)

run-tcn-analysis:
	docker run --rm --gpus all --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba -v $(CURDIR):/workspace -v /banach1:/banach1 -w /workspace $(TCN_DOCKER_IMAGE) python scripts/4_tcn_analysis_combined_script.py --from-raw --mode all --outdir $(TCN_OUTPUT_ROOT)/figures --cache-dir $(TCN_OUTPUT_ROOT)/cache --h5ad-5612 $(CELL_TYPING_H5AD_5612) --h5ad-5619 $(CELL_TYPING_H5AD_5619) --cell-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/cell_embeddings.npz --subgraph-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/sg_embeddings.npz $(TCN_PRECOMPUTED_SCORES_ARG) --graphs-dir $(COSMX_GRAPH_ROOT) --marker-data-key non_normalized --chosen-p $(TCN_CHOSEN_P) --idws-anchor-mode $(TCN_IDWS_ANCHOR_MODE) --cell-types Mal,T.CD8,T.CD4,T.cell,B.cell,Macrophage,CAF --q-threshold $(TCN_Q_THRESHOLD) --idws-thresh $(TCN_IDWS_THRESH) --min-cells 100 --min-patients 10

summarize-tcn-analysis:
	$(PYTHON) scripts/summarize_tcn_run.py --run-root $(TCN_OUTPUT_ROOT) --chosen-p $(TCN_CHOSEN_P) --idws-threshold $(TCN_IDWS_THRESH) --write-summary $(TCN_SUMMARY_CSV) --write-manifest $(TCN_ARTIFACT_MANIFEST)

run-tcn-analysis-model-faithful:
	$(MAKE) run-tcn-analysis TCN_OUTPUT_ROOT=$(TCN_MODEL_FAITHFUL_OUTPUT_ROOT) TCN_PRECOMPUTED_SCORES_NPZ=$(TCN_MODEL_FAITHFUL_CPS_ROOT)/attribution_weighted_idws_scores.npz TCN_IDWS_ANCHOR_MODE=model_se

summarize-tcn-analysis-model-faithful:
	$(MAKE) summarize-tcn-analysis TCN_OUTPUT_ROOT=$(TCN_MODEL_FAITHFUL_OUTPUT_ROOT) TCN_SUMMARY_CSV=$(TCN_MODEL_FAITHFUL_SUMMARY_CSV) TCN_ARTIFACT_MANIFEST=$(TCN_MODEL_FAITHFUL_ARTIFACT_MANIFEST)

run-tcell-activation-recovery-smoke:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) scripts/run_tcell_activation_recovery.py --graphs-dir $(COSMX_GRAPH_ROOT) --scores-npz $(TCELL_ACTIVATION_SCORES_NPZ) --h5ad 5612=$(CELL_TYPING_H5AD_5612) --h5ad 5619=$(CELL_TYPING_H5AD_5619) --output-root $(TCELL_ACTIVATION_SMOKE_OUTPUT_ROOT) --marker-data-key non_normalized --max-centers-per-graph 25 --n-bootstrap 100 $(DRY_RUN_FLAG) $(ALLOW_EXISTING_FLAG)

run-tcell-activation-recovery:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) scripts/run_tcell_activation_recovery.py --graphs-dir $(COSMX_GRAPH_ROOT) --scores-npz $(TCELL_ACTIVATION_SCORES_NPZ) --h5ad 5612=$(CELL_TYPING_H5AD_5612) --h5ad 5619=$(CELL_TYPING_H5AD_5619) --output-root $(TCELL_ACTIVATION_OUTPUT_ROOT) --marker-data-key non_normalized --write-summary-csv $(TCELL_ACTIVATION_SUMMARY_CSV) --write-tests-csv $(TCELL_ACTIVATION_TESTS_CSV) --write-manifest $(TCELL_ACTIVATION_ARTIFACT_MANIFEST) $(DRY_RUN_FLAG) $(ALLOW_EXISTING_FLAG)

run-tcell-style-biology-smoke:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) scripts/run_tcell_style_biology.py --output-root $(TCELL_STYLE_OUTPUT_ROOT)_smoke --regenerated-root $(REGENERATED_ARTIFACT_ROOT) --cps-root $(FAITHFUL_CPS_BY_DATASET_ROOT) --imc-metadata $(TCELL_STYLE_IMC_METADATA) --codex-metadata $(TCELL_STYLE_CODEX_METADATA) --imc-exposure-quantile 0.75 --max-centers-per-graph 25 --n-bootstrap 100 $(DRY_RUN_FLAG) $(ALLOW_EXISTING_FLAG)

run-tcell-style-biology:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) scripts/run_tcell_style_biology.py --output-root $(TCELL_STYLE_OUTPUT_ROOT) --regenerated-root $(REGENERATED_ARTIFACT_ROOT) --cps-root $(FAITHFUL_CPS_BY_DATASET_ROOT) --imc-metadata $(TCELL_STYLE_IMC_METADATA) --codex-metadata $(TCELL_STYLE_CODEX_METADATA) --imc-exposure-quantile 0.75 --write-summary-csv $(TCELL_STYLE_SUMMARY_CSV) --write-tests-csv $(TCELL_STYLE_TESTS_CSV) --write-manifest $(TCELL_STYLE_ARTIFACT_MANIFEST) $(DRY_RUN_FLAG) $(ALLOW_EXISTING_FLAG)

assemble-tcell-panel:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) scripts/assemble_tcell_biology_panel.py --cosmx-root $(TCELL_ACTIVATION_OUTPUT_ROOT) --other-root $(TCELL_STYLE_OUTPUT_ROOT) --output-root $(TCELL_STYLE_PANEL_ROOT) --write-manifest $(TCELL_STYLE_PANEL_MANIFEST) $(DRY_RUN_FLAG)

run-model-faithful-cps-smoke:
	docker run --rm --gpus all --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba -v $(CURDIR):/workspace -v /banach1:/banach1 -w /workspace $(FAITHFUL_CPS_DOCKER_IMAGE) python scripts/run_model_faithful_cps_attribution.py --model-root $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/models/combined --subgraphs-dir $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/_subgraphs_tmp --cell-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/cell_embeddings.npz --subgraph-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/sg_embeddings.npz --output-root $(FAITHFUL_CPS_OUTPUT_ROOT)_smoke --ig-steps 8 --baseline $(FAITHFUL_CPS_BASELINE) --max-subgraphs 5 --random-trials 2

run-model-faithful-cps:
	docker run --rm --gpus all --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba -v $(CURDIR):/workspace -v /banach1:/banach1 -w /workspace $(FAITHFUL_CPS_DOCKER_IMAGE) python scripts/run_model_faithful_cps_attribution.py --model-root $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/models/combined --subgraphs-dir $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/_subgraphs_tmp --cell-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/cell_embeddings.npz --subgraph-embedding-npz $(EXPLAINABILITY_OUTPUT_ROOT)/cosmx/sg_embeddings.npz --output-root $(FAITHFUL_CPS_OUTPUT_ROOT) --ig-steps $(FAITHFUL_CPS_IG_STEPS) --baseline $(FAITHFUL_CPS_BASELINE) --random-trials $(FAITHFUL_CPS_RANDOM_TRIALS) --write-summary $(FAITHFUL_CPS_SUMMARY_CSV) --write-manifest $(FAITHFUL_CPS_ARTIFACT_MANIFEST)

run-submission-baselines-smoke:
	$(BASELINE_PYTHON) scripts/run_submission_baselines_same_splits.py --smoke --output-root $(BASELINE_OUTPUT_ROOT)_smoke --datasets $(BASELINE_DATASETS) --methods $(BASELINE_METHODS) --augur-workers $(BASELINE_AUGUR_WORKERS) --augur-subsample-size $(BASELINE_SMOKE_AUGUR_SUBSAMPLE_SIZE) --augur-n-subsamples $(BASELINE_SMOKE_AUGUR_N_SUBSAMPLES) --augur-n-trees $(BASELINE_SMOKE_AUGUR_N_TREES) --spacegm-num-iterations $(BASELINE_SMOKE_SPACEGM_NUM_ITERATIONS) --spacegm-num-eval-iterations $(BASELINE_SMOKE_SPACEGM_NUM_EVAL_ITERATIONS) --cytocommunity-epochs $(BASELINE_SMOKE_CYTOCOMMUNITY_EPOCHS) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-submission-baselines-full:
	$(BASELINE_PYTHON) scripts/run_submission_baselines_same_splits.py --output-root $(BASELINE_OUTPUT_ROOT) --datasets $(BASELINE_DATASETS) --methods $(BASELINE_METHODS) --augur-workers $(BASELINE_AUGUR_WORKERS) --augur-subsample-size $(BASELINE_AUGUR_SUBSAMPLE_SIZE) --augur-n-subsamples $(BASELINE_AUGUR_N_SUBSAMPLES) --augur-n-trees $(BASELINE_AUGUR_N_TREES) --spacegm-num-iterations $(BASELINE_SPACEGM_NUM_ITERATIONS) --spacegm-num-eval-iterations $(BASELINE_SPACEGM_NUM_EVAL_ITERATIONS) --cytocommunity-epochs $(BASELINE_CYTOCOMMUNITY_EPOCHS) $(EXECUTE_FLAG) $(RESUME_FLAG)

summarize-submission-baselines:
	$(PYTHON) scripts/summarize_submission_baselines.py --root $(BASELINE_OUTPUT_ROOT) $(BASELINE_SUMMARY_EXTRA)

create-reviewer-ablation-masks:
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind whole_graph --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/whole_graph.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_whole_graph_imc_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind whole_graph --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/whole_graph.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_whole_graph_codex_20260518.csv --allow-existing

create-reviewer-ablation-sensitivity-masks:
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_MARKER) --k $(REVIEWER_ABLATION_SENSITIVITY_K_LOW) --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_MARKER) --k $(REVIEWER_ABLATION_SENSITIVITY_K_LOW) --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_MARKER) --k $(REVIEWER_ABLATION_SENSITIVITY_K_HIGH) --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_MARKER) --k $(REVIEWER_ABLATION_SENSITIVITY_K_HIGH) --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_MARKER) --k 10 --minimum-size $(REVIEWER_ABLATION_SENSITIVITY_MS_LOW) --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_MARKER) --k 10 --minimum-size $(REVIEWER_ABLATION_SENSITIVITY_MS_LOW) --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_MARKER) --k 10 --minimum-size $(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH) --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_MARKER) --k 10 --minimum-size $(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH) --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_MARKER) --k 10 --minimum-size 50 --overlap $(REVIEWER_ABLATION_SENSITIVITY_OVERLAP) --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms50_o$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP).p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_overlap$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_MARKER) --k 10 --minimum-size 50 --overlap $(REVIEWER_ABLATION_SENSITIVITY_OVERLAP) --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms50_o$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP).p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_overlap$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP)_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/IMC/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_IMC_ALT_MARKER) --k 10 --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_alt_marker_k10_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_imc_alt_marker_20260518.csv --allow-existing
	$(PYTHON) scripts/create_ablation_masks.py --graphs-dir $(REGENERATED_ARTIFACT_ROOT)/CODEX/graphs --kind microenvironment --marker $(REVIEWER_ABLATION_CODEX_ALT_MARKER) --k 10 --minimum-size 50 --overlap 0 --output $(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_alt_marker_k10_ms50_o0.p --manifest docs/external_top_models_repro/manifests/reviewer_ablation_codex_alt_marker_20260518.csv --allow-existing

run-reviewer-ablation-smoke:
	$(PYTHON) scripts/run_promoted_other_datasets.py --smoke --output-root $(REVIEWER_ABLATION_OUTPUT_ROOT)_smoke --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --split-source-root $(PROMOTED_OTHER_DATASETS_RESULT_ROOT) --family $(PROMOTED_FAMILY) --datasets $(REVIEWER_ABLATION_DATASETS) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(REVIEWER_ABLATION_ARGS) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-reviewer-ablation-full:
	$(PYTHON) scripts/run_promoted_other_datasets.py --output-root $(REVIEWER_ABLATION_OUTPUT_ROOT) --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --split-source-root $(PROMOTED_OTHER_DATASETS_RESULT_ROOT) --family $(PROMOTED_FAMILY) --datasets $(REVIEWER_ABLATION_DATASETS) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(REVIEWER_ABLATION_ARGS) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-reviewer-ablation-core-full:
	$(MAKE) run-reviewer-ablation-whole-graph-full
	$(MAKE) run-reviewer-ablation-permutation-full
	$(MAKE) run-reviewer-ablation-readout-mean-full
	$(MAKE) run-reviewer-ablation-readout-max-full

run-reviewer-ablation-sensitivity-full:
	$(MAKE) run-reviewer-ablation-k-low-full
	$(MAKE) run-reviewer-ablation-k-high-full
	$(MAKE) run-reviewer-ablation-ms-low-full
	$(MAKE) run-reviewer-ablation-ms-high-full
	$(MAKE) run-reviewer-ablation-overlap-full
	$(MAKE) run-reviewer-ablation-marker-alt-full

run-reviewer-ablation-whole-graph-smoke: create-reviewer-ablation-masks
	$(MAKE) run-reviewer-ablation-smoke REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_whole_graph REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_whole_graph --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/whole_graph.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/whole_graph.p"

run-reviewer-ablation-whole-graph-full: create-reviewer-ablation-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_whole_graph REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_whole_graph --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/whole_graph.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/whole_graph.p"

run-reviewer-ablation-permutation-smoke:
	$(MAKE) run-reviewer-ablation-smoke REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_permuted_labels REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_permuted_labels --permute-labels graph"

run-reviewer-ablation-permutation-full:
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_permuted_labels REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_permuted_labels --permute-labels graph"

run-reviewer-ablation-readout-mean-smoke:
	$(MAKE) run-reviewer-ablation-smoke REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_readout_mean REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_readout_global_mean --pooling-fn global_mean"

run-reviewer-ablation-readout-mean-full:
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_readout_mean REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_readout_global_mean --pooling-fn global_mean"

run-reviewer-ablation-readout-max-smoke:
	$(MAKE) run-reviewer-ablation-smoke REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_readout_max REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_readout_global_max --pooling-fn global_max"

run-reviewer-ablation-readout-max-full:
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_readout_max REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_readout_global_max --pooling-fn global_max"

run-reviewer-ablation-k-low-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW) REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW) --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_ms50_o0.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_LOW)_ms50_o0.p"

run-reviewer-ablation-k-high-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH) REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH) --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_ms50_o0.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k$(REVIEWER_ABLATION_SENSITIVITY_K_HIGH)_ms50_o0.p"

run-reviewer-ablation-ms-low-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW) REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW) --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_o0.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_LOW)_o0.p"

run-reviewer-ablation-ms-high-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH) REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH) --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_o0.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms$(REVIEWER_ABLATION_SENSITIVITY_MS_HIGH)_o0.p"

run-reviewer-ablation-overlap-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_overlap$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP) REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_overlap$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP) --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_k10_ms50_o$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP).p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_k10_ms50_o$(REVIEWER_ABLATION_SENSITIVITY_OVERLAP).p"

run-reviewer-ablation-marker-alt-full: create-reviewer-ablation-sensitivity-masks
	$(MAKE) run-reviewer-ablation-full REVIEWER_ABLATION_OUTPUT_ROOT=$(REVIEWER_ABLATION_OUTPUT_ROOT)_marker_alt REVIEWER_ABLATION_ARGS="--output-dirname uncertainty_heuristic_marker_alt --mask-override imc=$(REVIEWER_ABLATION_MASK_ROOT)/IMC/microenvironment_alt_marker_k10_ms50_o0.p --mask-override codex=$(REVIEWER_ABLATION_MASK_ROOT)/CODEX/microenvironment_alt_marker_k10_ms50_o0.p"

summarize-reviewer-ablations:
	$(PYTHON) scripts/summarize_reviewer_ablation_runs.py --root $(REVIEWER_ABLATION_SUMMARY_ROOT) --output $(REVIEWER_ABLATION_SUMMARY)

summarize-operating-point-metrics:
	$(PYTHON) scripts/compute_operating_point_metrics.py --per-split-output $(OPERATING_POINT_PER_SPLIT) --summary-output $(OPERATING_POINT_SUMMARY)

summarize-subgraph-overlap:
	$(PYTHON) scripts/summarize_subgraph_mask_overlap.py --per-graph-output $(SUBGRAPH_OVERLAP_PER_GRAPH) --summary-output $(SUBGRAPH_OVERLAP_SUMMARY)

collect-effect-size-artifacts:
	$(PYTHON) scripts/collect_effect_size_artifacts.py --summary-output $(EFFECT_SIZE_SUMMARY) --manifest-output $(EFFECT_SIZE_MANIFEST)

validate-writeup-figure-paths:
	$(PYTHON) scripts/validate_writeup_figure_paths.py --tex $(WRITEUP_TEX) --output $(WRITEUP_FIGURE_MANIFEST)

inventory-writeup-figures:
	$(PYTHON) scripts/inventory_writeup_figures.py --tex $(WRITEUP_TEX) --output $(FAITHFUL_FIGURE_LAYOUT_SPEC)

inventory-all-references:
	$(PYTHON) scripts/inventory_submission_references.py --write-doc docs/SHARED_STORAGE_ASSET_INVENTORY.md

inventory-shared-assets: inventory-all-references

regenerate-dataset-artifacts:
	$(PYTHON) scripts/submission_command_surface.py regenerate-dataset-artifacts --artifact-root $(REGENERATED_ARTIFACT_ROOT)

validate-other-dataset-inputs:
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope raw --write-manifest docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv

validate-regenerated-artifacts:
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope regenerated --artifact-root $(REGENERATED_ARTIFACT_ROOT) --write-manifest docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv

reviewer-ablation-status:
	$(PYTHON) scripts/compute_operating_point_metrics.py --per-split-output $(OPERATING_POINT_PER_SPLIT) --summary-output $(OPERATING_POINT_SUMMARY)
	$(PYTHON) scripts/summarize_subgraph_mask_overlap.py --per-graph-output $(SUBGRAPH_OVERLAP_PER_GRAPH) --summary-output $(SUBGRAPH_OVERLAP_SUMMARY)
	$(PYTHON) scripts/collect_effect_size_artifacts.py --summary-output $(EFFECT_SIZE_SUMMARY) --manifest-output $(EFFECT_SIZE_MANIFEST)
	$(PYTHON) scripts/validate_writeup_figure_paths.py --tex $(WRITEUP_TEX) --output $(WRITEUP_FIGURE_MANIFEST)
	$(PYTHON) scripts/summarize_reviewer_ablation_runs.py --root $(REVIEWER_ABLATION_SUMMARY_ROOT) --output $(REVIEWER_ABLATION_SUMMARY)
	@printf '%s\n' 'See docs/REVIEWER_ABLATION_STATUS.md'

generate-paper-figures:
	$(PYTHON) scripts/assemble_promoted_figure_packet.py --output-root $(FIGURE_OUTPUT_ROOT) --explainability-root $(FAITHFUL_EXPLAINABILITY_ROOT) --embedding-plot-root $(EXPLAINABILITY_OUTPUT_ROOT)

assemble-nature-figures:
	$(PYTHON) scripts/assemble_nature_ready_figures.py --output-root $(NATURE_FIGURE_OUTPUT_ROOT) --repo-manifest $(NATURE_FIGURE_MANIFEST) $(ALLOW_EXISTING_FLAG)

qa-nature-figures:
	$(PYTHON) scripts/validate_nature_figures.py --manifest $(NATURE_FIGURE_MANIFEST) --output $(NATURE_FIGURE_QA)

assemble-faithful-main-figures: inventory-writeup-figures
	$(PYTHON) scripts/assemble_faithful_figures.py --figure-set main --output-root $(FAITHFUL_FIGURE_OUTPUT_ROOT) --layout-spec $(FAITHFUL_FIGURE_LAYOUT_SPEC) --figure-packet $(PROMOTED_FIGURE_PACKET_ROOT) --repo-manifest $(FAITHFUL_FIGURE_MANIFEST) $(DRY_RUN_FLAG) $(ALLOW_EXISTING_FLAG)

assemble-faithful-supplement-figures: inventory-writeup-figures
	$(PYTHON) scripts/assemble_faithful_figures.py --figure-set supplement --output-root $(FAITHFUL_FIGURE_OUTPUT_ROOT) --layout-spec $(FAITHFUL_FIGURE_LAYOUT_SPEC) --figure-packet $(PROMOTED_FIGURE_PACKET_ROOT) --repo-manifest $(FAITHFUL_FIGURE_MANIFEST) --allow-existing $(DRY_RUN_FLAG)

assemble-marker-prioritization-figure: inventory-writeup-figures
	$(PYTHON) scripts/assemble_faithful_figures.py --figure-set fig5 --output-root $(FAITHFUL_FIGURE_OUTPUT_ROOT) --layout-spec $(FAITHFUL_FIGURE_LAYOUT_SPEC) --figure-packet $(PROMOTED_FIGURE_PACKET_ROOT) --repo-manifest $(FAITHFUL_FIGURE_MANIFEST) --allow-existing $(DRY_RUN_FLAG)

.PHONY: build-pca-propensity-cache extract-faithful-schematics prepare-faithful-figure-assets
build-pca-propensity-cache:
	$(PYTHON) scripts/build_pca_propensity_cache.py --graphs-dir $(COSMX_GRAPH_ROOT) --explainability-run $(FAITHFUL_EXPLAINABILITY_ROOT)/cosmx --output $(PCA_PROPENSITY_CACHE_NPZ)

extract-faithful-schematics:
	$(PYTHON) scripts/extract_faithful_schematics.py --source-dir $(MANUSCRIPT_SOURCE_FIGURE_DIR) --output-dir $(FAITHFUL_SCHEMATIC_DIR) $(SCHEMATIC_FORCE_FLAG)

# Rebuild the two committed figure-asset trees (PCA cache + schematic crops).
# build-pca-propensity-cache needs /banach1 (CosMx graphs + embeddings);
# extract-faithful-schematics is self-contained (vendored source figures).
prepare-faithful-figure-assets: build-pca-propensity-cache extract-faithful-schematics

qa-faithful-figures:
	$(PYTHON) scripts/validate_faithful_figures.py --manifest $(FAITHFUL_FIGURE_MANIFEST) --output $(FAITHFUL_FIGURE_QA)

validate-figure-policy:
	$(PYTHON) scripts/validate_figure_policy.py --manifest $(FAITHFUL_FIGURE_MANIFEST) --output $(FIGURE_POLICY_QA) --require-final

sync-writeup-figures:
	$(PYTHON) scripts/sync_writeup_figures.py --manifest $(FAITHFUL_FIGURE_MANIFEST) --writeup-image-root $(WRITEUP_IMAGE_ROOT) $(SYNC_WRITEUP_EXECUTE_FLAG)

submission-figure-qa: assemble-faithful-main-figures assemble-faithful-supplement-figures qa-faithful-figures validate-figure-policy validate-writeup-figure-paths

run-sparse-cca-combined:
	$(SPARSE_CCA_PYTHON) scripts/run_sparse_cca_marker_prioritization.py combined --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --command-log $(SPARSE_CCA_MARKER_COMBINED_COMMAND_LOG) $(EXECUTE_FLAG) $(RESUME_FLAG) $(SPARSE_CCA_COMBINED_ARGS)

run-sparse-cca-combined-parallel:
	$(PYTHON) scripts/run_sparse_cca_parallel_jobs.py --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --command-log $(SPARSE_CCA_MARKER_PARALLEL_COMMAND_LOG) --docker-image $(SPARSE_CCA_DOCKER_IMAGE) --gpus $(GPUS) --max-parallel $(MAX_PARALLEL) $(EXECUTE_FLAG) $(RESUME_FLAG) $(SPARSE_CCA_PARALLEL_ARGS)

summarize-sparse-cca-marker-programs:
	$(SPARSE_CCA_PYTHON) scripts/summarize_sparse_cca_marker_programs.py --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT)
	$(SPARSE_CCA_PYTHON) scripts/run_sparse_cca_marker_prioritization.py summarize --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --summary-output $(SPARSE_CCA_MARKER_STATUS)

run-sparse-cca-local-moran:
	$(SPARSE_CCA_PYTHON) scripts/run_sparse_cca_marker_prioritization.py local-moran --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --command-log $(SPARSE_CCA_MARKER_LOCAL_MORAN_COMMAND_LOG) $(EXECUTE_FLAG) $(SPARSE_CCA_LOCAL_MORAN_ARGS)

run-scca-marker-subset-performance:
	$(SPARSE_CCA_PYTHON) scripts/run_sparse_cca_marker_prioritization.py marker-subset-performance --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --command-log $(SPARSE_CCA_MARKER_SUBSET_COMMAND_LOG) $(EXECUTE_FLAG) $(SPARSE_CCA_MARKER_SUBSET_ARGS)

qa-marker-prioritization:
	$(PYTHON) scripts/validate_marker_prioritization.py --output-root $(SPARSE_CCA_MARKER_OUTPUT_ROOT) --output $(SPARSE_CCA_MARKER_QA)

regenerate-figures: generate-paper-figures assemble-faithful-main-figures assemble-faithful-supplement-figures qa-faithful-figures

submission-audit:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)
	$(PYTHON) scripts/audit/verify_cosmx_graph_source.py
	$(PYTHON) scripts/summarize_other_dataset_results.py --dataset-root imc=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/imc --dataset-root codex=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/codex
	$(PYTHON) scripts/compute_operating_point_metrics.py --per-split-output $(OPERATING_POINT_PER_SPLIT) --summary-output $(OPERATING_POINT_SUMMARY)
	$(PYTHON) scripts/summarize_subgraph_mask_overlap.py --per-graph-output $(SUBGRAPH_OVERLAP_PER_GRAPH) --summary-output $(SUBGRAPH_OVERLAP_SUMMARY)
	$(PYTHON) scripts/collect_effect_size_artifacts.py --summary-output $(EFFECT_SIZE_SUMMARY) --manifest-output $(EFFECT_SIZE_MANIFEST)
	$(PYTHON) scripts/validate_writeup_figure_paths.py --tex $(WRITEUP_TEX) --output $(WRITEUP_FIGURE_MANIFEST)
	$(PYTHON) scripts/summarize_reviewer_ablation_runs.py --root $(REVIEWER_ABLATION_SUMMARY_ROOT) --output $(REVIEWER_ABLATION_SUMMARY)
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope raw --write-manifest docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope regenerated --artifact-root $(REGENERATED_ARTIFACT_ROOT) --write-manifest docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv
	$(PYTHON) scripts/submission_command_surface.py submission-audit

batch-holdout-top-models:
	$(PYTHON) scripts/run_top_model_batch_holdout.py --output-root $(BATCH_HOLDOUT_OUTPUT_ROOT) --dry-run
