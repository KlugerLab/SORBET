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
BASELINE_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/baseline_runs/submission_baselines_same_splits_20260429_001
BASELINE_DATASETS ?= imc codex
BASELINE_METHODS ?= citrus augur spacegm
BASELINE_AUGUR_WORKERS ?= 1
BASELINE_AUGUR_SUBSAMPLE_SIZE ?= 20
BASELINE_AUGUR_N_SUBSAMPLES ?= 50
BASELINE_AUGUR_N_TREES ?= 1000
BASELINE_SPACEGM_NUM_ITERATIONS ?= 50
BASELINE_SPACEGM_NUM_EVAL_ITERATIONS ?= 10
BASELINE_SMOKE_AUGUR_SUBSAMPLE_SIZE ?= 5
BASELINE_SMOKE_AUGUR_N_SUBSAMPLES ?= 2
BASELINE_SMOKE_AUGUR_N_TREES ?= 25
BASELINE_SMOKE_SPACEGM_NUM_ITERATIONS ?= 2
BASELINE_SMOKE_SPACEGM_NUM_EVAL_ITERATIONS ?= 1
BASELINE_SUMMARY_EXTRA ?= --dataset-root cosmx=outputs/baselines_vs_sorbet
BASELINE_DOCKER_IMAGE ?=
BASELINE_PYTHON := $(if $(BASELINE_DOCKER_IMAGE),docker run --rm --user $(shell id -u):$(shell id -g) -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/matplotlib -e NUMBA_CACHE_DIR=/tmp/numba -v $(CURDIR):/workspace -v /banach1:/banach1 --workdir /workspace $(BASELINE_DOCKER_IMAGE) python,$(PYTHON))
PROMOTED_FAMILY ?= uncertainty_heuristic
GPUS ?= 0
MAX_PARALLEL ?= 1
EXECUTE ?=
RESUME ?=
EXECUTE_FLAG := $(if $(EXECUTE),--execute,)
RESUME_FLAG := $(if $(RESUME),--resume,)

.PHONY: validate-submission-artifacts summarize-top-models reproduce-top-models inventory-all-references inventory-shared-assets regenerate-dataset-artifacts validate-other-dataset-inputs validate-regenerated-artifacts run-other-datasets run-promoted-other-datasets run-promoted-other-datasets-smoke run-promoted-other-datasets-full summarize-other-datasets summarize-promoted-other-datasets run-promoted-explainability run-submission-baselines-smoke run-submission-baselines-full summarize-submission-baselines generate-paper-figures regenerate-figures submission-audit batch-holdout-top-models reviewer-ablation-status

validate-submission-artifacts:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)

summarize-top-models:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT) --summarize-only

reproduce-top-models:
	$(PYTHON) scripts/submission_command_surface.py reproduce-top-models --output-root $(REPRO_OUTPUT_ROOT)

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

run-submission-baselines-smoke:
	$(BASELINE_PYTHON) scripts/run_submission_baselines_same_splits.py --smoke --output-root $(BASELINE_OUTPUT_ROOT)_smoke --datasets $(BASELINE_DATASETS) --methods $(BASELINE_METHODS) --augur-workers $(BASELINE_AUGUR_WORKERS) --augur-subsample-size $(BASELINE_SMOKE_AUGUR_SUBSAMPLE_SIZE) --augur-n-subsamples $(BASELINE_SMOKE_AUGUR_N_SUBSAMPLES) --augur-n-trees $(BASELINE_SMOKE_AUGUR_N_TREES) --spacegm-num-iterations $(BASELINE_SMOKE_SPACEGM_NUM_ITERATIONS) --spacegm-num-eval-iterations $(BASELINE_SMOKE_SPACEGM_NUM_EVAL_ITERATIONS) $(EXECUTE_FLAG) $(RESUME_FLAG)

run-submission-baselines-full:
	$(BASELINE_PYTHON) scripts/run_submission_baselines_same_splits.py --output-root $(BASELINE_OUTPUT_ROOT) --datasets $(BASELINE_DATASETS) --methods $(BASELINE_METHODS) --augur-workers $(BASELINE_AUGUR_WORKERS) --augur-subsample-size $(BASELINE_AUGUR_SUBSAMPLE_SIZE) --augur-n-subsamples $(BASELINE_AUGUR_N_SUBSAMPLES) --augur-n-trees $(BASELINE_AUGUR_N_TREES) --spacegm-num-iterations $(BASELINE_SPACEGM_NUM_ITERATIONS) --spacegm-num-eval-iterations $(BASELINE_SPACEGM_NUM_EVAL_ITERATIONS) $(EXECUTE_FLAG) $(RESUME_FLAG)

summarize-submission-baselines:
	$(PYTHON) scripts/summarize_submission_baselines.py --root $(BASELINE_OUTPUT_ROOT) $(BASELINE_SUMMARY_EXTRA)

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
	@printf '%s\n' 'See docs/REVIEWER_ABLATION_STATUS.md'

generate-paper-figures:
	$(PYTHON) scripts/submission_command_surface.py generate-paper-figures

regenerate-figures: generate-paper-figures

submission-audit:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)
	$(PYTHON) scripts/summarize_other_dataset_results.py --dataset-root imc=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/imc --dataset-root codex=$(PROMOTED_OTHER_DATASETS_RESULT_ROOT)/codex
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope raw --write-manifest docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope regenerated --artifact-root $(REGENERATED_ARTIFACT_ROOT) --write-manifest docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv
	$(PYTHON) scripts/submission_command_surface.py submission-audit

batch-holdout-top-models:
	$(PYTHON) scripts/run_top_model_batch_holdout.py --output-root $(BATCH_HOLDOUT_OUTPUT_ROOT) --dry-run
