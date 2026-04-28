PYTHON ?= python
SUBMISSION_OUTPUT_ROOT ?= outputs/model_search_10x5_docker
BATCH_HOLDOUT_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_batch_holdout_$(shell date -u +%Y%m%dT%H%M%SZ)
REPRO_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_repro_$(shell date -u +%Y%m%dT%H%M%SZ)
SUBMISSION_STAGE_ROOT ?= /banach1/joe/submission_ready_20260428
REGENERATED_ARTIFACT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/regenerated
OTHER_DATASETS_OUTPUT_ROOT ?= $(SUBMISSION_STAGE_ROOT)/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_$(shell date -u +%Y%m%dT%H%M%SZ)
PROMOTED_FAMILY ?= uncertainty_heuristic

.PHONY: validate-submission-artifacts summarize-top-models reproduce-top-models inventory-all-references inventory-shared-assets regenerate-dataset-artifacts validate-other-dataset-inputs validate-regenerated-artifacts run-other-datasets run-promoted-other-datasets run-promoted-other-datasets-smoke run-promoted-other-datasets-full summarize-other-datasets summarize-promoted-other-datasets generate-paper-figures regenerate-figures submission-audit batch-holdout-top-models reviewer-ablation-status

validate-submission-artifacts:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)

summarize-top-models:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT) --summarize-only

reproduce-top-models:
	$(PYTHON) scripts/submission_command_surface.py reproduce-top-models --output-root $(REPRO_OUTPUT_ROOT)

run-other-datasets:
	$(PYTHON) scripts/submission_command_surface.py run-other-datasets --output-root $(OTHER_DATASETS_OUTPUT_ROOT) --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --family $(PROMOTED_FAMILY)

run-promoted-other-datasets: run-other-datasets

run-promoted-other-datasets-smoke:
	$(PYTHON) scripts/submission_command_surface.py run-other-datasets --smoke --output-root $(OTHER_DATASETS_OUTPUT_ROOT)_smoke --artifact-root $(REGENERATED_ARTIFACT_ROOT) --stage-root $(SUBMISSION_STAGE_ROOT) --family $(PROMOTED_FAMILY)

run-promoted-other-datasets-full: run-other-datasets

summarize-other-datasets:
	$(PYTHON) scripts/summarize_other_dataset_results.py

summarize-promoted-other-datasets: summarize-other-datasets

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
	$(PYTHON) scripts/summarize_other_dataset_results.py
	$(PYTHON) scripts/validate_other_dataset_inputs.py --scope raw --write-manifest docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv
	$(PYTHON) scripts/submission_command_surface.py submission-audit

batch-holdout-top-models:
	$(PYTHON) scripts/run_top_model_batch_holdout.py --output-root $(BATCH_HOLDOUT_OUTPUT_ROOT) --dry-run
