PYTHON ?= python
SUBMISSION_OUTPUT_ROOT ?= outputs/model_search_10x5_docker
BATCH_HOLDOUT_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_batch_holdout_$(shell date -u +%Y%m%dT%H%M%SZ)
REPRO_OUTPUT_ROOT ?= outputs/model_search_10x5_docker_repro_$(shell date -u +%Y%m%dT%H%M%SZ)
OTHER_DATASETS_OUTPUT_ROOT ?= outputs/submission_uncertainty_heuristic_other_datasets_$(shell date -u +%Y%m%dT%H%M%SZ)
PROMOTED_FAMILY ?= uncertainty_heuristic

.PHONY: validate-submission-artifacts summarize-top-models reproduce-top-models run-other-datasets run-promoted-other-datasets summarize-other-datasets summarize-promoted-other-datasets generate-paper-figures regenerate-figures submission-audit batch-holdout-top-models inventory-shared-assets reviewer-ablation-status

validate-submission-artifacts:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)

summarize-top-models:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT) --summarize-only

reproduce-top-models:
	$(PYTHON) scripts/submission_command_surface.py reproduce-top-models --output-root $(REPRO_OUTPUT_ROOT)

run-other-datasets:
	$(PYTHON) scripts/submission_command_surface.py run-other-datasets --output-root $(OTHER_DATASETS_OUTPUT_ROOT) --family $(PROMOTED_FAMILY)

run-promoted-other-datasets: run-other-datasets

summarize-other-datasets:
	$(PYTHON) scripts/summarize_other_dataset_results.py

summarize-promoted-other-datasets: summarize-other-datasets

inventory-shared-assets:
	$(PYTHON) scripts/inventory_shared_assets.py --write-doc docs/SHARED_STORAGE_ASSET_INVENTORY.md

reviewer-ablation-status:
	@printf '%s\n' 'See docs/REVIEWER_ABLATION_STATUS.md'

generate-paper-figures:
	$(PYTHON) scripts/submission_command_surface.py generate-paper-figures

regenerate-figures: generate-paper-figures

submission-audit:
	$(PYTHON) scripts/validate_submission_artifacts.py --output-root $(SUBMISSION_OUTPUT_ROOT)
	$(PYTHON) scripts/summarize_other_dataset_results.py
	$(PYTHON) scripts/submission_command_surface.py submission-audit

batch-holdout-top-models:
	$(PYTHON) scripts/run_top_model_batch_holdout.py --output-root $(BATCH_HOLDOUT_OUTPUT_ROOT) --dry-run
