# Other Datasets Command Log

Generated: 2026-04-28 UTC

## Command Surface Added

Raw/reference inventory:

```bash
make inventory-all-references
make validate-other-dataset-inputs
```

Regeneration dry-run:

```bash
make regenerate-dataset-artifacts
```

Promoted-model dry-runs:

```bash
make run-promoted-other-datasets-smoke
make run-promoted-other-datasets-full
```

Summary command:

```bash
make summarize-other-datasets
```

The run targets print Docker commands and refuse to overwrite existing output roots. They do not execute training by default.

## Inputs Found

Raw IMC/CODEX source files are present under `/banach1/joe/projects/SORBET/data`.

Validated manifests:

- `docs/external_top_models_repro/manifests/raw_other_dataset_inputs.csv`
- `docs/external_top_models_repro/manifests/reference_other_dataset_artifacts.csv`

Reference artifacts are validated only as comparison/provenance:

- IMC reference graphs: 29 graphs, 11 positives, 29 features
- CODEX reference graphs: 35 graphs, 17 positives, 56 features
- IMC/CODEX reference masks match their reference graph sets

## Fresh Run Status

Fresh promoted-architecture IMC/CODEX runs were not executed in this pass.

Current blocker:

- `/banach1/joe/submission_ready_20260428/` is not writable by this session.
- local `/home/shay/SORBET` and `/tmp` have about 15 MB free, which is not enough for regenerated graph/mask/training artifacts.

Provide a writable large staging root and rerun with:

```bash
SUBMISSION_STAGE_ROOT=/path/to/writable/submission_ready_20260428 \
REGENERATED_ARTIFACT_ROOT=/path/to/writable/submission_ready_20260428/regenerated \
make regenerate-dataset-artifacts
```

## Intended Regeneration Template

The regeneration command surface uses:

- raw IMC input: `/banach1/joe/projects/SORBET/data/IMC/raw_data`
- raw CODEX input: `/banach1/joe/projects/SORBET/data/CODEX/raw_data`
- regenerated graph root: `$(REGENERATED_ARTIFACT_ROOT)/<dataset>/graphs`
- regenerated mask root: `$(REGENERATED_ARTIFACT_ROOT)/<dataset>/subgraph_masks`
- `spanorm_to_range` generated from regenerated `to-range` features
- dataset-specific masks from `scripts/0_1_preprocess_subgraph_extraction.py`

The reference graphs/masks under `/banach1/joe/projects/SORBET/data` are not used as promoted-model inputs unless regeneration remains impossible and the manuscript labels them as inherited/reference artifacts.

## Intended Fresh-Run Template

The promoted-model command surface uses:

- promoted family: `uncertainty_heuristic`
- top-CV comparator available manually by setting `PROMOTED_FAMILY=subgraph_attention`
- output root: `$(SUBMISSION_STAGE_ROOT)/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_<timestamp>`
- script: `scripts/run_baseline_export_perf.py`
- evaluation: smoke repeat 0 split 0 first, then 10 repeats x 5 folds
- final mode: `--no_validation`
- fixed selected config from `docs/external_top_models_repro/selected_configs/`

Example dry-runs:

```bash
make run-promoted-other-datasets-smoke
make run-promoted-other-datasets-full
PROMOTED_FAMILY=subgraph_attention make run-promoted-other-datasets-smoke
```

## Existing Results Summarized

Existing inherited outputs summarized by:

```bash
python scripts/summarize_other_dataset_results.py
```

Output:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

These rows are useful context, but they are not fresh promoted-architecture reruns.
