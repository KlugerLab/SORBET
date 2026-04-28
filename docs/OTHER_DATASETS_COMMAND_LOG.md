# Other Datasets Command Log

Generated: 2026-04-28 UTC

## Command Surface Added

Dry-run command:

```bash
make run-other-datasets
```

Summary command:

```bash
make summarize-other-datasets
```

The run target prints Docker commands and refuses to overwrite an existing output root. It does not execute training by default.

## Fresh Run Status

Fresh promoted-architecture IMC/CODEX runs were not executed in this pass because:

- `data/IMC/graphs` contains 0 `.h5py` files
- `data/CODEX/graphs` contains 0 `.h5py` files
- expected IMC/CODEX subgraph masks are missing locally

## Intended Fresh-Run Template

The command surface uses:

- promoted family: `uncertainty_heuristic`
- top-CV comparator to run manually by setting `PROMOTED_FAMILY=subgraph_attention`
- output root: `outputs/submission_uncertainty_heuristic_other_datasets_<timestamp>`
- script: `scripts/run_baseline_export_perf.py`
- evaluation: 10 repeats x 5 folds, `--no_validation`, fixed selected config

Example dry-runs:

```bash
make run-other-datasets
PROMOTED_FAMILY=subgraph_attention make run-other-datasets
```

## Existing Results Summarized

Existing inherited outputs summarized by:

```bash
python scripts/summarize_other_dataset_results.py
```

Output:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`

These rows are useful context, but they are not fresh promoted-architecture reruns.
