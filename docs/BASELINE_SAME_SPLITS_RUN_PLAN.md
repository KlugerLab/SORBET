# Baseline Same-Splits Run Plan

Generated: 2026-05-04 UTC

## Goal

Run baseline models with the exact same split JSONs and deterministic seed policy as the promoted SORBET runs. Baseline results are only paper-comparable when they use the same dataset artifacts, split files, repeat/fold seeds, and current known-version baseline command surface.

## Fair-Comparison Policy

- Baseline results may be used in submission-facing tables only when they were generated under this repo's current known-version baseline command surface, or an explicitly versioned replacement, after the promoted SORBET result packet.
- CosMx baseline results must be rerun from `docs/external_top_models_repro/splits`; split compatibility alone is now reference-only evidence.
- IMC and CODEX baseline results must use split JSONs copied from `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001/{imc,codex}`.
- IMC uses regenerated graphs with `z-normalize`.
- CODEX uses regenerated graphs with `to-range`.
- Per split seed is `seed_base + repeat_idx * 100 + split_idx`, with default `seed_base = 42`.
- Smoke runs may use reduced Augur and Space-GM runtime settings, but those smoke metrics are not final paper metrics.
- Full runs keep historical defaults unless explicitly versioned in this document.

## Existing Baseline Inventory

| Dataset | Existing root | Methods found | Split status | Paper-comparable status |
|---|---|---|---|---|
| CosMx | `outputs/baselines_vs_sorbet` | Augur, CITRUS, CytoCommunity, Space-GM | 20/20 split JSONs match official packet | reference only; rerun required under current known-version policy |
| IMC | `outputs/imc_learning_external` | CITRUS | 20/20 split JSONs differ from promoted split packet | obsolete/reference only |
| CODEX | `outputs/codex_learning_external` | CITRUS | 20/20 split JSONs differ from promoted split packet | obsolete/reference only |

These old roots were moved out of active `outputs/` to `/banach1/shay/obsolete_baseline_results_20260504/`; see `docs/OBSOLETE_BASELINE_RESULTS_ARCHIVE_20260504.md`.

## Runtime

Host Python lacks required optional baseline dependencies (`igraph`, `torch`). Use the existing Docker image:

```bash
sorbet:latest
```

The Makefile baseline targets support this with:

```bash
BASELINE_DOCKER_IMAGE=sorbet:latest
```

The Docker wrapper sets `PYTHONPATH=/workspace`, `MPLCONFIGDIR=/tmp/matplotlib`, `PYTHONDONTWRITEBYTECODE=1`, and `NUMBA_CACHE_DIR=/tmp/numba`.

## Output Roots

- Full same-split root: `/banach1/shay/submission_ready_20260428/baseline_runs/submission_baselines_same_splits_20260429_001`
- Smoke root: `/banach1/shay/submission_ready_20260428/baseline_runs/submission_baselines_same_splits_20260429_001_smoke`
- Summary CSV: `docs/external_top_models_repro/metrics/baseline_same_splits_summary.csv`
- Per-split CSV: `docs/external_top_models_repro/metrics/baseline_same_splits_per_split.csv`

## Commands

Dry-run full suite:

```bash
make run-submission-baselines-full BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS="imc codex" BASELINE_METHODS="citrus augur spacegm" BASELINE_AUGUR_WORKERS=4
```

Lightweight smoke for cell-typing baselines:

```bash
make run-submission-baselines-smoke EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS="imc codex" BASELINE_METHODS="augur spacegm" BASELINE_AUGUR_WORKERS=4
```

Full IMC CITRUS, already completed:

```bash
make run-submission-baselines-full EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS=imc BASELINE_METHODS=citrus
```

Full CosMx rerun:

```bash
make run-submission-baselines-full EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS=cosmx BASELINE_METHODS="citrus augur spacegm" BASELINE_AUGUR_WORKERS=4
```

Full remaining IMC/CODEX suite:

```bash
make run-submission-baselines-full EXECUTE=1 RESUME=1 BASELINE_DOCKER_IMAGE=sorbet:latest BASELINE_DATASETS="imc codex" BASELINE_METHODS="citrus augur spacegm" BASELINE_AUGUR_WORKERS=4
```

Summarize available same-split results:

```bash
make summarize-submission-baselines
```

## Runtime Risks

- CODEX CITRUS has a global Ward-linkage precompute over all cells. Its "smoke" is not lightweight because feature precomputation is the dominant cost.
- Augur historical defaults (`n_subsamples=50`, `n_trees=1000`) are expensive. An aborted one-worker IMC smoke showed about 3.3 minutes for one cell type; full 10 x 5 runs should be treated as scheduled jobs.
- Space-GM now passes lightweight smoke after fixing NetworkX node-label validation, but full 50-iteration runs still need scheduled execution.
- CytoCommunity has CosMx historical outputs but no submission runner for IMC/CODEX in this command surface. Implement a runner before claiming IMC/CODEX CytoCommunity baselines.

## Acceptance Criteria

- Split hashes/content match the promoted SORBET split packet for every reported baseline.
- A manifest exists for every dataset run.
- Summary reports expected split count `50/50`.
- Metrics are labeled final only for full historical-default runs, not lightweight smoke.
- Any missing method/dataset pair is listed as a blocker, not silently omitted.
