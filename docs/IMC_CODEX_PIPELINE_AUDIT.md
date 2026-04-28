# IMC/CODEX Pipeline Audit

Generated: 2026-04-28 UTC

## Finding

The IMC and CODEX pipelines are intentionally different from the CosMx final model pipeline in preprocessing and normalization.

Reference scripts inspected:

- `/banach1/joe/share/SORBET/scripts/imc_run_perf.sh`
- `/banach1/joe/share/SORBET/scripts/codex_run_perf.sh`
- `/banach1/joe/share/SORBET/0_preprocess_imc_nsclc.py`
- `/banach1/joe/share/SORBET/0_preprocess_codex_crc.py`
- `/banach1/joe/share/SORBET/1_1_fit_model_imc.py`
- `/banach1/joe/share/SORBET/scripts/imc_run_combined.sh`
- `/banach1/joe/share/SORBET/2_1_fit_combined_model.py`
- `/banach1/joe/share/SORBET/2_2_sample_predictions.py`

## Dataset-Specific Choices

| Dataset | Raw source | Graph construction | Mask marker | Final promoted normalization | Reference evidence |
|---|---|---|---|---|---|
| CosMx melanoma | processed CosMx expression/metadata/polygons | graph TMA FOVs with MNN-derived features available | `Mean.S100B` | `spanorm_to_range` for official top-model benchmark | source-of-truth top-model packet |
| IMC NSCLC | `data/IMC/raw_data/DCB`, `data/IMC/raw_data/NDB` | raw neighbor lists in each ROI CSV | `Cell_148Nd_PANCK` | `z-normalize` | `imc_run_perf.sh` sets `NORM_ARG="z-normalize"` |
| CODEX CRC | `data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` | approximate spatial-neighbor graph from `X:X`, `Y:Y` | `Cytokeratin` | `to-range` | `codex_run_perf.sh` sets `NORM_ARG="to-range"` |

Both historical preprocessing scripts create `log_normalize`, `total_count`, `z-normalize`, and `to-range` keys. The run scripts determine which key is used by the paper protocol.

## Correction Made

The promoted other-dataset command surface now follows the reference pipeline:

- IMC: `--normalization_key z-normalize`
- CODEX: `--normalization_key to-range`

The earlier regenerated promoted transfer run that used `spanorm_to_range` for both IMC and CODEX is superseded. It remains useful only as a sensitivity result, not as the paper-aligned final other-dataset result.

## Explainability Policy

Explainability runs must use the same dataset-specific graph, mask, and normalization settings as the corrected promoted evaluation:

- CosMx explainability: S100B fixed mask plus `spanorm_to_range`
- IMC explainability: PanCK mask plus `z-normalize`
- CODEX explainability: Cytokeratin mask plus `to-range`

Cell-location artifacts are regenerated from raw inputs:

- IMC locations from raw ROI CSV coordinate columns.
- CODEX locations from raw `X:X`, `Y:Y` columns. The reference CODEX location script is not copied because the checked-in version calls undefined symbols.
- CosMx polygons from raw polygon CSVs.

Combined explainability models train on all graphs for embedding/IDWS/visualization only and must not be reported as held-out performance.

Execution status:

- Promoted IMC/CODEX 10 x 5 runs completed with the corrected normalization keys.
- Promoted explainability completed for CosMx, IMC, and CODEX.
- CODEX IDWS uses the chunked Euclidean implementation in `SORBET/reasoning/cell_niche_significance.py` to avoid an otherwise very large all-pairs temporary tensor.
- Artifact manifest: `docs/external_top_models_repro/manifests/promoted_explainability_artifacts.csv`
