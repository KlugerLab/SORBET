# Other Datasets Results

Generated: 2026-04-28 UTC

## Status

Fresh promoted-architecture IMC/CODEX runs are complete for `uncertainty_heuristic_final` using regenerated graph/mask artifacts and dataset-specific normalization. A follow-up top-3 transfer test also ran `subgraph_attention_final` and `dispersion_shrinkage_final` on the same IMC/CODEX splits.

Primary output root:

- `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_dataset_norm_full_001`

Summary CSV:

- `docs/external_top_models_repro/metrics/other_datasets_summary.csv`
- `docs/external_top_models_repro/metrics/top3_other_datasets_fixed_and_stochastic_weak_repeats_20260510.csv`
- `docs/external_top_models_repro/metrics/codex_full_stochastic_top2_20260511.csv`

Baseline same-split status:

- `docs/BASELINE_SAME_SPLITS_RESULTS.md`
- Current final same-split baselines are complete for IMC and CODEX where supported by the baseline runner.
- Existing historical baseline outputs used different splits and are not paper-comparable to the promoted IMC/CODEX runs.

The earlier run at `/banach1/shay/submission_ready_20260428/other_dataset_runs/submission_uncertainty_heuristic_other_datasets_20260428_full_001` used `spanorm_to_range` for IMC/CODEX and is superseded. It should be treated as a sensitivity run, not as the paper-aligned final other-dataset result.

## Corrected Promoted-Model Results

| Dataset | Model | Protocol | Normalization | Splits | Mean AUROC | AUROC SD | Mean PR-AUC | Mean Brier | Mean ECE 10-bin | Missing splits | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | `z-normalize` | 50 | 0.7175000000 | 0.2461854678 | 0.7077777778 | 0.2673626820 | 0.3068733552 | 0 | Complete; supportive but variable |
| CODEX CRC | `uncertainty_heuristic_final` | regenerated artifacts, 10 x 5 graph CV, `--no_validation` | `to-range` | 50 | 0.7298611111 | 0.1877714400 | 0.7824682540 | 0.3020009467 | 0.3474728906 | 0 | Complete; supportive |

Same-split baseline comparison:

| Dataset | Method | Mean AUROC | Mean PR-AUC | Status |
|---|---|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | 0.7175000000 | 0.7077777778 | Best top-3 SORBET transfer variant tested |
| IMC NSCLC | Augur | 0.7616666667 | 0.7690555556 | Same-split baseline |
| IMC NSCLC | CITRUS | 0.6466666667 | 0.6578333333 | Same-split baseline |
| IMC NSCLC | Space-GM | 0.7947222222 | 0.7881111111 | Strongest same-split baseline |
| CODEX CRC | `uncertainty_heuristic_final` | 0.7298611111 | 0.7824682540 | Promoted paper model |
| CODEX CRC | `dispersion_shrinkage_final` | 0.7723611111 | 0.7803928571 | Best top-3 SORBET transfer variant tested |
| CODEX CRC | Augur | 0.8373611111 | 0.8623769841 | Strongest same-split baseline |
| CODEX CRC | Space-GM | 0.6781944444 | 0.7389246032 | Same-split baseline |

Top-3 fixed-config transfer test:

| Dataset | Model | Splits | Mean AUROC | AUROC SD | Mean PR-AUC | Mean Brier | Status |
|---|---|---:|---:|---:|---:|---:|---|
| IMC NSCLC | `uncertainty_heuristic_final` | 50 | 0.7175000000 | 0.2461854678 | 0.7077777778 | 0.2673626820 | Best IMC top-3 transfer model |
| IMC NSCLC | `subgraph_attention_final` | 50 | 0.6375000000 | 0.2203587186 | 0.6083809524 | 0.2445999789 | Complete |
| IMC NSCLC | `dispersion_shrinkage_final` | 50 | 0.6550000000 | 0.1645356966 | 0.5292777778 | 0.2125798531 | Complete |
| CODEX CRC | `uncertainty_heuristic_final` | 50 | 0.7298611111 | 0.1877714400 | 0.7824682540 | 0.3020009467 | Promoted paper model |
| CODEX CRC | `subgraph_attention_final` | 50 | 0.7325000000 | 0.1885716206 | 0.8117460317 | 0.4002664631 | Complete |
| CODEX CRC | `dispersion_shrinkage_final` | 50 | 0.7723611111 | 0.1908171139 | 0.7803928571 | 0.3131973239 | Best CODEX top-3 transfer model |

Stochastic weak-repeat diagnostic:

- Weak repeats were selected from the fixed `subgraph_attention_final` run: IMC repeats 1 and 7; CODEX repeats 5 and 7.
- Stochastic runs used marker-weighted per-split anchor sampling with `n_subgraphs=20`, no unrestricted sampling, and the same split JSONs.
- On these weak repeats, stochastic sampling hurt IMC for all three top models.
- On these weak repeats, stochastic sampling improved CODEX for `subgraph_attention` (+0.1278 AUROC) and `dispersion_shrinkage` (+0.1056 AUROC), but slightly hurt `uncertainty_heuristic` (-0.0153 AUROC).
- This is a targeted diagnostic, not a replacement for the fixed-mask full 10 x 5 results.

Full CODEX stochastic follow-up:

| Dataset | Model | Splits | Mean AUROC | AUROC SD | Mean PR-AUC | Mean Brier | Delta vs fixed |
|---|---|---:|---:|---:|---:|---:|---:|
| CODEX CRC | `subgraph_attention_stochastic` | 50 | 0.7716666667 | 0.1628353083 | 0.8357142857 | 0.4046980217 | +0.0391666667 |
| CODEX CRC | `dispersion_shrinkage_stochastic` | 50 | 0.8156944444 | 0.1677567925 | 0.8454880952 | 0.3331036001 | +0.0433333333 |

Full CODEX stochastic interpretation:

- The weak-repeat CODEX signal replicated in the full 10 x 5 protocol.
- `dispersion_shrinkage_stochastic` is the strongest SORBET CODEX transfer variant tested so far.
- Same-split Augur remains stronger on CODEX: AUROC 0.8373611111, PR-AUC 0.8623769841.
- This supports a dataset-specific CODEX stochastic sensitivity claim, not a universal replacement of the fixed-mask CosMx final protocol.

Regression-rescue status:

- Historical-simple current-code variants did not recover the older IMC/CODEX dominance.
- Dynamic per-epoch resampling with current regenerated graphs produced IMC AUROC 0.4583 and CODEX AUROC 0.5092.
- Dynamic per-epoch resampling with old-semantics regenerated graphs produced IMC AUROC 0.4417 and CODEX AUROC 0.5060.
- Full matrix: `docs/external_top_models_repro/metrics/imc_codex_sorbet_regression_matrix_20260509.csv`.

Interpretation:

- IMC and CODEX can be reported as current same-split transfer results, but not as dominance evidence.
- IMC remains more variable than CODEX and should be reported with dispersion and calibration rather than overclaimed.
- On current fair splits, SORBET is below Space-GM on IMC and below Augur on CODEX.
- These results are separate from the official CosMx 10 x 5 benchmark and do not replace it.

## Regenerated Inputs

Validated manifest:

- `docs/external_top_models_repro/manifests/regenerated_other_dataset_artifacts.csv`

| Dataset | Graphs | Positive graphs | Feature dim | Normalization | Mask | Validation |
|---|---:|---:|---:|---|---|---|
| IMC NSCLC | 29 | 11 | 29 | `z-normalize` | `microenvironment_Cell_148Nd_PANCK_10_50_0.p` | Passed |
| CODEX CRC | 35 | 17 | 56 | `to-range` | `microenvironment_Cytokeratin_10_50_0.p` | Passed |

CosMx fixed-mask regeneration check:

- regenerated mask: `/banach1/shay/submission_ready_20260428/regenerated/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- result: matches official source-of-truth mask

## Explainability Outputs

Promoted explainability root:

- `/banach1/shay/submission_ready_20260428/explainability_runs/promoted_uncertainty_heuristic_dataset_norm_001`

Generated/regenerated:

- CosMx polygons from raw polygon CSVs
- IMC cell locations from raw ROI CSVs
- CODEX cell locations from raw marker/neighborhood CSV
- combined reasoning model per dataset
- cell embeddings, subgraph embeddings, PCA/UMAP embedding plots, IDWS/CPS plots, and per-graph cell/tissue plots

Combined explainability models train on all graphs for reasoning only. Their train-set metrics are not held-out performance and must not be reported as final benchmark results.

## Superseded Sensitivity Result

The superseded `spanorm_to_range` IMC/CODEX direct-transfer run produced:

| Dataset | Mean AUROC | Mean PR-AUC | Status |
|---|---:|---:|---|
| IMC NSCLC | 0.3350000000 | 0.4478968254 | Superseded; wrong normalization for paper-aligned IMC |
| CODEX CRC | 0.7966666667 | 0.8498452381 | Superseded; wrong normalization for paper-aligned CODEX |

Do not use these as primary manuscript results.

## Paper Safety

Safe:

- Report corrected IMC and CODEX transfer results separately from CosMx as non-dominant same-split transfer evidence.
- State that IMC uses `z-normalize` and CODEX uses `to-range`, following the original dataset-specific pipeline.
- State that masks were regenerated from each dataset's own graph set and marker policy.
- State that current same-split baselines are stronger than SORBET on IMC/CODEX.

Not safe:

- Do not claim SORBET dominates IMC/CODEX under the current fair-comparison packet.
- Do not claim the CosMx `spanorm_to_range` preprocessing was forced onto IMC/CODEX.
- Do not replace the official CosMx 10 x 5 final metric with other-dataset results.
- Do not treat combined explainability training metrics as held-out performance.
