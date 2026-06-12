# Submission Blockers Closure - 2026-06-10

This note records the current closure status for the SORBET submission blockers after syncing the manuscript/rebuttal checkout with the frozen reproducibility packet.

## Repository State

- Main repository: `/home/shay/SORBET`
- Branch: `external-top-models-submission-ready`
- Verified HEAD: `a2a3a5a`
- Remote status: fetched from `origin`; local branch aligned with `origin/external-top-models-submission-ready`
- Local manuscript release tag: `sorbet-ncomms-revision-2026-06-10`
- TeX checkout edited for the manuscript/rebuttal: `/home/shay/SORBET_writeup_rev`

## Blocker Closure Table

| Priority | Item | Closure |
| --- | --- | --- |
| High | Manuscript sync (`sn-article.tex`) | Updated the manuscript in `/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex` with the frozen abstract numbers, corrected sequencing-run holdout counts (`n=25` train, `n=22` test), added the heterogeneity statistic, refreshed Data and Code Availability, and added supplementary per-dataset performance and ablation tables. |
| High | Figure assembly/export | Confirmed the writeup image tree already contains the manuscript figure paths; figure-deliverable status remains documented in `docs/FIGURE_DELIVERABLES_STATUS.md` and regeneration/sync commands remain in `docs/FIGURE_REPRODUCIBILITY_RUNBOOK.md`. |
| High | Rebuttal cleanup | Replaced stale `required`, `should be added`, `not yet submission-final`, and similar placeholders in `/home/shay/SORBET_writeup_rev/reviews/nature_communications/round_1/reviews.tex` for F1/operating metrics, overlap, sensitivity/ablation, heterogeneity, baseline scope, clinical metadata, and reproducibility release language. |
| Medium | Clinical metadata table (R3 C2) | Added progression-free-survival-by-scan to the melanoma clinical metadata table and updated the table caption; existing rows already include sex, age, stage, best response, therapy, prior checkpoint blockade, and mutation status. |
| Medium | Heterogeneity statistic (R1 C6) | Added the quantitative correlation text: within-tissue subgraph-prediction dispersion correlated with graph-level prediction probability (Spearman rho = 0.345, p = 0.0176) and with graph-level uncertainty `4p(1-p)` (Spearman rho = 0.619, p < 1e-4). |
| Medium | Reproducibility release | Created local tag `sorbet-ncomms-revision-2026-06-10`; manuscript/rebuttal now point to frozen configs, splits, metric summaries, figure-source manifests, and validation targets. Fixed the internal typo `Tutorials_2_Learning.ipynb` -> `Tutorial_2_Learning.ipynb`. External DOI/reviewer archive creation remains an out-of-repo publication handoff. |
| Low | Optional ablations | Added/scoped the frozen ablation matrix and explicitly declined unfrozen optional extensions in manuscript/rebuttal text: GAT/GIN/graph transformers, attention pooling, edge-threshold sweeps, label-noise injection, and CPS-exponent sweeps are not manuscript claims. |

## Source Metrics Used

- CosMx promoted model: `docs/external_top_models_repro/metrics/final_summary.csv`
- IMC/CODEX transfer metrics: `docs/external_top_models_repro/metrics/other_datasets_summary.csv`
- Operating-point metrics: `docs/external_top_models_repro/metrics/operating_point_metrics_summary_20260518.csv`
- Subgraph overlap: `docs/external_top_models_repro/metrics/subgraph_mask_overlap_summary_20260518.csv`
- Sensitivity/ablation matrix: `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv`
- Batch holdout: `docs/external_top_models_repro/metrics/batch_holdout_run5612_to_run5619.csv`

## Remaining External Handoff

The only blocker that cannot be fully completed inside this local workspace is minting and inserting a permanent public DOI or reviewer-accessible archive link for controlled/raw data and large trained-weight artifacts. The manuscript now contains an explicit placeholder for that DOI/accession rather than stale availability language.
