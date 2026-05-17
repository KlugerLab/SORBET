# Manuscript And Response Gap Report

Date: 2026-05-17

Writeup working copy requested at: `/home/shay/SORBET_writeup_rev`

## What Was Updated

- Manuscript source: `Wrteup/sn-article.tex`
- Response letter source: `reviews/nature_communications/round_1/reviews.tex`
- Promoted model language now uses `uncertainty_heuristic_final`.
- CosMx final benchmark language now reports:
  - 10 x 5 graph-level held-out AUROC: 0.8117
  - top CV comparator, `subgraph_attention_final`: 0.8127
  - sequencing-run holdout AUROC: 0.7436
- IMC/CODEX language now reports them as cross-platform transfer analyses, not as uniform baseline dominance:
  - IMC AUROC: 0.7175
  - CODEX AUROC: 0.7299
- The final CosMx protocol is now described as fixed-mask, no stochastic anchor redrawing, graph-level train/test separation, and no-validation final evaluation.
- The CPS/IDWS text now avoids the old same-space CNE/SE claim and describes model-faithful CNE-space attribution anchors for the promoted set2set architecture.
- T-cell/MHC text now uses cautious association language rather than direct activation claims.

## Safe Manuscript Claims

- SORBET is a strong CosMx melanoma response classifier under the validated 10 x 5 graph-level held-out benchmark.
- `uncertainty_heuristic_final` is the promoted model because it nearly ties the best 10 x 5 CV AUROC while showing materially stronger sequencing-run holdout performance than `subgraph_attention_final`.
- `subgraph_attention_final` should be reported as the best CV comparator, not as the promoted paper model.
- The 0.8223 validation/rescore value is not a final held-out benchmark result and should not appear as the headline result.
- IMC and CODEX show that the pipeline can be applied to spatial proteomics with dataset-specific preprocessing, but the baseline comparison is mixed.
- T-cell/MHC, TCN, CPS, and tissue-highlight analyses should be framed as model-prioritized associations and hypotheses, not causal biology.

## Unsafe Claims Until Fixed

- SORBET uniformly outperforms all baselines on all datasets.
- Stochastic anchors are the final benchmark pipeline.
- SEs and CNEs share a coordinate space under the promoted set2set model.
- Whole-graph and label-permutation controls are complete, unless frozen same-split outputs are added.
- Batch holdout proves clinical external validation.
- IMC/CODEX prove superiority over dataset-specific baselines.
- T-cell proximity to MHC-expressing compartments proves T-cell activation.
- Any final response claim that references F1, operating-point sensitivity/specificity, PPV/NPV, or bootstrap CIs before those tables are generated.

## Remaining Blockers

1. Replace figure assets in the writeup with the final generated figure packet.
2. Add a study-design figure distinguishing 10 repeats, 5 folds, fixed masks, train/test graph separation, and sequencing-run holdout.
3. Finalize per-dataset performance tables with AUROC, PR-AUC, Brier, ECE, and operating-point metrics where required.
4. Run or formally drop same-split reviewer ablations:
   - whole graph or no-subgraph extraction
   - label permutation at graph and/or subgraph level
   - marker choice sensitivity
   - `k`, minimum-size, and mask-overlap sensitivity
   - aggregation/readout sensitivity
   - CPS exponent `p` sensitivity
   - edge-threshold sensitivity where edges are inferred
5. Finish fair baseline coverage:
   - CODEX CITRUS if still required
   - CytoCommunity if still required
   - baseline sequencing-run holdout if we want to answer the reviewer claim directly
6. Finalize sparse CCA paper outputs:
   - CV summaries exist, but complete marker-program figures/tables need paper-safe artifact validation.
7. Finalize TCN manuscript panels after the model-faithful CPS change.
8. Confirm all T-cell-style panels are generated from the final model-faithful CPS scores and use dataset-specific annotations.
9. Add effect sizes and confidence intervals consistently:
   - Cliff's delta or rank-biserial for Mann-Whitney tests
   - odds ratios and CIs for Fisher tests where used
   - explicit multiple-testing family definitions
10. Add a permanent data/code artifact link:
    - raw data or controlled-access instructions
    - regenerated graph/mask manifests
    - split JSONs
    - trained weights where available
    - final figure inputs
11. Add or verify release tag and smoke-test instructions for the exact manuscript revision.
12. Run a final LaTeX build after figure paths are updated.

## Text Decisions Still Needed

- Whether the final response will include new reviewer ablations or explicitly state that some are out of scope.
- Whether to include CODEX stochastic dispersion result (0.8157 AUROC) in the manuscript, given that the promoted paper model remains `uncertainty_heuristic_final`.
- Whether IMC/CODEX should be main-text transfer results or moved partly to supplement because baseline dominance is not supported.
- Whether to preserve the term "data augmentation" or consistently use "subgraph-based tissue modeling" for the final fixed-mask pipeline.
- Whether to include threshold-specific clinical utility metrics in the main text or supplement.

## Recommended Next Work

1. Assemble final figure assets from the promoted generated packet and update all `images/...` references.
2. Run the minimal reviewer ablation packet on the exact same splits and seeds.
3. Generate final operating-point metric tables from frozen predictions.
4. Build the manuscript and response PDFs locally.
5. Insert the permanent data artifact URL/DOI.
6. Do a final claim audit with grep for forbidden language:
   - `stochastic anchor`
   - `max-pool`
   - `outperform`
   - `activation`
   - `validation`
   - `***`
   - `TODO`
