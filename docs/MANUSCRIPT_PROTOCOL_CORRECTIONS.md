# Manuscript Protocol Corrections

Generated: 2026-04-28 UTC

## Purpose

The inspected writeup/review commit (`a9c58c81ad313c19823fb4b3453f4edfb972e817`) describes stochastic S100B-weighted anchor sampling and 10 subgraphs per slide per epoch. The validated source-of-truth top-model runs do not use that protocol.

Validated final-run facts:

- source root: `outputs/model_search_10x5_docker`
- final evaluation: 10 repeats x 5 folds
- split source: copied split JSONs from `outputs/baselines_vs_sorbet`
- final mode: `--no_validation`
- mask: `data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- mask SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`
- stochastic anchors: not used in final top-model runs
- primary promoted model: `uncertainty_heuristic_final`
- top-CV comparator: `subgraph_attention_final`

## Required Correction

The manuscript and response letter must not claim that the final 0.8+ AUROC top-model benchmark used stochastic anchors unless those final runs are rerun under that protocol. The safest revision is to describe the validated final benchmark as fixed-mask subgraph learning and treat stochastic-anchor language as future/alternative sensitivity work only if supported by separate results.

Regeneration-first correction:

- For new IMC/CODEX and downstream analyses, describe graph and mask artifacts as regenerated from raw data with the current codebase when that has actually been done.
- Historical graph/mask artifacts from `/banach1/joe/projects/SORBET` should be described only as reference/provenance comparisons unless regeneration remains impossible and the manuscript explicitly labels the exception.
- Mask language must stay tied to the model pipeline: IMC uses PanCK (`Cell_148Nd_PANCK`), CODEX uses Cytokeratin, and CosMx uses S100B for the validated final fixed-mask benchmark.

Fresh IMC/CODEX promoted runs have now been regenerated and evaluated from raw-data-derived artifacts under `/banach1/shay/submission_ready_20260428/`. Manuscript language should report the mixed transfer result directly: both datasets are supportive under dataset-specific preprocessing, with IMC more variable and less calibration-stable than CODEX.

## Replacement Language: Preprocessing And Subgraph Masks

Replace stochastic-anchor CosMx final-run text with:

> For the final CosMx benchmark, we precomputed tissue-specific subgraph masks using the S100B protein marker. For each graph, anchor neighborhoods were extracted from that graph's own cell features and topology with radius `k = 10`, minimum size `MS = 50`, and overlap parameter `SO = 0`. The resulting fixed mask contained 430 subgraphs across 47 graphs and was reused across all final cross-validation folds.

Optional caveat sentence:

> Because the mask was generated before fold subsetting, it is a fixed preprocessing dependency rather than fold-local preprocessing; however, the extraction is per graph and does not use response labels or cross-graph outcome statistics.

## Replacement Language: No Stochastic Anchors

Replace claims that anchors are redrawn each epoch in the final benchmark with:

> The final source-of-truth benchmark used fixed precomputed subgraph masks and did not redraw stochastic anchors during training. We therefore interpret the benchmark as fixed subgraph-based learning, not stochastic subgraph augmentation.

If the response letter still needs to address the reviewer request for randomness/diversity:

> Reviewer-requested stochastic anchor sampling remains a proposed or separate sensitivity analysis unless rerun and validated. It should not be used to explain the reported 10 x 5 final AUROC values.

## Replacement Language: Final Evaluation

Use:

> Final CosMx performance was evaluated with 10 repeats of 5-fold held-out graph-level cross-validation. For final scoring, the validation fold from the model-selection split was merged back into training (`data_split_no_val.json`), and the held-out test fold remained unchanged. Final runs used fixed selected hyperparameters, copied split JSONs, and `--no_validation`.

Avoid:

> The model was selected and reported using validation/rescore AUROC.

Use:

> Validation/rescore metrics were used only during model selection. The final reported AUROCs come from the held-out test folds in `outputs/model_search_10x5_docker/final_summary.csv`.

## Replacement Language: CV Versus Batch Holdout

Use:

> The official CosMx final benchmark is the 10 repeats x 5 folds held-out graph-level CV result. Because this CV split mixes sequencing runs across folds, we also report a separate batch-holdout robustness analysis in which models are trained on `run_5612` and tested on `run_5619`. The batch holdout is reported separately and does not replace the 10 x 5 final benchmark.

Batch holdout values:

| Family | Graph AUROC | Graph PR-AUC |
|---|---:|---:|
| `uncertainty_heuristic_final` | 0.7435897436 | 0.7106227106 |
| `subgraph_attention_final` | 0.6752136752 | 0.7538645088 |
| `dispersion_shrinkage_final` | 0.7264957265 | 0.8240740741 |

## Replacement Language: Promoted Model Choice

Use:

> We promote `uncertainty_heuristic_final` as the primary paper model because it is near-tied with the top 10 x 5 CV model (mean graph AUROC 0.8117 versus 0.8127 for `subgraph_attention_final`) and performs better in the separate batch holdout (AUROC 0.7436 versus 0.6752). We report `subgraph_attention_final` as the top-CV comparator.

Avoid:

> `subgraph_attention_final` is the promoted model.

## Replacement Language: sCCA Marker Selection

Use:

> Sparse CCA marker weights were treated as ranked continuous coefficients
> because the adapted $\ell_0$ sparse CCA optimizer uses a relaxed continuous
> approximation. For each marker, we computed the aggregate $\ell_2$ norm of its
> weights across four hop distances and five components per distance. The
> primary CosMx marker-subset experiment thresholded this ranked list by rank:
> the sCCA-prioritized set contained the top 30 markers by aggregate norm, and
> the comparison set contained all remaining profiled CosMx markers.

Avoid:

> All nonzero sCCA markers were selected.

Avoid:

> Exact zeros define the biological marker set.

## Replacement Language: T-cell/MHC Biology

Use:

> We analyzed whether model-faithful CPS scores in T cells were associated with
> nearby compartments expressing antigen-presentation or immune-regulatory
> markers. These tests identify marker-proximity associations in
> model-prioritized tissue regions; they do not directly measure TCR engagement,
> T-cell activation, or causal treatment mechanisms.

For cross-dataset language:

> IMC and CODEX T-cell-style analyses used dataset-specific cell annotations and
> marker proxies. CODEX used `ClusterName` as the per-cell type while retaining
> `neighborhood name` and `neighborhood number final` as tissue-context metadata.
> IMC used the typed CK/CD68/CD4/CD8 cutpoint file supplied with the current
> submission packet. The resulting panels should be interpreted as exploratory
> association checks, not as a single shared activation assay across platforms.

Avoid:

> T-cell/MHC panels prove T-cell activation or establish a causal response
> mechanism.

Avoid:

> CODEX `neighborhood name` is a cell-type annotation.

Avoid:

> `uncertainty_heuristic_final` is best under every evaluation protocol.

## Replacement Language: CPS/IDWS For Set2Set Models

The manuscript currently says CNEs and SEs share a coordinate system by
construction under max-pooling. That statement is not true for the promoted
`uncertainty_heuristic_final` implementation, which uses `set2set` pooling plus
a learned projection. Use language that separates the classification readout
from the CPS anchor space:

> For set2set classifier variants, the learned set2set subgraph readout was used
> for graph/subgraph classification, but not as the CPS anchor representation.
> Cell-level attribution was computed in CNE space by Integrated Gradients
> through the trained set2set readout and classification head. Each labeled
> subgraph anchor was then represented as an attribution-weighted CNE-space
> summary of the cells in that subgraph, using label-supporting attribution
> weights. CPS was computed by inverse-distance weighting from each CNE to these
> labeled attribution-weighted anchors with `p = 3`.

Faithfulness validation sentence:

> We validated the CNE attributions by targeted occlusion: removing the most
> attributed CNEs produced larger class-logit drops than random or
> low-attribution CNE removal across subgraphs.

Use for TCN thresholding:

> TCN analyses used the manuscript CPS threshold `|CPS| >= 0.5`. Cells with
> intermediate CPS values were treated as ambiguous for responder/non-responder
> TCN enrichment tests.

Avoid:

> The saved set2set SE embeddings share the same coordinate system as CNEs by
> construction.

Avoid:

> The old model-SE IDWS result is the promoted CPS/TCN result.

Avoid:

> The CNE-max surrogate is the primary set2set explainability result.

## Replacement Language: T-cell / MHC Recovery

Use cautious association language:

> A targeted T-cell/MHC recovery analysis used model-faithful CPS scores to test
> whether T cells near MHC-expressing APCs had shifted CPS distributions. The
> strongest positive-label effects were observed for CD8+ T cells near
> HLA-B/HLA-C-expressing endothelial cells. CD4+ T cells showed weaker class-II
> APC-associated shifts, including a naive-CD4/macrophage HLA-DPB1 comparison.
> These results support tissue-context prioritization but should be interpreted
> as proximity associations rather than causal activation mechanisms.

Avoid:

> The model identifies a distinct macrophage-naive CD4+ T-cell interaction
> indicative of response to immunotherapy.

Avoid:

> The T-cell analysis proves T-cell activation.

## Replacement Language: Robustness Caveats

Use:

> The batch-holdout analysis supports the robustness-motivated model choice but also shows lower performance than mixed-batch CV, so cross-batch generalization should be presented cautiously. Baseline batch-holdout comparisons and reviewer-requested sensitivity analyses remain separate requirements before making broad cross-site superiority claims.

## Required Manuscript Edits

- Replace stochastic anchor language in the CosMx methods and Figure 1 caption unless a new stochastic-anchor final benchmark is run.
- Replace validation/rescore numbers with final held-out 10 x 5 metrics.
- Label batch holdout as separate robustness evidence.
- Promote `uncertainty_heuristic_final` and report `subgraph_attention_final` as the top-CV comparator.
- Replace inherited-only IMC/CODEX language with fresh promoted-model results from regenerated artifacts and dataset-specific normalization:
  - IMC NSCLC (`z-normalize`): AUROC 0.7175000000, PR-AUC 0.7077777778 across 50 splits.
  - CODEX CRC (`to-range`): AUROC 0.7298611111, PR-AUC 0.7824682540 across 50 splits.
- Do not say IMC/CODEX inputs are unavailable; raw inputs and historical reference artifacts were found under `/banach1/joe/projects/SORBET/data`, and regenerated promoted runs have now completed under `/banach1/shay/submission_ready_20260428/`.
- Frame IMC as more variable and calibration-limited than CODEX unless follow-up dataset-specific modeling improves it.
- Replace CPS/IDWS same-space language with the model-faithful attribution-weighted CNE anchor correction above for set2set models.
- Use the model-faithful CPS/TCN run (`docs/CPS_IDWS_ARCHITECTURE_AUDIT_20260514.md`) for Figure 4 and TCN supplementary panels, not the old model-SE p=2 run. Keep the CNE-max TCN run as a sensitivity/sanity-check result rather than the primary submission claim.
- Use the recovered T-cell/MHC analysis (`docs/TCELL_ACTIVATION_RECOVERY_20260516.md`) only with association-language caveats; do not preserve the older macrophage-naive CD4+ activation wording as a headline.
