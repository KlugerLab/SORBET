# Sparse CCA Architecture And Selection Audit 2026-05-27

## Question

The full sparse CCA marker-prioritization run for the promoted
`uncertainty_heuristic_final` model completed for CosMx, IMC, and CODEX, but the
post-processing rule marked every marker as selected. This audit checks whether
that failure is analogous to the earlier CPS/IDWS set2set anchor-space mismatch,
or whether it is a sparse CCA marker-selection issue.

## Finding

This is not the same direct CNE/SE coordinate-space bug that affected CPS/IDWS.
Sparse CCA consumes cell niche embeddings (CNEs) and matched marker profiles; it
does not use saved set2set subgraph embeddings as anchors.

The current blocker is primarily a marker-selection definition problem:
`summarize_sparse_cca_marker_programs.py` defines selected markers as any marker
with aggregate weight norm greater than `1e-12`. Under the completed full-data
fit, every marker has a nonzero aggregate norm, so the selected-vs-excluded
marker-subset ROC panel cannot be constructed under that rule.

There may be an indirect set2set effect: the promoted set2set classifier can
learn dense CNE representations, and the current L0 sparse CCA implementation
does not always return exact zeros after optimizing continuous relaxed gates.
However, the top-ranked markers remain biologically coherent and overlap the
original Fig. 5 marker intent, so this does not look like the interpretation
pipeline collapsed in the way the original model-SE IDWS run did.

## Evidence

Completed full sparse CCA root:

`/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current`

Marker counts after the full run:

| Dataset | Total markers | Selected by `norm > 1e-12` | Excluded |
| --- | ---: | ---: | ---: |
| CosMx | 960 | 960 | 0 |
| IMC | 29 | 29 | 0 |
| CODEX | 56 | 56 | 0 |

CosMx aggregate weight-norm distribution:

| Quantile | Weight norm |
| ---: | ---: |
| min | 0.0144 |
| 25% | 0.0382 |
| 50% | 0.0490 |
| 75% | 0.0662 |
| 90% | 0.0902 |
| 95% | 0.1074 |
| 99% | 0.2025 |
| max | 0.8272 |

CosMx selected counts under alternative thresholds:

| Threshold | Selected markers |
| ---: | ---: |
| `1e-12` | 960 |
| `0.01` | 960 |
| `0.05` | 461 |
| `0.10` | 63 |

The top CosMx markers from the current run include expected immune and melanoma
response-associated genes: `MZT2A`, `CD74`, `MALAT1`, `VIM`, `B2M`, `HSP90AB1`,
`HLA-B`, `HLA-A`, `HLA-C`, `IGKC`, `CXCL9`, `LGALS3`, and `APOD`.

## Reference Comparison

The old Fig. 5 raster in
`/home/shay/SORBET_writeup_rev/Wrteup/images/fig.5.marker_prioritization.png`
shows a ranked top-marker prioritization panel and a selected-marker ROC panel.
It does not justify treating every nonzero relaxed sparse CCA coefficient as a
selected marker.

The reference scripts under `/banach1/joe/share/SORBET` and older archive
checkouts are not a clean full-run authority for this panel. The old combined
sparse CCA script fit only the first 100 rows in the share checkout and older
archive versions contain prototype bugs. They are useful for reconstructing
visual intent and command intent, not for defining the current selection rule.

## Recommended Structural Change

Keep the promoted classifier unchanged. Do not switch models for this reason.

Change the sparse CCA interpretation layer from `nonzero = selected` to an
explicit, manuscript-declared prioritization rule. The primary submission rule is
now:

- selected CosMx marker set: top 30 markers by aggregate sparse CCA weight norm
  across hops 0-3 and components 1-5;
- excluded CosMx marker set: all remaining profiled CosMx markers.

This rule treats the relaxed L0 sparse CCA coefficients as ranked continuous
weights. Strict zeros are not used as the manuscript-facing cutoff because
small numerical weights can persist after relaxed-gate optimization and
multi-component aggregation.

Other defensible sensitivity options are:

1. Rank-based primary rule: select the top `N=30` CosMx markers by aggregate
   weight norm, matching the original Fig. 5 visual intent and supplement text.
2. Stability/threshold sensitivity: report top `N` plus sensitivity across
   `N = 20, 30, 50` or a weight-norm threshold such as `0.10`.
3. If reviewers require a hard sparse model, rerun CosMx with a sparsity-aware
   model-selection criterion that penalizes dense solutions, rather than choosing
   lambda by correlation alone.

For the current submission path, the rank-based rule is the most defensible and
least disruptive:

- It matches the old figure structure.
- It preserves the current promoted model.
- It avoids the false claim that all nonzero relaxed coefficients are equally
  selected markers.
- It allows the selected-vs-excluded marker-subset ROC to compare top-ranked
  sparse CCA markers against the remaining marker panel.

## Required Follow-Up

- Done: add a `--selection-policy top-k --selected-top-k 30` option to sparse CCA
  summarization and marker-subset scripts.
- Done: regenerate `ranked_markers_*.csv`, `marker_program_heatmap_source.csv`,
  `local_moran_summary.csv`, and `marker_subset_performance.csv` using the
  declared selection policy.
- Done: update Fig. 5 caption and Methods to say "top-ranked sCCA-prioritized markers"
  rather than "all nonzero markers" where relevant.
- Done: keep the current full sparse CCA weight tables as the source for ranking and
  supplement-wide marker lists.

## Implementation Status, 2026-05-27

- Done: sparse CCA summarization now defaults to
  `--selection-policy top-k --selected-top-k 30` and records
  `selection_policy`/`selection_value` in ranked marker outputs.
- Done: CosMx selected/excluded sets have been regenerated as 30 selected
  markers and 930 remaining markers.
- Done: Local Moran source tables were regenerated with the top-30 selected
  markers plus the remaining-marker comparison average. On 2026-05-27 this
  pipeline was corrected to use the original pooled-null permutation behavior
  and sparse adjacency neighborhood sums; the corrected table reports 124,221
  significant cells across the top-30 selected markers.
- Done: manuscript Methods, Results, Fig. 5 caption, and marker-program
  supplement caption were updated to describe ranked relaxed sCCA weights and
  the top-30 selected marker rule.
- Done: same-split 10 x 5 marker-subset ROC runs completed in detached
  Docker containers:
  `sorbet_scca_marker_selected_20260527` on GPU 0 and
  `sorbet_scca_marker_excluded_20260527` on GPU 1. The launch manifest is
  `docs/external_top_models_repro/manifests/sparse_cca_marker_subset_detached_runs_20260527.csv`.
- Done: `marker_subset_performance.csv` was regenerated and
  `make qa-marker-prioritization` passed.

## Marker-Subset ROC Result

The regenerated same-split 10 x 5 CosMx marker-subset experiment reports:

| Marker set | Markers | AUROC | Splits | Status |
|---|---:|---:|---:|---|
| Full promoted model | 960 | 0.8116666667 | 50 | official reference |
| Top-30 sCCA-prioritized markers | 30 | 0.7438333333 | 50 | complete |
| All remaining profiled markers | 930 | 0.8273333333 | 50 | complete |

This result supports using the relaxed sparse CCA weights as a marker-ranking
and interpretability layer, but it does not support a claim that the top-30
sCCA-prioritized marker subset is sufficient for best classification
performance by itself. Figure 5 and the manuscript should therefore present the
selected-vs-remaining ROC as a stress test of the marker-prioritization layer,
not as evidence that the reduced marker panel outperforms the full or remaining
marker panels.
