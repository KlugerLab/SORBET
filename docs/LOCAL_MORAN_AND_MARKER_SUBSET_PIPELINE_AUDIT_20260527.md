# Local Moran And Marker-Subset Pipeline Audit - 2026-05-27

## Scope

This audit checks two Figure 5 pipelines:

1. Local Moran's I spatial-association scoring for top-ranked sparse CCA markers.
2. Same-split top-marker classification for the top-30 sCCA-prioritized marker
   set versus all remaining CosMx markers.

Canonical sparse CCA root:

`/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current`

## Local Moran Finding

The first regenerated Local Moran table showed zero significant cells because
the new script compared each observed cell only with that cell's 99 permuted
statistics, then applied Benjamini-Yekutieli correction across all cells in each
graph/marker. With 952-3,926 cells per graph, the smallest possible p-value was
`1/99 = 0.0101`, while the first-rank BY threshold was approximately
`1.4e-6` to `7.1e-6`. Under that implementation, significant calls were
mathematically impossible.

The original SORBET helper pooled the permutation null distribution across all
cells and all permutations within the graph for each marker. The corrected
implementation restores this pooled-null behavior and uses a sparse adjacency
matrix for neighborhood sums.

Changed script:

`scripts/compute_sparse_cca_local_moran.py`

Important implementation details:

- Marker expression key: `non_normalized`
- Transform: `log10(x + 1)`
- Neighborhood: 3-hop graph neighborhood, excluding the center cell
- Null: pooled local Moran statistics across all cells and all permutations for
  the same graph/marker
- Multiple testing: BY correction within each graph/marker over cells
- Regeneration command:

```bash
make run-sparse-cca-local-moran EXECUTE=1 \
  SPARSE_CCA_MARKER_OUTPUT_ROOT=/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current \
  SPARSE_CCA_LOCAL_MORAN_ARGS='--workers 24'
```

Previous zero-significance outputs were backed up as:

- `local_moran_summary.pre_pooled_null_fix_20260527.csv`
- `local_moran_detail.pre_pooled_null_fix_20260527.csv`

## Corrected Local Moran Result

Corrected output:

- `local_moran_summary.csv`
- `local_moran_detail.csv`
- `local_moran_manifest.csv`

Summary after the pooled-null fix:

| Set | Significant cells | Mean significant cells per marker | Mean Local Moran's I |
|---|---:|---:|---:|
| Top-30 sCCA markers | 124,221 | 4,140.7 | 4.5315 |
| Remaining-marker average | 1,542.0 | 1,542.0 | 2.2135 |

Top selected markers by significant cell count:

| Rank | Marker | Significant cells |
|---:|---|---:|
| 4 | VIM | 9,058 |
| 7 | HSP90AB1 | 7,657 |
| 18 | MIF | 7,201 |
| 22 | CD63 | 6,508 |
| 13 | HSP90AA1 | 6,186 |
| 20 | RPL34 | 5,575 |
| 8 | HLA-B | 5,510 |
| 28 | GSTP1 | 5,422 |
| 3 | MALAT1 | 5,250 |
| 12 | RPL21 | 5,157 |

## Marker-Subset Classification Pipeline

The marker-subset classification pipeline is mechanically fair for a feature
subset stress test:

- Selected marker definition: top 30 CosMx markers by aggregate relaxed sCCA
  weight norm across hops/components.
- Excluded marker definition: all remaining 930 profiled CosMx markers.
- Graph roots:
  - Selected:
    `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current/marker_subset_graphs/scca_selected`
  - Excluded:
    `/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current/marker_subset_graphs/scca_excluded`
- Subsetting script: `scripts/subset_graphs_by_markers.py`
- Subsetting behavior: every graph node-data key is column-subset to the marker
  set; graph topology, labels, and node identities are preserved.
- Training script: `scripts/run_model_search_pipeline.py --stage final`
- Normalization key: `spanorm_to_range`
- Splits: copied official 10 repeats x 5 folds split JSONs
- Final mode: `--no_validation`
- Config: `uncertainty_heuristic_final`

Observed final AUROCs:

| Marker set | Markers | AUROC | Splits |
|---|---:|---:|---:|
| Full promoted model | 960 | 0.8116666667 | 50 |
| Top-30 sCCA markers | 30 | 0.7438333333 | 50 |
| All remaining markers | 930 | 0.8273333333 | 50 |

## Classification Caveat

The excluded-marker set contains `S100B`; the top-30 selected set does not.
The fixed CosMx masks used for the official benchmark were generated from
`microenvironment_Mean.S100B_10_50_0.p`. Therefore, the marker-subset ROC should
be described as a same-mask feature-subset stress test, not as an independent
de novo marker-panel discovery experiment. The result does not support claiming
that the top-30 sCCA marker panel is sufficient or superior for classification.

Safe claim:

> Relaxed sCCA weights prioritize marker programs aligned with learned
> cell-niche representations. The top-ranked markers show stronger local
> spatial association than the remaining-marker average, but the same-split
> marker-subset classifier stress test does not show reduced-panel superiority.

Unsafe claim:

> The top-30 sCCA markers are the best or sufficient marker panel for SORBET
> classification.
