# Final Figure And Sensitivity Status 2026-05-20

## Runtime Diagnosis

The slow reviewer sensitivity run is the CODEX `k=5` condition, not the core
promoted model. The regenerated CODEX `k=5` mask contains 3,422 subgraphs across
35 graphs, which is much denser than the other CODEX sensitivity masks:

| Sensitivity condition | CODEX subgraphs | Interpretation |
|---|---:|---|
| `k=5, MS=50, overlap=0` | 3,422 | dense low-k stress test; slowest condition |
| `k=15, MS=50, overlap=0` | 630 | high-k comparison; fewer anchors |
| `k=10, MS=25, overlap=0` | 1,276 | lower minimum-size comparison |
| `k=10, MS=100, overlap=0` | 1,191 | higher minimum-size comparison |
| `k=10, MS=50, overlap=2` | 926 | overlap/sampling-density comparison |
| alternate marker | 1,125 | marker-choice comparison |

The k-low run is therefore not slow because of a crash. It is slow because the
mask creates many more CODEX subgraphs and each split preprocesses/trains on that
larger subgraph set.

## Is This Constellation Necessary?

It is not necessary for the main promoted-model performance claim. The main
claim uses the dataset-specific promoted `uncertainty_heuristic_final` runs and
the official CosMx 10 x 5 benchmark.

It is necessary only if the reviewer response keeps a same-split sensitivity
claim over marker, neighborhood size `k`, minimum size `MS`, and
sampling/overlap. The Nature Communications response draft explicitly treats
that sensitivity table as a remaining final-response item. If runtime becomes
prohibitive, the safe manuscript choice is to report completed full 10 x 5
conditions and label CODEX `k=5` as a dense stress-test pending/limited
sensitivity, rather than making a complete sensitivity claim.

## Durable Run Launched

A durable tmux session was launched:

- Session: `sorbet_sensitivity_20260520`
- Log: `/banach1/shay/submission_ready_20260428/logs/reviewer_ablation_sensitivity_full_20260520.log`
- Command root: `/banach1/shay/submission_ready_20260428/reviewer_ablation_runs/promoted_uncertainty_heuristic_ablation_20260518_002`
- Resume mode: `RESUME=1`

The run resumes completed split JSONs rather than overwriting them. At launch,
the existing completed split counts were:

| Condition | IMC complete | CODEX complete |
|---|---:|---:|
| `k5` | 50/50 | 1/50 |
| `k15` | 0/50 | 0/50 |
| `ms25` | 0/50 | 0/50 |
| `ms100` | 0/50 | 0/50 |
| `overlap2` | 0/50 | 0/50 |
| `marker_alt` | 0/50 | 0/50 |

Status check at `2026-05-20T14:22:48Z`: tmux session
`sorbet_sensitivity_20260520` is live and a `sorbet:latest` Docker container is
active. Completed split counts remain at IMC `k5` 50/50 and CODEX `k5` 1/50;
the job is currently in the expensive CODEX `k5` block.

Monitor with:

```bash
tmux attach -t sorbet_sensitivity_20260520
tail -n 80 /banach1/shay/submission_ready_20260428/logs/reviewer_ablation_sensitivity_full_20260520.log
make summarize-reviewer-ablations
```

## Figure Packet

A fresh manuscript-facing figure input packet was generated:

- Root: `/banach1/shay/submission_ready_20260428/paper_figures/promoted_uncertainty_heuristic_20260520T_figpacket`
- Repo manifest: `docs/external_top_models_repro/manifests/promoted_figure_packet_manifest.csv`
- Manifest rows: 132 generated artifacts plus header

The manuscript currently references 21 `\includegraphics` paths in
`/home/shay/SORBET_writeup_rev/Wrteup/sn-article.tex`; all 21 referenced files
exist in `/home/shay/SORBET_writeup_rev/Wrteup/images/`.

Important limitation: the generated packet is a source-artifact packet, not a
complete final multi-panel Nature Communications figure layout. The final
layout/export step still needs to assemble manuscript figures from these
sources.

## Manuscript-Facing Figure Status

| Figure | Current source status | Remaining action |
|---|---|---|
| Main Fig. 1 | Existing writeup image present; refreshed performance sources generated | rebuild final layout with corrected panel labels and current promoted metrics |
| Main Fig. 3 | model-faithful CPS/IDWS and per-graph tissue sources regenerated | rebuild final layout and update caption/text away from legacy IDWS exponent language |
| Main Fig. 4 | model-faithful TCN artifacts regenerated | assemble final TCN panel from regenerated artifacts |
| Main Fig. 5 | sCCA CV complete, combined marker-program fits incomplete | do not claim fully regenerated sCCA marker-program panel until combined fit is resolved |
| Main Fig. 6 | IMC/CODEX promoted metrics and explainability sources regenerated | rebuild final layout using current same-split baseline and promoted-model summaries |
| Supp. Fig. 1 | SORBET batch-holdout table exists | render/update batch-holdout image if retained |
| Supp. Fig. 2-6 | tissue, CNE, SE source plots regenerated | assemble final multi-panel supplementary figures |
| Supp. Fig. 8 | combined T-cell-style panel assembled | use association-only wording |
| Supp. Fig. 9 | CosMx PCA/mislabeling sources regenerated | assemble final supplementary figure |
| Supp. Fig. 10 | CosMx QC image exists in writeup | raw regeneration lineage still not frozen |
| TCN supplements | source artifacts regenerated | assemble final supplemental TCN panels |

## Missing Before Submission

- Full 10 x 5 sensitivity ablations completed on 2026-05-21 and are summarized
  in `docs/external_top_models_repro/metrics/reviewer_ablation_summary_20260518.csv`.
- Nature-sized multi-panel figures were assembled on 2026-05-21 under
  `/banach1/shay/submission_ready_20260428/nature_ready_figures/promoted_uncertainty_heuristic_20260521_005`.
- sCCA combined marker-program fits remain incomplete.
- Baseline batch holdout remains missing if the response claims baseline
  robustness under the batch-holdout design.
- Manuscript text must be updated to describe model-faithful CPS and avoid the
  old stochastic-anchor/final-benchmark mismatch.
