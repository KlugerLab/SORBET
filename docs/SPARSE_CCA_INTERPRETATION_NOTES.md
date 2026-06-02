# Sparse CCA Interpretation Notes

## Why IMC Sparse CCA Looks Low

The sparse CCA number is not AUROC and should not be read as classifier performance. It is the cross-validated canonical correlation between learned cell-niche embeddings and graph/node marker features.

Current CV results:

| Dataset | Best CV correlation | Best lambda X | Notes |
|---|---:|---:|---|
| CosMx | `0.9012901179` | `0.01` | 960-gene CosMx expression features; high-dimensional raw expression aligns strongly with the promoted embedding space |
| IMC | `0.4775538993` | `1.0` | low-dimensional protein-marker panel with `z-normalize`; weaker linear alignment between promoted embeddings and raw marker feature space |
| CODEX | `0.9946736942` | `0.01` | CODEX marker/features align extremely strongly in this CCA diagnostic |

The IMC grid was effectively flat:

- lambda `1e-6`: `0.4773087731`
- lambda `1e-4`: `0.4771318883`
- lambda `0.01`: `0.4774901299`
- lambda `1.0`: `0.4775538993`

That pattern argues against a simple lambda-tuning mistake. The more likely explanation is that the promoted IMC embeddings are less linearly recoverable from the current IMC marker representation. This is consistent with the broader IMC transfer result being supportive but variable, not dominant: promoted IMC AUROC is `0.7175`, while same-split Space-GM is stronger at `0.7947222222`.

## Paper-Safe Interpretation

Safe:

- Sparse CCA CV completed for CosMx, IMC, and CODEX.
- IMC has weaker embedding-marker linear alignment than CosMx/CODEX under the current regenerated IMC pipeline.
- This is an explainability/representation diagnostic, not a prediction benchmark.
- A memory-safe command surface now exists for the current promoted
  `uncertainty_heuristic_final` marker-prioritization packet:
  `make run-sparse-cca-combined`,
  `make summarize-sparse-cca-marker-programs`,
  `make run-sparse-cca-local-moran`,
  `make run-scca-marker-subset-performance`, and
  `make qa-marker-prioritization`.

Not safe:

- Do not call IMC sparse CCA a failed classifier result.
- Do not claim sparse CCA marker-program figures are final until the full
  combined run, Local Moran's I, and marker-subset performance QA pass.
- Do not use the partial interrupted IMC combined CCA artifacts as manuscript results.

## Current Figure 5 Pressure Test

On 2026-05-24, the sparse CCA marker-prioritization implementation was updated
to regenerate combined marker programs from current promoted CNE embeddings and
current graph roots. A smoke run using `--max-cells 50 --max-iters 1`
completed for CosMx, IMC, and CODEX and exported ranked-marker tables,
component weights, heatmap source data, and a Local Moran's I smoke panel.

The smoke run also exposed a possible science blocker for the original Fig. 5
marker-subset ROC panel: using the stated definition of selected markers as
any marker with nonzero sparse CCA weight norm, every CosMx marker was selected
and the excluded/non-sCCA marker set was empty. If the full combined run
repeats this pattern, the selected-vs-excluded ROC panel cannot be reported
honestly under the current definition. The paper-safe options would then be:

1. Keep Fig. 5 marker-subset ROC blocked and revise the manuscript claim.
2. Define a new, prespecified ranked-marker threshold, rerun the same-split
   marker-subset benchmark, and document that this is a ranking-based
   sensitivity analysis rather than the original nonzero-weight sparse CCA
   selected/excluded split.

The first full combined sparse CCA attempt failed as intended because CosMx
hop 0 produced only 2/5 requested canonical components at optimizer learning
rate `0.01`. A focused CosMx hop-0 rerun at learning rate `0.001` completed
all 5 components with 2,818 nonzero marker weights across components.

Subsequent runtime tests showed that CosMx hop 1 requires full-row training on
1,607,589 marker/embedding pairs. The final launched full run therefore uses:

- the same CV-selected sparse CCA lambdas;
- optimizer learning rate `0.001`;
- deterministic 10,000-row initialization only;
- covariance-SVD initialization (`init_method=cov_svd`);
- full-row sparse CCA training;
- optimizer batch size `262144`;
- validated per-hop `RESUME=1` reuse.

This run writes to
`/banach1/shay/submission_ready_20260428/downstream_runs/sparse_cca_marker_prioritization_current`.
Its result, not the smoke result, decides whether Fig. 5 can be marked ready.
