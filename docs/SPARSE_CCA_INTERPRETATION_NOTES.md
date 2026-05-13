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

Not safe:

- Do not call IMC sparse CCA a failed classifier result.
- Do not claim sparse CCA marker-program figures are regenerated; combined marker-program fits remain blocked by the dense combined-fit implementation.
- Do not use the partial interrupted IMC combined CCA artifacts as manuscript results.
