# Artifact Storage Policy

Generated: 2026-04-28 UTC

## Scope

This policy covers submission-ready artifacts for the external top-model revision work. It is designed for the current repository state, where large regenerated artifacts live outside git and `outputs/` is intentionally ignored by git.

## Regeneration-First Policy

Raw data and current-code regeneration are the preferred source for submission artifacts:

- Raw data under `/banach1/joe` are preferred inputs.
- The current `/home/shay/SORBET` codebase is the preferred code source for graph, mask, split, downstream, and figure regeneration.
- `/banach1/joe`, historical SORBET, SORBET-rev, and shared outputs are references for provenance, expected counts/shapes, command lineage, and comparison.
- Do not directly promote copied graph files, masks, embeddings, or figure outputs from reference locations when this repo can regenerate them from raw data.
- Masks must be generated from the graph set and dataset-specific marker policy used by the model pipeline.

The official CosMx final 10 x 5 benchmark remains the frozen source-of-truth result unless a full regenerated rerun is explicitly approved.

## Artifact Roots

Preferred non-git artifact staging root:

- `/banach1/shay/submission_ready_20260428/`

Current write status:

- `/banach1/joe/submission_ready_20260428/` is not writable by the current user and remains a reference-storage root only.
- `/banach1/shay/submission_ready_20260428/` is writable and is now the active large-artifact staging root.
- Local `/home/shay/SORBET` has been cleaned of large derived scratch caches, but it is still not the preferred home for regenerated graph/mask/output artifacts.

Legacy local staging root, for small symlinks/manifests only:

- `outputs/submission_ready_artifacts_20260428/`

Current intended subdirectory:

- `outputs/submission_ready_artifacts_20260428/manifests/`

The local root is for symlinks, checksum manifests, and small derived summaries only. It must not be treated as a tracked source of truth unless a manifest is explicitly committed under `docs/`.

## What To Commit

Commit:

- docs and audit reports
- scripts and Makefile command surfaces
- small metric CSVs
- small JSON/CSV manifests
- checksum manifests
- command logs
- selected configs and split JSON packets already present in `docs/external_top_models_repro/`

Do not commit:

- graph `.h5py` files
- pickle masks or large intermediate model objects
- model checkpoints
- raw output roots
- manuscript image binaries unless explicitly approved and size/provenance are reviewed

## Regenerate Versus Reference

Default policy:

- Regenerate large artifacts from raw data whenever feasible.
- Use reference artifacts only to compare graph counts, labels, feature dimensions, normalization keys, mask counts, checksums, and expected metrics.
- Copy only small reproducibility metadata into tracked docs/metrics/manifests.
- Symlink large artifacts only when a script needs a stable path and the source provenance is manifest-backed.
- Do not overwrite existing outputs; all new run roots must include a timestamp or refuse if the path exists.

Current reference-storage result:

- `/banach1/joe/projects/SORBET/data` contains IMC/CODEX raw inputs, historical graph `.h5py` files, and historical dataset-specific masks.
- `/banach1/joe/SORBET_raw` contains raw data references.
- `/banach1/joe/omics/IMC/reasoning` contains candidate downstream IMC reasoning assets.
- These artifacts are reference/comparison sources, not regenerated submission artifacts.
- No large reference assets were copied into this repo during this pass.

Current regenerated artifact result:

- Regenerated artifact root: `/banach1/shay/submission_ready_20260428/regenerated`
- Regenerated IMC graph/mask artifacts passed `make validate-regenerated-artifacts`.
- Regenerated CODEX graph/mask artifacts passed `make validate-regenerated-artifacts`.
- Regenerated CosMx fixed mask matched the official source-of-truth SHA256 `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`.
- Large local cleanup details are tracked in `docs/LARGE_ARTIFACT_STORAGE_CLEANUP.md`.
- Moved local archive root: `/banach1/shay/SORBET_large_artifacts_20260428`.

## Checksum Requirements

For any large artifact used in a submission claim:

- record absolute path
- record file size
- record mtime
- record SHA256
- record the command or source that produced it
- record whether the artifact is source-of-truth, inherited context, or preliminary

For large directories:

- create a manifest listing included files and SHA256s for stable files
- avoid hashing transient logs, caches, and checkpoints unless required for reproducibility
- keep directory manifests in `docs/` or another tracked metadata location

## Current Source-Of-Truth Handling

The official CosMx top-model benchmark remains:

- source root: `outputs/model_search_10x5_docker`
- tracked provenance packet: `docs/external_top_models_repro/`
- validator: `make validate-submission-artifacts`

The final paper model decision is:

- primary promoted model: `uncertainty_heuristic_final`
- top-CV comparator: `subgraph_attention_final`

Large raw outputs remain referenced by path and validated through committed checksums/metrics, not copied into git. Regenerated IMC/CODEX artifacts now live under `/banach1/shay/submission_ready_20260428/regenerated`; promoted other-dataset runs and explainability outputs live under `/banach1/shay/submission_ready_20260428/`; only manifests and summaries are committed.
