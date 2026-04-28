# Artifact Storage Policy

Generated: 2026-04-28 UTC

## Scope

This policy covers submission-ready artifacts for the external top-model revision work. It is designed for the current repository state, where the local filesystem has very little free space and `outputs/` is intentionally ignored by git.

## Local Artifact Root

Local non-git artifact staging root:

- `outputs/submission_ready_artifacts_20260428/`

Current intended subdirectory:

- `outputs/submission_ready_artifacts_20260428/manifests/`

The root is for local staging, symlinks, checksum manifests, and small derived summaries. It must not be treated as a tracked source of truth unless a manifest is explicitly committed under `docs/`.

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

## Copy Versus Reference

Default policy:

- Reference large artifacts in place by absolute path and SHA256.
- Copy only small reproducibility metadata into tracked docs/metric/manifests.
- Symlink large local artifacts into `outputs/submission_ready_artifacts_20260428/` only when a script needs a stable path.
- Do not overwrite existing outputs; all new run roots must include a timestamp or refuse if the path exists.

Current shared-storage result:

- `/banach1/joe/share` contains previous learning outputs for CosMx, IMC, and CODEX.
- `/banach1/joe/share` does not contain IMC/CODEX/CosMx graph `.h5py` inputs, dataset subgraph masks, downstream figure output packets, or manuscript figure images in the scanned snapshot.
- Therefore no large shared-storage assets were copied into this repo during this pass.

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

Large raw outputs remain referenced by path and validated through committed checksums/metrics, not copied into git.
