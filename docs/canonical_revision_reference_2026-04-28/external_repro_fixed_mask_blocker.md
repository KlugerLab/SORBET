# External Repro Fixed-Mask Blocker

Generated: 2026-04-28 UTC

## Summary

The first external reproduction track used the copied external graph splits but canonical resampled
subgraphs. It completed all 150 folds, but did not reproduce the external AUROC claims.

Follow-up showed a major preprocessing mismatch:

- External raw final JSONs contain about 86 test subgraphs per fold.
- The first Track A rerun contained about 188 test subgraphs per fold.

I added a separate track, `track_a_external_splits_fixed_masks`, intended to rerun the external
split reproduction with the external fixed subgraph mask.

## Current Blocker

The reproduction bundle records the required fixed mask checksum:

- Expected mask: `microenvironment_Mean.S100B_10_50_0.p`
- Expected SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`

The same-name mask currently available on this server is not the same file:

- Available path: `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- Observed SHA256: `5ec3c5a764dc6ac8cd0a4f70f3a2041c026fac3a7f2e41fca07691f87ca2e452`

The fixed-mask rerun was stopped after a few repeat-0 folds once this checksum mismatch was found.
Those partial fixed-mask outputs are invalid for provenance and should not be summarized as Track A
evidence.

## 2026-04-28 Update

The exact external mask was later copied into:

- `/home/shay/revision/assets/reproduction_bundle/changed_docs/microenvironment_Mean.S100B_10_50_0.p`

Its SHA256 matches the expected external checksum:

- Observed SHA256: `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d`

However, rerunning `track_a_external_splits_fixed_masks` with this exact mask fails during fixed
subgraph preprocessing against the current `/banach1` graph files:

```text
IndexError: index 1945 is out of bounds for dimension 0 with size 1943
```

The graph files on this server are not byte-compatible with the external graph files used to
generate the mask. Example checksum mismatches:

| Graph | Expected external SHA256 | Current `/banach1` SHA256 |
|---|---|---|
| `run_5612_fov_1.h5py` | `f75216ce3bed7de796c0c8649f32946c914e7bab93502b6ae9589b009ad2ba69` | `9b99de5796c7ba23fc12eb144c61102ffdddbbd0dd9c579b2f77d877bcabf00c` |
| `run_5612_fov_11.h5py` | `762c963ae87208075d505b39f8e9cf8315a5065fea4954de0fceaaa52a750670` | `e6f717656501bf8c605da46e9a764e3c706727fd60fd800322a178ee12bf1106` |
| `run_5619_fov_17.h5py` | `b4042c5721429bf189381796529ddabde800e1d79c7e30382f98c7d56a13b77e` | `6e5756daf67a84c7a69892a2474ef6deb7a81a34003dee26c1ebad09fced39dd` |

The fixed-mask Track A run should remain paused until the exact external graph `.h5py` files, or
an exact preprocessed fixed-subgraph artifact generated from them, are available locally.

## Guardrail

`scripts/revision/run_external_repro_top_models_v1.py` now refuses to run
`track_a_external_splits_fixed_masks` unless the mask file SHA256 matches the expected external
checksum. The mask path can be overridden with:

```bash
export SORBET_EXTERNAL_FIXED_MASK=/path/to/microenvironment_Mean.S100B_10_50_0.p
```

## Next Action

Copy the exact fixed mask file from the external machine or its original provenance location, verify:

```bash
sha256sum "$SORBET_EXTERNAL_FIXED_MASK"
```

Then rerun only after the matching external graph files are also available and verified:

```bash
for worker in 0 1 2; do
  nohup setsid bash revision_outputs_external_repro_top_models_v1/provenance/launchers/track_a_fixed_masks_worker_${worker}.sh \
    > revision_outputs_external_repro_top_models_v1/provenance/logs/track_a_fixed_masks_worker_${worker}.log 2>&1 < /dev/null &
done
```

Do not start Track B until the fixed-mask Track A mismatch is resolved.
