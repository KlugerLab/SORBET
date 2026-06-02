# Manuscript Figure Reproducibility Runbook

This is the single end-to-end reference for regenerating every SORBET manuscript
figure from the staged pipeline outputs. It chains the upstream analyses, the
figure-asset builders, the faithful figure assembler, QA, and the writeup sync.

For per-figure input/status detail see `docs/FIGURE_DELIVERABLES_STATUS.md`; for
the Fig. 3 redesign rationale see `docs/NATURE_FIGURE_REDESIGN_REVIEW_20260528.md`.

---

## 0. Prerequisites (data roots)

All heavy inputs live outside the repo and are referenced by absolute path
(overridable as `make` variables). A figure rebuild needs read access to:

| Make variable | Default path | Contents |
|---|---|---|
| `SUBMISSION_STAGE_ROOT` | `/banach1/shay/submission_ready_20260428` | all staged run outputs (figures, baselines, explainability, downstream) |
| `COSMX_GRAPH_ROOT` | `/banach1/shay/CosMx_graphs` | per-graph OmicsGraph `.h5py` (marker expression) |
| `FAITHFUL_EXPLAINABILITY_ROOT` | `$(SUBMISSION_STAGE_ROOT)/explainability_runs/promoted_uncertainty_heuristic_model_faithful_idws_20260516_001` | model-faithful CNE embeddings + IDWS/CPS scores |
| `PROMOTED_FIGURE_PACKET_ROOT` | `$(SUBMISSION_STAGE_ROOT)/paper_figures/promoted_uncertainty_heuristic_20260525T_policyclean_001` | pre-rendered explainability PNGs consumed by some panels |
| `WRITEUP_IMAGE_ROOT` | `/home/shay/SORBET_writeup_rev/Wrteup/images` | destination for synced final figures |

The two **in-repo figure-asset trees** (see §2) are committed, so a routine
figure rebuild does **not** require regenerating them.

Python deps: `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `h5py`, `Pillow`.
Some upstream analyses (TCN, sparse CCA, CPS attribution) run in the
`sorbet:latest` Docker image — those recipes already embed `docker run`.

---

## 1. (Optional) Regenerate upstream analysis outputs

Only needed if the staged run outputs change. Each writes under
`SUBMISSION_STAGE_ROOT`.

```bash
make run-model-faithful-explainability EXECUTE=1   # CNE/IDWS/CPS embeddings
make run-tcn-analysis-model-faithful EXECUTE=1     # TCN panels (Docker)
make run-tcell-activation-recovery EXECUTE=1       # CosMx T-cell/MHC tests
make run-tcell-style-biology EXECUTE=1             # IMC/CODEX T-cell-style
make assemble-tcell-panel                          # T-cell panel composite
make run-sparse-cca-combined EXECUTE=1             # Fig. 5 marker programs (Docker)
make generate-paper-figures                        # promoted explainability packet
```

## 2. Build the in-repo figure assets

These produce the two committed trees the faithful assembler reads directly:

```bash
make build-pca-propensity-cache    # -> assets/explainability_cache/cosmx_pca_propensity.npz (+ .qa.json)
make extract-faithful-schematics   # preview crops; add FORCE=1 to overwrite committed crops
make prepare-faithful-figure-assets  # both of the above
```

- **PCA cache** (`scripts/build_pca_propensity_cache.py`): expression-space PCA +
  k-NN propensity for Fig. 3d/e and sfig.9. Uses `log10(non_normalized raw
  counts + 1)` — the transform that reproduces the manuscript panel and cited
  k-NN percentages. The `.qa.json` sidecar records explained variance, the k-NN
  responder-fraction medians, **and a depth-control robustness check**: when
  per-cell sequencing depth is regressed out (corr(PC1, log-total-counts)
  0.90 → 0.00), the separation is preserved (≈0.76 / 0.14 / 0.38), confirming
  the signal is not a depth artifact. Needs `/banach1`.
- **Schematics** (`scripts/extract_faithful_schematics.py`): crops the reused
  mechanism illustrations from the vendored original manuscript figures
  (`assets/manuscript_source_figures/`, writeup commit `a9c58c8`). Self-contained;
  defaults to a non-destructive preview.

## 3. Assemble the faithful figures

```bash
make assemble-faithful-main-figures         # Fig. 1–6
make assemble-faithful-supplement-figures   # all supplements
# or the marker figure alone:
make assemble-marker-prioritization-figure
```

Output root: `FAITHFUL_FIGURE_OUTPUT_ROOT` (timestamped). Each run also writes a
per-figure source-data CSV and updates `FAITHFUL_FIGURE_MANIFEST`.

## 4. QA

```bash
make qa-faithful-figures            # dimensions / presence vs manifest
make validate-figure-policy         # policy (final-only) checks
make validate-writeup-figure-paths  # every \includegraphics resolves
make submission-figure-qa           # assemble main+supp + all of the above
```

## 5. Sync into the writeup

```bash
make sync-writeup-figures            # dry-run (prints planned copies)
make sync-writeup-figures EXECUTE=1  # copy final figures into WRITEUP_IMAGE_ROOT
```

---

## One-shot rebuild (assets already present)

```bash
make regenerate-figures        # generate-paper-figures + main + supplement + QA
make submission-figure-qa      # full QA gate
make sync-writeup-figures EXECUTE=1
```

## Notes & gotchas

- **PCA normalization**: use `non_normalized` raw counts. `3_3_sub_pca_mislabelling.py`
  applies `log10(x+1)`; passing a bounded key (e.g. `spanorm_to_range`) collapses
  the PCA to the origin — the script now warns about this.
- The schematic crops and PCA cache are **committed canonical assets**; rerun the
  builders in §2 only when the source manuscript figures or staged embeddings change.
- `assemble-faithful-main-figures` does not pass `--allow-existing`; set
  `ALLOW_EXISTING=1` to overwrite an existing output root.
