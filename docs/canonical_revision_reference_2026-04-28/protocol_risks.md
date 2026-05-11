# Scientific protocol audit — correctness and reproducibility risks

**Scope:** Revision execution surface (`scripts/revision/run_pipeline.py` → `SORBET/revision/*`, shared `SORBET/learning/*`). Legacy Ray tuning and top-level scripts are included only where they affect integrity if re-invoked.

**Current Phase 2 hardening decisions:**

- thresholded manuscript-facing metrics use `fixed_0.5`
- all stochastic production paths must be recorded in `revision_outputs_repro_v2/provenance/seed_manifest.json`
- reasoning / TCN exports must use a persisted sampling plan rather than fresh stochastic resampling
- GPU reruns remain canonical, but residual CUDA nondeterminism is documented separately from seed control
- accepted composite figure assets under `/home/shay/assets/*.png` are layout references only; any computed panel inside those composites still requires code-backed or raw-data-backed provenance

**Evidence status (per constraints 5–6):**

| Status | Meaning here |
| --- | --- |
| **Already validated** | Recorded in `docs/validation_log.md`: automated tests, manifest/metric schema checks, self-figure compare, catalog export. |
| **Smoke-tested only** | Same log: live runs with `configs/smoke_hyperparams.json` and often `--split-idx 0`; exercises code paths, not manuscript hyperparameters or full folds. |
| **Full production-ready** | **Unclear** from repo alone: frozen historical learning outputs are now known to live under `/banach1/joe/share/outputs` for manuscript-facing `repeat_*/perf/default/*.json`, but a full re-train of all repeats/folds is not logged as completed inside this fork. |
| **Still missing** | Locked dependency set for bit-reproducible GPU runs; end-to-end regeneration of every manuscript figure from revision-only artifacts without `/banach1` dependencies. |

Passing tests do **not** imply scientific correctness; they constrain wiring and selected invariants.

---

## 1. Split logic audit

**What the fork does**

- **Repeated stratified K-fold (graph-level):** `SORBET/revision/splits.py::setup_repeated_folds` calls `learning.set_random_seed(random_seed + repeat)` then `learning.stratified_kfold_split(..., include_validation=True)` (`SORBET/learning/train_utils.py`). Splits are written via `learning.create_data_split_record` to `data_split.json` under each `repeat_*` directory (`SORBET/learning/experiment_management.py`).
- **Outer fold training:** `SORBET/revision/runtime.py::run_cv_training` takes `split[idx] = (train_ids, val_ids, test_ids)` and **merges train+val** for the final fit: `dataset_factory([*train_ids, *val_ids])` with test-only evaluation (`dataset` length 3 with duplicated test dataset per `train_model` contract).
- **Inner folds for epoch selection:** For outer fold `idx`, inner validation sets are built from `t[-1]` (the **outer test** partition) of every fold **except** `idx`, then rotated (`non_test_folds` / `inner_splits` in `run_cv_training` and `run_label_permutation`). Graph sets align with `train ∪ val` for that outer fold (standard K-fold partition), but inner boundaries are **fixed by the stored outer split**, not a re-drawn stratified split of `train ∪ val`.

**Integrity considerations**

| Severity | Issue | Files | Notes |
| --- | --- | --- | --- |
| **already validated (patient/CPID-level for current graph dir)** | The split code operates on graph IDs, but the executed audit maps the 47 graph files under `/banach1/joe/projects/SORBET/data/CosMx/graphs` to 47 unique patient `CPID`s and finds 0/50 stored folds with patient/CPID overlap between train+val and test. | `audit/cosmx_cpid_leakage_report.md`, `audit/cosmx_cpid_leakage_report.json`, `data_split.json` under `repeat_*`, `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/Run5612_TMA1_exprMat_file_annotated.csv`, `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/Run5619_TMA2_exprMat_file_annotated.csv`, `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/TMA_376_sample_mapping_simplified.csv`, `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/TMA_376_clinical_metadata.csv`, `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/README.md` | The raw metadata README states that `CPID` is the identifier carried into the clinical metadata, so the executed audit can be treated as patient-level for the current audited graph set. |
| **non-blocking** | `load_graph_label_map` iterates `sorted(os.listdir(graphs_dirpath))` — stable graph order for label map. | `SORBET/revision/splits.py` | — |

---

## 2. Hyperparameter tuning audit

**Revision CLI**

- `SORBET/revision/cli.py` does **not** expose Ray / Optuna tuning; production runs use fixed JSON from `parameter_space.json` and `default_hyperparams*.json` (see `docs/hyperparameter_matrix.md`).

**Legacy Ray path (still in tree)**

- `SORBET/learning/hyperparameter_optimization.py::objective` builds `train_ds` and `test_ds` with the **same** `train_ids` for both (`TorchOmicsDataset(..., train_ids, ...)` twice). `val_ids` from the split loop is unused for training/eval in that objective. That is **optimistic leakage** if this path were used for model selection.
- The same function references `processed_dirpath`, which is **not** defined in `objective`’s parameter list or body as shown — a live call would raise `NameError` unless an outer scope injects it (none visible). Treat as **broken / unsafe** if re-enabled.

| Severity | Issue | Files | Minimal fix (conceptual) |
| --- | --- | --- | --- |
| **non-blocking** (for current revision runner) | Ray objective not wired through `run_pipeline.py`. | `SORBET/revision/cli.py`, `SORBET/learning/hyperparameter_optimization.py` | Document “do not use for submission” or fix `val_ids` / `processed_dirpath` before any tuning reintroduction. |
| **blocker** | If manuscript results were ever produced by this **objective** as written, reported tuning scores would be invalid. | `SORBET/learning/hyperparameter_optimization.py` | Confirm provenance from lab notes / Ray logs; if unknown, mark **unclear** and re-run tuning with a corrected objective only if required. |

**Epoch selection (not full HPO)**

- `run_cv_training` / `run_batch_holdout_training` / `run_label_permutation` call `_select_best_epoch`, which minimizes **mean validation loss** across inner folds (`SORBET/revision/runtime.py`). That is a form of tuning on inner validation; test remains outer holdout — **acceptable** if described honestly. Final epoch count is then applied to the merged train+val fit.

---

## 3. Evaluation protocol audit

| Severity | Issue | Files | Why it matters |
| --- | --- | --- | --- |
| **should-fix-before-submission** | `train_model` selects the best restart using `upd_cv = cross_validate and val_loss[-1][1] < best_loss` but updates `best_loss` with **`np.mean(train_loss[-1])`**, not validation loss (`SORBET/learning/train.py`). With `restarts > 1`, the chosen restart may **not** be the one with best validation performance. | `SORBET/learning/train.py` | Biased or noisy model choice; affects AUROC/PR in `perf/*/split_*.json`. |
| **non-blocking** | Default CosMx `restarts` is 1 per `docs/hyperparameter_matrix.md`, so the bug may **not** bite current defaults. | `configs/...` (external), `docs/hyperparameter_matrix.md` | Still a footgun for IMC/CODEX or any `restarts` edit. |
| **should-fix-before-submission** | `run_combined_training` passes **three identical** graph lists as train / val / test (`dataset_factory(graph_ids)` × 3). Validation tracks a dataset with the **same graphs** as training (separate dataset objects, same IDs). | `SORBET/revision/runtime.py::run_combined_training` | Intended for embedding / reasoning, not unbiased performance; do not report held-out metrics from this run. Figure targets: `docs/figure_manifest.yaml` **fig.3.tissue_prioritization** uses `sample-embeddings` after `fit-combined`. |
| **non-blocking** | `_safe_roc_auc` returns `-1.0` when a single class appears in graph-level aggregation (`SORBET/revision/runtime.py`). Downstream summaries must treat `-1.0` as invalid, not as a real AUROC. | `SORBET/revision/runtime.py`, `SORBET/revision/reporting.py` | Misinterpretation in tables. |

**Metric thresholding**

- `SORBET/revision/metrics.py::compute_binary_metrics` now defaults to `threshold_strategy="fixed_0.5"`.
- The legacy `midpoint` strategy is still available as an explicit compatibility option and remains data-dependent because it uses the min/max of predictions in that evaluation slice.

---

## 4. Patient-level fold / holdout audit

| Component | Patient-aware? | Files / commands |
| --- | --- | --- |
| GNN CV / permutation / batch holdout | **No** — operates on graph string IDs, and for CosMx those graph IDs are **not** patient IDs. | `run_cv_training`, `run_label_permutation`, `run_batch_holdout_training`, `batch_holdout_split` (`SORBET/revision/runtime.py`, `SORBET/revision/splits.py`) |
| TCN panels / marker analyses | **Yes** — `create_patient_folds` with key `(run_id, fov_id)` and `np.random.default_rng(seed)`. | `4_tcn_analysis_combined_script.py` (and mirrored `SORBET/revision/splits.py::create_patient_folds` for reuse) |
| Batch holdout | Selector substrings (`--train-selector`, `--test-selector`) on graph IDs. | `python scripts/revision/run_pipeline.py ... batch-holdout ...` (`docs/validation_log.md` smoke) |

| Severity | Issue | Files | How to verify |
| --- | --- | --- | --- |
| **already validated (patient/CPID-level for current graph dir)** | For the audited graph directory, the stored graph set is patient-disjoint by `CPID`: 47 graphs map to 47 unique `CPID`s, all 50 stored folds have zero patient/CPID overlap, and `run_5612` vs `run_5619` batch holdout has zero patient/CPID overlap. | `audit/cosmx_cpid_leakage_report.md`, graph naming under `--graphs-dirpath`, `data_split.json`, CosMx metadata under `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/` | Reproduce with `python scripts/revision/audit_cosmx_cpid_overlap.py`. |
| **non-blocking** | `run_5612` vs `run_5619` are batch/run selectors in code rather than a dedicated patient-grouped splitter. For the current audited graph directory, however, that split is already verified as patient-disjoint by the metadata join. | Same | Keep the audit report path with any manuscript claim so the conclusion stays tied to the audited graph set. |

---

## 5. Permutation logic audit

**Pipeline**

1. `run_label_permutation` → `prepare_subgraph_inputs(..., permute_graph_labels=True)` → `preprocess_subgraphs_for_torch` (`SORBET/learning/dataset.py`).
2. Permuted labels are read back from `.pt` files into `permuted_label_mapping`, written to `permutation.csv`, splits to `split.json` via `create_permutation_split` (`SORBET/revision/splits.py`).

| Severity | Issue | Files | How to verify |
| --- | --- | --- | --- |
| **blocker** | **Global RNG is not seeded before** `np.random.permutation(len(_labels))` in `preprocess_subgraphs_for_torch` when `permute_graph_labels=True`. `run_label_permutation` loads `random_seed` from hyperparameters **after** `prepare_subgraph_inputs` would need it; `prepare_subgraph_inputs` does not call `set_random_seed` first. | `SORBET/revision/runtime.py::run_label_permutation`, `SORBET/learning/dataset.py` (lines ~154–167) | Two cold runs with identical CLI: compare `permutation.csv` — if they differ, the graph-level null is not reproducible. |
| **should-fix-before-submission** | First pass over graphs for permutation uses **`os.listdir` order** (unsorted). Assignment of shuffled labels to graph IDs follows that order; cross-OS reproducibility is weaker than with `sorted(os.listdir(...))`. | `SORBET/learning/dataset.py` | Same as above across machines. |
| **non-blocking** | After labels are fixed on disk, `create_permutation_split` calls `learning.set_random_seed(random_seed)` before `stratified_kfold_split` — split reproducibility is OK **given** a fixed `permutation.csv`. | `SORBET/revision/splits.py::create_permutation_split` | — |

**CLI gap:** `fit-permutation` has no `--random-seed` flag (`SORBET/revision/cli.py`); seed only via JSON (`random_seed` in hyperparameters). Wrapper `1_2_fit_permuted_model.py` also does not pass `random_seed=` into `run_label_permutation`.

---

## 6. Aggregation / graph construction / identifier consistency audit

| Severity | Issue | Files | Notes |
| --- | --- | --- | --- |
| **non-blocking** | Graph-level predictions aggregate subgraph scores with configurable strategy (`mean`, `median`, `vote`, …). | `SORBET/revision/runtime.py::aggregate_graph_predictions`, `run_learning_ablation` | Manuscript must state which strategy matches reported numbers (`docs/figure_manifest.yaml` / perf stems). |
| **non-blocking** | `graph_id_from_any` normalizes IDs from `processed_file_names` (`SORBET/revision/identifiers.py`). Tests exist under `SORBET/tests/revision_identifiers_test.py` (**smoke-tested** suite). | — | Mismatch would mis-assign labels in aggregation. |
| **should-fix-before-submission** | `create_cell_sampling_distribution` default `ofpath=None` uses **`time.time()`** in the filename (`SORBET/revision/runtime.py`). Content is deterministic given sorted iteration; path is not a stability concern for logic, only clutter. | — | Pass explicit `ofpath` under `revision_outputs/...` if audit trails must list inputs. |
| **unclear** | Multiple graph variants (`docs/hyperparameter_matrix.md`: radius / Delaunay) imply **separate** `--graphs-dirpath` runs; mixing variants in one summary would confound aggregation. | `docs/hyperparameter_matrix.md`, `write_metric_summary_csv` inputs | Confirm which directory fed each figure (`docs/figure_manifest.yaml` **required_inputs**). |

---

## 7. Reproducibility audit

### Config

- **Single source:** `configs/revision_default.yaml` (+ `--config` or `SORBET_REVISION_CONFIG`). For frozen historical learning outputs, the compatibility override `configs/revision_shared_outputs.yaml` points `project_outputs_root` at `/banach1/joe/share/outputs` (`SORBET/revision/config.py`, `README.md`).
- **Risk:** Submission on another machine requires path overrides; **no** automated `ensure_exists(strict=True)` in CLI before heavy jobs.

### Seeds

- Fold creation: `setup-folds` → `--random-seed` (`SORBET/revision/cli.py` → `setup_repeated_folds`).
- Training: `random_seed` from hyperparameters JSON (`load_training_hyperparameters` in `SORBET/revision/runtime.py`).
- Gaps: permutation preprocess (Section 5); optional explicit seed for **subgraph** `np.random.choice` after global seeding (`SORBET/learning/dataset.py::_resample_subgraphs`).

### Environment

- `requirements.txt` pins `torch==1.13.1`, `ray[tune]==2.6.2`, upper cap `matplotlib<3.10`, `numpy<2.0`; many packages **unpinned** (`scipy`, `pandas`, `scikit-learn`, …).
- `train_utils.set_random_seed` sets `torch.use_deterministic_algorithms(True, warn_only=True)` — **residual nondeterminism** possible on GPU; `CUBLAS_WORKSPACE_CONFIG` is warned if unset (`SORBET/learning/train_utils.py`).

### Figure provenance

| Figure id (`docs/figure_manifest.yaml`) | Command(s) in manifest | Integrity note |
| --- | --- | --- |
| fig.1.overview_perf | `summarize-performance` | Depends on which `repeat_*/perf/<stem>/*.json` exist under `project_outputs_root`. |
| fig.2.performance | `python 1_3_plot_performance.py ...` | **Not** routed through `run_pipeline.py` — bypasses revision CLI; must manually align `--config` env with script args. Submission-path v2 currently uses `--skip_augur` because the repeated-CV Augur implementation is operationally too slow for a full `10 x 5` rerun on this server. |
| fig.3.tissue_prioritization | `sample-embeddings` + numbered plot scripts | Combined model protocol (Section 3). |
| fig.4 / fig.5 | `scripts/revision/run_tcn_figures.py` | Inputs from `archive_root` pickle/npz/csv — **external** to learning `revision_outputs`. |
| fig.6.additional_datasets | `fit-cv` for IMC and CODEX | Full fold matrix **not** smoke-logged for manuscript defaults in `docs/validation_log.md`. |

---

## 8. Ranked list of blocking risks

Ordered by severity for **submission integrity** (protocol / reproducibility, not biological truth).

### 1 — Label permutation RNG not controlled before shuffle

| Field | Detail |
| --- | --- |
| **Severity** | **blocker** |
| **Why it matters scientifically** | Null / label-randomization inference requires a **defined** stochastic mechanism. Unseeded `np.random.permutation` breaks reproducibility of the null and can invalidate comparison to the real model. |
| **Exact files** | `SORBET/revision/runtime.py` (`run_label_permutation` call order), `SORBET/learning/dataset.py` (`preprocess_subgraphs_for_torch`, `permute_graph_labels` branch) |
| **How to verify** | Run `fit-permutation` twice from a clean process; `diff permutation.csv`. Or fix seed, run twice, expect byte-identical `permutation.csv` / `split.json`. |
| **Minimal fix** | Call `learning.set_random_seed(seed)` **before** `prepare_subgraph_inputs` when `permute_graph_labels` is true; optionally sort graph file list before building `_graph_ids`. Thread explicit `random_seed` from CLI. |

### 2 — Best-restart selection ignores validation loss in CV mode

| Field | Detail |
| --- | --- |
| **Severity** | **blocker** *if* `restarts > 1` with `cross_validate=True`; **non-blocking** if all production JSONs use `restarts == 1` (CosMx default per `docs/hyperparameter_matrix.md` — **verify external JSONs**). |
| **Why it matters scientifically** | Wrong restart choice shifts test-set predictions and AUROC/PR without any split leakage — a silent modeling error. |
| **Exact files** | `SORBET/learning/train.py` (restart loop, `upd_cv` / `best_loss` update) |
| **How to verify** | Inspect the actual hyperparameter JSONs used for production runs. The shared output tree `/banach1/joe/share/outputs` currently exposes `default_hyperparams.json`; dataset-specific default JSON provenance beyond that is **unclear** and should be recorded explicitly in the run log. If `restarts > 1`, compare current selection vs selecting `argmin` of final `val_loss[-1][1]`. |
| **Minimal fix** | When `cross_validate`, compare and store `best_loss` using **validation** loss (and keep train loss only for logging). |

### 3 — Ray hyperparameter objective (legacy)

| Field | Detail |
| --- | --- |
| **Severity** | **blocker** *if* reported numbers depended on this tuner; **non-blocking** for current `run_pipeline.py` surface. |
| **Why it matters scientifically** | Training on the same IDs twice as “train” and “test” inflates scores; undefined `processed_dirpath` prevents trustworthy reruns. |
| **Exact files** | `SORBET/learning/hyperparameter_optimization.py::objective` |
| **How to verify** | Provenance from project notes; grep archived configs for `hyperparameter_optimization(` invocation. |
| **Minimal fix** | Use `val_ids` for the held-out `TorchOmicsDataset`; pass real `subgraph_dirpath`; add a test that fails on leakage. |

### 4 — Patient / batch leakage ambiguity for graph-level protocols

| Field | Detail |
| --- | --- |
| **Severity** | **non-blocking for the current audited graph set** |
| **Why it matters scientifically** | Inflated performance if correlated graphs straddle train/test or batch selectors. |
| **Exact files** | `SORBET/revision/splits.py`, `SORBET/revision/runtime.py` (`run_cv_training`, `run_batch_holdout_training`), graph inputs listed in `docs/figure_manifest.yaml` |
| **How to verify** | Reproduce `audit/cosmx_cpid_leakage_report.md` with `python scripts/revision/audit_cosmx_cpid_overlap.py`. That command joins `data_split.json` graph IDs to the CosMx metadata files under `/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata/`: first `Run5612_TMA1_exprMat_file_annotated.csv` and `Run5619_TMA2_exprMat_file_annotated.csv` (`fov`, `CPID`), then `TMA_376_sample_mapping_simplified.csv` and `TMA_376_clinical_metadata.csv`. The metadata README states that `CPID` is the identifier carried into the clinical metadata. |
| **Minimal fix** | Keep the audit report with the submission bundle so the patient/CPID interpretation stays tied to the audited graph set. |

### 5 — Listdir order in permutation label assignment

| Field | Detail |
| --- | --- |
| **Severity** | **should-fix-before-submission** |
| **Why it matters scientifically** | Same seed can yield different label swaps on different filesystems — weakens multi-site reproducibility. |
| **Exact files** | `SORBET/learning/dataset.py` (`permute_graph_labels` first loop) |
| **How to verify** | Permutation on two OSes or Python builds; compare `permutation.csv`. |
| **Minimal fix** | Replace `os.listdir` with `sorted(os.listdir(...))` when building `_graph_ids` / `_labels`. |

### 6 — Combined training is not a held-out evaluation protocol

| Field | Detail |
| --- | --- |
| **Severity** | **should-fix-before-submission** for any narrative implying unbiased performance from `fit-combined`; **non-blocking** for purely exploratory embeddings. |
| **Why it matters scientifically** | Train/val/test share identical graph sets — no generalization measure from that run alone. |
| **Exact files** | `SORBET/revision/runtime.py::run_combined_training`, `docs/figure_manifest.yaml` (**fig.3**) |
| **How to verify** | Read `fit-combined` code path and figure caption; ensure text matches. |
| **Minimal fix** | Text / methods only (no code change) unless a held-out eval is added — user asked to avoid broad rewrites. |

### 7 — Environment and GPU determinism

| Field | Detail |
| --- | --- |
| **Severity** | **non-blocking** for typical reporting; **should-fix-before-submission** if claiming bit-identical reruns. |
| **Why it matters scientifically** | Floating nondeterminism can shift decision metrics at margins. |
| **Exact files** | `requirements.txt`, `SORBET/learning/train_utils.py`, `build_sorbet_docker.sh` (if used) |
| **How to verify** | Multiple GPU runs with full seeds and `CUBLAS_WORKSPACE_CONFIG`; compare `perf/*.json`. |
| **Minimal fix** | Pin all scientific stack versions; document acceptable variance; set `warn_only=False` only if stable. |

---

## Appendix — Commands tied to this audit

```bash
# Config surface (revision fork only)
python scripts/revision/run_pipeline.py --config configs/revision_default.yaml show-config

# Automated checks (already validated per validation log)
pytest -q SORBET/tests/revision_*

# Permutation reproducibility probe (expect failure today if Section 8 item 1 unfixed)
python scripts/revision/run_pipeline.py --config configs/revision_default.yaml fit-permutation --dataset IMC \
  --normalization-key z-normalize --output-dirpath /tmp/perm_a ...
python scripts/revision/run_pipeline.py --config configs/revision_default.yaml fit-permutation --dataset IMC \
  --normalization-key z-normalize --output-dirpath /tmp/perm_b ...
diff /tmp/perm_a/permutation.csv /tmp/perm_b/permutation.csv
```

**Figures explicitly tied to risks above:** `docs/figure_manifest.yaml` entries **fig.3** (combined + embeddings), **fig.6** (`fit-cv`), any figure consuming `repeat_*/perf/*/split_*.json` (**fig.1**, **fig.2**).
