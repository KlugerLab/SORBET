# Manuscript Reproduction: Step-by-step instructions to reproduce every result in the SORBET manuscript

This file provides a step-by-step guide to reproducing the results of the associated manuscript, with their associated compute cost. The manuscript analyzed three datasets: a melanoma dataset (CosMx, 47 patients), an NSCLC dataset (IMC, 29 patients) and a colorectal cancer dataset (CODEX, 35 patients). Each patient has one graph, so every split is patient-level.

The scripts are broken up into chronological stages. Stage 0 pre-processes the data. Stage 1 evaluates the model's performance and includes scripts for running the sensitivity analysis and baselines. Stage 2 refits the model on all available data. Stages 3-5, which build on Stage 2's fitted model, run the CPS, TCN and sCCA analyses, respectively.

Every script documents its inputs, options and outputs (`python3 scripts/<script> --help`; the `.sh` drivers in their header comments).

All stages may be re-run given the inputs from the previous stages (either as published or independently re-run). The published data includes all intermediates for reproduction of individual stages. Each deposit archive unpacks at the repository root and restores its own paths (`data/<cohort>/`, `outputs/<cohort>/learning/`, `outputs/`); the deposit's `README.md` lists the archives and their checksums.

## Setup

Run everything **from the repository root** in the Docker image (README), with the root on the import path:

    export PYTHONPATH=$(pwd)        # the image sets it
    mkdir -p logs

**`external/` and `resources/`** are not part of the GitHub repository, because of the licenses of the published code and data they hold. Both are distributed with the code archive (README). Place both at the repository root. Their READMEs give the sources, versions and checksums (`external/README.md`, `resources/gene_sets/README.md`, `resources/marker_categories/README.md`).

**Threads.** The `.sh` drivers set the BLAS / OpenMP threads of each job. Before running a script directly with `python3` on a machine with more than 128 cores, cap them: the OpenBLAS bundled with numpy / scipy aborts above 128 threads.

    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6

**Check the install** (CPU, a few minutes each):

    python3 scripts/smoke_test_preprocessing.py && python3 scripts/smoke_test_patch_models.py --quick && \
        python3 scripts/smoke_test_baselines.py && python3 scripts/smoke_test_reasoning.py

**GPUs.** The drivers take a list of GPU slots (`GPUS`); repeat an index to run several jobs on one GPU ("1 1 2 2"). `scripts/gpu_pool.sh` hands each slot the next job. Every driver writes its jobs to `logs/<run>_<time>/jobs.txt`, and each job's log next to it.

**Per-dataset settings** come from `scripts/presets.sh` (`DATASET=imc|cosmx|codex`); any of them can be overridden from the environment. Sourcing it for another dataset replaces the previous dataset's values and keeps any set by hand.

| | IMC | CosMx | CODEX |
|---|---|---|---|
| raw inputs | `data/IMC/raw_data/` | `data/CosMx/raw_data/` | `data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` |
| graphs (`G`) | `data/IMC/graphs/` | `data/CosMx/graphs/` | `data/CODEX/graphs/` |
| locations (`LOC`) | `data/IMC/cell_locations.p` | `data/CosMx/processed_data/combined_polygons.p` (0.18 um/px) | `data/CODEX/cell_locations.p` (0.377442 um/px) |
| feature key (`KEY`) | `asinh_c5_rq995` | `pearson_c5` | `log_p100_zc4` |
| baselines' key (`BKEY`) | `asinh_c5_rq995` | `pearson_c5` | `log_p100_zc4` |
| partition anchor | `Cell_148Nd_PANCK` | `Mean.S100B` | `CD20` |
| learning dir (`L`) | `outputs/IMC/learning/` | `outputs/CosMx/learning/` | `outputs/CODEX/learning/` |
| labels (0 / 1) | NDB / DCB | Non-responder / Responder | DII / CLR |

## Compute

GPU-hours are measured on an NVIDIA RTX A4500 (20 GB) with several jobs per GPU where memory allows; most jobs need 2-6 GB. "CPU" steps need no GPU. Times are approximate.

| Step | IMC | CosMx | CODEX | Notes |
|---|---|---|---|---|
| Stage 0: preprocessing | CPU, minutes | CPU, minutes | CPU, minutes | |
| Reference model (5 seeds x 10 repeats x 5 folds) | ~0.6 GPU-h | ~1.2 GPU-h | ~1.2 GPU-h | partition banks cached after the first fit |
| Full ablation ladder | ~8 GPU-h | ~28 GPU-h | ~28 GPU-h | includes the reference; learned convolutions 1 job per GPU |
| Ladder null rows at their defaults (null_shuffle and null_rewire 20 seeds each, null_labels 10; 50 x 10 repeats = 500 jobs) | ~2.5 GPU-h | ~18 GPU-h | ~9 GPU-h | measured from the driver logs, 2 jobs per GPU; null_rewire is the slowest |
| Generic baselines, clinical biomarkers | CPU, hours | CPU, hours | CPU, hours | Cell-MIL and attention-MIL dominate |
| Published baselines, GPU methods | ~10 GPU-h | ~20 GPU-h | ~40 GPU-h | SPACE-GM dominates; its jobs are single-core CPU-bound, so 2-3 share a GPU at no loss |
| Published baselines, CPU methods | ~1 h | ~3 h | ~2.5 h | CellCnn, CITRUS, Augur |
| CosMx slide hold-out | | ~0.1 GPU-h | | reference, generic, published, clinical |
| Reports (1_5 - 1_13) | CPU, minutes | CPU, minutes | CPU, minutes | |
| Stage 2: combined model | GPU, minutes | ~1 GPU-h | ~1 GPU-h | |
| Stages 2-4 | CPU, hour | CPU, hour | CPU, hour | 3_1 with 1000 permutations: CODEX hours on CPU |
| Stage 5: sCCA null (1000 permutations) | ~45 GPU-h | ~44 GPU-h | ~27 GPU-h | GPU-bound; ~3 jobs saturate a GPU; all three at once on 8 GPUs took 14.5 h |
| Stage 5: sCCA directions refit (5_9) | | ~1.3 GPU-h | | 390 jobs (13 rows x 3 seeds x 10 repeats), ~23 s each, 2 per GPU |

## Stages 0 and 1: per dataset

Paste these first.

**Resources.** These variables set the GPUs available for fitting. The example below is for a machine with 8 GPUs, numbered 0 to 7. With 20 GB of GPU memory, two jobs typically fit on each GPU for most tasks. For the learned convolutions, we typically drop to a single job per GPU.

```bash
GPUS_LIGHT="0 0 1 1 2 2 3 3 4 4 5 5 6 6 7 7"                  # cached models: 2 jobs per GPU
GPUS_CONV="0 1 2 3 4 5 6 7"                                  # learned convolutions: 1 job per GPU
GPUS_PUB="0 0 0 1 1 1 2 2 2 3 3 3 4 4 4 5 5 5 6 6 6 7 7 7"   # published methods: 3 jobs per GPU (SPACE-GM is CPU-bound)
```

**Models.** These variables define the models fitted on each dataset. Most datasets fit the same set of models, with a small number of extra models (`EXTRA_*`).

```bash
CONV="sage gcn gin gat gatv2 sgcproj"
LIGHT="ref base kern null_shuffle null_rewire null_labels std_all \
stat_mean stat_max stat_q90 stat_q75 stat_meanmax mix_fixed pool_mix pool_softmax pool_attn calib_none \
hops1 hops3 hops4 sgconv ppr ppr_only agg_max agg_maxstd kern_sm knn4 knn10 knn15 delaunay radius15 radius25 \
patch40 patch120 patch160 patch320 patch_whole level80 marker_none readout_uniform \
C0.001 C0.003 C0.01 C0.03 C0.3 C1 ep100 ep1000 clip0 clip3 clip10 bn1 frac25 frac50 frac75 ref_seeds \
bank1 bank5 noise10 noise20 noise30"
EXTRA_cosmx="anchor_cd3 anchor_cd45 anchor_dapi anchor_axl anchor_cxcl9 anchor_malat1 anchor_hbb drop_slide drop_sex"
EXTRA_imc="correct anchor_cd8 anchor_cd3 anchor_dna anchor_hist3"
EXTRA_codex="anchor_ck anchor_nak anchor_chga anchor_cd3 anchor_cd68"
```

`scripts/1_3_ablation_study.sh` lists what each row changes. The `ref` row is the reference model (SORBET).

The ladder driver refits every row in `FIT` (default: `ROWS`), even when its outputs are complete. To add or rerun rows, set `FIT` to those rows only; `ROWS` can still list every row for the comparison. `NULL_FROM` extends the null rows without refitting their earlier seeds.

**Splits.** To reproduce the published numbers, use the published `repeat_*/data_split.json` files and their `cv_plan.json`, and skip `1_0`. They are in the review deposit (`sorbet_release`) and will move to Zenodo on publication. The published splits were drawn without a seed and cannot be regenerated. `1_0 --seed 0` draws new, reproducible splits (10 repeats x 5 folds), which differ from the published ones. `1_0` also writes a `cv_plan.json` for its splits. Do not mix the two in one directory.

### CosMx

```bash
# stage 0: raw CosMx exports -> processed tables (crop of adjacent cores, >= 100 transcripts, radius graphs) and
# Supplementary Figs. 2 and 3
# clinical input: cosmx_patient_metadata.csv, one row per patient (the row is the patient; no identifier): the study's
# clinical columns and the patient's FOVs per run (TMA_5612, TMA_5619). The same file in data/CosMx/raw_data/
# 4_metadata/ (read by 0_preprocess_cosmx_summary.py, which prints its md5) and data/CosMx/processed_data/
# (read by 0_preprocess_cosmx_melanoma.py and 1_8_clinical_confounding.py)
python3 scripts/0_preprocess_cosmx_summary.py           # writes data/CosMx/processed_data/ (--write_processed <dir> --check: compare with it instead)
python3 scripts/0_preprocess_cosmx_melanoma.py
python3 scripts/0_preprocess_cosmx_polygons.py          # needs the graphs
python3 scripts/1_0_setup_model.py data/CosMx/graphs/ outputs/CosMx/learning/ --seed 0   # new splits; for the published ones, skip this (see Splits)
# cell types for the feat_types row (and stage 4). The scVI-integrated AnnData files in processed_data/ are deposited
# inputs and are not rebuilt here
python3 scripts/4_0_cell_states.py outputs/CosMx/reasoning/ data/CosMx/graphs/ \
    --h5ad 5612:data/CosMx/processed_data/adata_combined_fovs_scvi_1.h5ad 5619:data/CosMx/processed_data/adata_combined_fovs_scvi_2.h5ad

# the ablation ladder: light rows (incl. ref), learned convolutions, cell-identity rows
DATASET=cosmx ROWS="$LIGHT $EXTRA_cosmx" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_light.log
DATASET=cosmx ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_conv.log
DATASET=cosmx FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

# baselines. The first command audits the raw panels used by the tissue summed counts (run bl_pseudobulk_counts): it
# reads marker names and exits before fitting
python3 scripts/1_2_fit_generic_baselines.py data/CosMx/graphs/ outputs/CosMx/learning/ pearson_c5 --check_count_panel
python3 scripts/1_2_fit_generic_baselines.py data/CosMx/graphs/ outputs/CosMx/learning/ pearson_c5 --counts
python3 scripts/1_4_clinical_biomarker.py cosmx 2>&1 | tee logs/clinical_cosmx.log
DATASET=cosmx GPUS="$GPUS_PUB" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_cosmx.log
GPUS="$GPUS_LIGHT" bash scripts/1_4_cosmx_slide_holdout.sh 2>&1 | tee logs/slide_cosmx.log    # train on one slide, test on the other

# one table with every row and baseline (no fitting)
DATASET=cosmx ROWS="$LIGHT $CONV $EXTRA_cosmx feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_all.log
```

### IMC

```bash
# stage 0: graphs and cell coordinates
python3 scripts/0_preprocess_imc_nsclc.py
python3 scripts/0_preprocess_imc_locations.py
python3 scripts/1_0_setup_model.py data/IMC/graphs/ outputs/IMC/learning/ --seed 0   # new splits; for the published ones, skip this (see Splits)
# cell types for the feat_types row (and stage 4)
python3 scripts/4_0_cell_states.py outputs/IMC/reasoning/ data/IMC/graphs/ --gates resources/marker_categories/gates_imc.csv --key asinh_c5_rq995

# the ablation ladder: light rows (incl. ref), learned convolutions, cell-identity rows
DATASET=imc ROWS="$LIGHT $EXTRA_imc" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_light.log
DATASET=imc ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_conv.log
DATASET=imc FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

# baselines
python3 scripts/1_2_fit_generic_baselines.py data/IMC/graphs/ outputs/IMC/learning/ asinh_c5_rq995
python3 scripts/1_4_clinical_biomarker.py imc 2>&1 | tee logs/clinical_imc.log
DATASET=imc GPUS="$GPUS_PUB" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_imc.log

# one table with every row and baseline (no fitting)
DATASET=imc ROWS="$LIGHT $CONV $EXTRA_imc feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_all.log
```

### CODEX

```bash
# stage 0: graphs and cell coordinates
python3 scripts/0_preprocess_codex_crc.py               # each patient's 4 cores side by side in one graph
python3 scripts/0_preprocess_codex_locations.py
python3 scripts/1_0_setup_model.py data/CODEX/graphs/ outputs/CODEX/learning/ --seed 0   # new splits; for the published ones, skip this (see Splits)
# cell types for the feat_types row (and stage 4)
python3 scripts/4_0_cell_states.py outputs/CODEX/reasoning/ data/CODEX/graphs/ --table data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv

# the ablation ladder: light rows (incl. ref), learned convolutions, cell-identity rows
DATASET=codex ROWS="$LIGHT $EXTRA_codex" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_light.log
DATASET=codex ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_conv.log
DATASET=codex FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

# baselines
python3 scripts/1_2_fit_generic_baselines.py data/CODEX/graphs/ outputs/CODEX/learning/ log_p100_zc4
python3 scripts/1_4_clinical_biomarker.py codex 2>&1 | tee logs/clinical_codex.log
DATASET=codex GPUS="$GPUS_PUB" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_codex.log

# one table with every row and baseline (no fitting)
DATASET=codex ROWS="$LIGHT $CONV $EXTRA_codex feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_all.log
```

**Published baselines** need their code first (`bash external/fetch_<method>.sh`; `external/README.md`). `METHODS="spacegm s3cima cytocommunity heist nepsta"` (GPU) or `METHODS="cellcnn citrus augur"` (CPU) runs a subset; `CPU_WORKERS` sets how many CPU jobs run at once; `SUMMARY_ONLY=1` rewrites the summary. Augur writes four read-outs per fit: `_top` (the cell type with the highest training Augur AUC; the main row) and `_augur`, `_mean`, `_cells` (combinations over cell types; supplementary). `METHODS=augur ARGS_AUGUR="--rescore_only"` re-scores an earlier Augur fit from its cached R outputs, without R. It checks that the earlier read-outs are reproduced exactly.

### Reference model only

To fit only the core SORBET model (the reference, without the ladder), run:

```bash
DATASET=<ds> SEEDS="0 1 2 3 4" NAME=abl_<ds>_ref ARGS="--save_models" GPUS="$GPUS_LIGHT" bash scripts/1_1_fit_sgc_model.sh
```

These are the same runs as the ladder's `ref` row.

## Checks and stage 1 reports

```bash
python3 scripts/0_cell_accounting.py                               # stage 0, after all three cohorts: cells dropped at graph building (Supplementary Table 1)
python3 scripts/1_5_check_runs.py                                  # every job complete? (--since <YYYY-MM-DD_HHMM>)
GPUS="$GPUS_LIGHT" bash scripts/rerun_jobs.sh logs/<run>_<time>/jobs_failed.txt   # rerun failed jobs (after OOM: $GPUS_CONV, one job per GPU)

# CosMx clinical confounding: 1_8 writes the batch labels, the batch model is fitted on them, and 1_8 again adds its AUROC
python3 scripts/1_8_clinical_confounding.py cosmx
DATASET=cosmx NAME=batch_cosmx SEEDS="0 1 2" ARGS="--label_file outputs/report/batch_labels_cosmx.csv" GPUS="$GPUS_LIGHT" bash scripts/1_1_fit_sgc_model.sh
python3 scripts/1_8_clinical_confounding.py cosmx

# tissue heterogeneity of the reference's out-of-fold predictions
python3 scripts/1_7_tissue_heterogeneity.py outputs/IMC/learning/ --run "abl_imc_ref_p_s{seed}_C0.1" --all_maps --label_names NDB DCB
python3 scripts/1_7_tissue_heterogeneity.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1" --all_maps \
    --categories outputs/report/clinical_cosmx.csv --category_column best_response --label_names Non-responder Responder
python3 scripts/1_7_tissue_heterogeneity.py outputs/CODEX/learning/ --run "abl_codex_ref_p_s{seed}_C0.1" --all_maps --label_names DII CLR
# prediction variance across partition draws (Supplementary Table 13; reads the same _p runs)
python3 scripts/1_13_partition_variance.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1"
python3 scripts/1_13_partition_variance.py outputs/IMC/learning/   --run "abl_imc_ref_p_s{seed}_C0.1"
python3 scripts/1_13_partition_variance.py outputs/CODEX/learning/ --run "abl_codex_ref_p_s{seed}_C0.1"

# reports -> outputs/report/
python3 scripts/1_6_report_performance.py --include generic clinical     # performance, ROC / PR / calibration (Supplementary Figs. 5-6), controls
python3 scripts/1_9_overfitting.py --include generic                     # train vs test, parameters, seed SD (Supplementary Fig. 10)
python3 scripts/1_10_ablation_figure.py --xlim 0.3                        # ablation forest plots (Supplementary Figs. 7-8)
python3 scripts/1_11_signal_location.py                                  # clustering of the evidence across cohorts (Supplementary Fig. 14b; after 1_7 on all three)
python3 external/diagnose_published.py                                   # per-run diagnostics of every method (constant folds, HEIST epoch 0, null position)
python3 external/diagnose_citrus.py outputs/IMC/learning/ asinh_c5_rq995 --csv outputs/report/diagnostics_citrus_imc.csv     # CITRUS per fold: model selected, constant predictions
python3 external/diagnose_citrus.py outputs/CosMx/learning/ pearson_c5 --csv outputs/report/diagnostics_citrus_cosmx.csv
# (CODEX is not diagnosed: CITRUS is near chance only on CosMx and IMC, the cohorts the Supplementary Table 7 diagnostics cover)
# 1_12 (power) runs with the R_ scripts, after stage 5 (Reporting scripts)
```

Figure helpers (`scripts/figures/`; they read the outputs above and fit nothing):

```bash
# Fig 1a: overview strip (tissue, k-NN graph, one partition, patch and sample predictions) of one tissue
python3 scripts/figures/fig1a_overview.py --graph run_5619_fov_12        # and the exemplars run_5612_fov_{25,6,26,23}
# Supplementary Fig. 14a: heterogeneity across the clinical classes (after 1_7 on CosMx)
python3 scripts/figures/sfig_discordance_classes.py --order PD SD PR CR
# stand-alone colorbars (probability, CPS score / z, Cliff's delta, readout weight, signed, sequential)
python3 scripts/figures/colorbars.py
python3 scripts/figures/colorbars.py --only probability --label_names DII CLR --out_dir outputs/report/colorbars/codex/   # Fig 5h
# Fig 5c: what separates the labels, per kind of information kept (existing AUROCs; after 1_6, 1_3 and the controls); cosmx / codex for Supplementary Fig. 9
for d in imc cosmx codex; do python3 scripts/figures/fig5c_hypothesis_ladder.py --dataset $d; done
```

## Stages 2-5: interpretation

### Stage 2: combined model

One combined model per dataset, fitted to every graph with the reference's settings (in-sample by design). Fit all three:

    GPUS="$GPUS_CONV" bash scripts/2_1_fit_combined_models.sh 2>&1 | tee logs/combined.log

The fitted models are written to `outputs/<cohort>/reasoning/models/combined_model.pt`; the per-split models of the reference are in the learning directories (`--save_models`).

The remaining steps run per dataset. Set the dataset and its settings first:

```bash
DATASET=cosmx; source scripts/presets.sh; R=$(dirname ${L%/})/reasoning/; mkdir -p $R
# K: UMAP neighbours (display); P: CPS exponent of the maps; NK: niche types; V43: values of 4_3; X51: options of 5_1;
# CORE: the core niche state of 4_8; X58: options of 5_8
case $DATASET in
    cosmx) K=25 P=10 NK=6 V43="--values counts" X51="" CORE="Mal" \
           X58="--maps run_5612_fov_25 run_5612_fov_6 run_5612_fov_26 run_5612_fov_23" ;;   # the 4_4 exemplars: hotspot maps
    imc)   K=15 P=5  NK=6 V43="--values key --key $KEY" CORE="Tumour" X58="" \
           X51="--drop_x_markers_file resources/marker_groups/imc_technical.txt" ;;
    codex) K=15 P=10 NK=8 V43="--values key --key $KEY" X51="" CORE="tumor cells" X58="" ;;
esac
```

```bash
# stage 2: cell and patch representations and maps
$PY scripts/2_2_sample_patch_embeddings.py $R --draws 5 --float16
$PY scripts/2_3_plot_cell_subgraph_embeddings.py $R                 # PCA (parallel analysis) and UMAPs; statistics/subgraph_pca_explained_variance.csv (--variance_only: the explained-variance table only, from an existing map)
```

### Stage 3: Cell Phenotypes Similarity (CPS) analysis and model attributions

```bash
# stage 3: CPS (the scripts and output files keep the earlier name, IDWS) and patch attributions
$PY scripts/3_1_plot_idws_embeddings.py $R $K -p 1 2 5 10 --n_permutations 1000
$PY scripts/3_2_plot_idws_cell_plots.py $R -p $P
$PY scripts/3_6_cps_diagnostic.py $R                                   # does the CPS map keep the model's score? statistics/cps_diagnostic_{summary,tissues}.csv (read-only)
$PY scripts/3_4_patch_attributions.py $R
$PY scripts/3_5_attribution_stability.py $R $L --run abl_${DATASET}_ref      # needs the ladder's ref runs (--save_models)
```

CosMx only:

```bash
# Fig 2a inset: the CPS permutation null against the observed scores of one tissue (exact, from 3_1's saved weights)
python3 scripts/figures/fig2a_cps_null.py --graph run_5612_fov_23 --p 10
# sensitivity: CPS without the head weights (the standardized representation), same number of PCs as the main run (60: 100
# permutations of the parallel analysis; idw_scores.npz records n_pcs). Not label-free: the pooled cell niches still use the statistic
# mixture of the combined model, which is fitted with the labels
$PY scripts/3_1_plot_idws_embeddings.py $R $K -p 1 2 5 10 --n_permutations 1000 --embedding standardized --space pcs --n_pcs 60 --tag _standardized
```

### Stage 4: Typed cell niche (TCN) analysis

```bash
# stage 4: TCNs (the scripts and output files keep the name niches; 4_0 as in stage 1 above, if not run yet)
$PY scripts/4_1_niches.py $R $G --hops 3 --k $NK --n_perm 20
# CPS per niche type and CPS out of fold (numbered 3_, but run after 4_1: they read its niche types)
$PY scripts/3_1_plot_idws_embeddings.py $R $K --from_scores
for r in $REPEATS; do echo "cps_oof_${DATASET}_r$r|$PY scripts/3_7_cps_out_of_fold.py $R $L --run abl_${DATASET}_ref --seeds 0 --repeats $r --part"; done > logs/cps_oof_$DATASET.jobs
(source scripts/gpu_pool.sh; gpu_pool logs/cps_oof_$DATASET.jobs logs/cps_oof_$DATASET "$GPUS_LIGHT")   # one job per repeat (needs the ladder's ref run, --save_models)
$PY scripts/3_7_cps_out_of_fold.py $R $L --run abl_${DATASET}_ref --seeds 0 --merge --n_permutations 10000     # -> statistics/cps_out_of_fold.csv
$PY scripts/4_2_niche_response.py $R
$PY scripts/4_3_niche_markers.py $R $G $V43
# seed robustness of the niche types: 4_1 / 4_2 / 4_3 at k-means seeds 1-4 (outputs tagged; seed 0 is the main result), then 4_7
for s in 1 2 3 4; do
    $PY scripts/4_1_niches.py $R $G --hops 3 --k $NK --n_perm 20 --stability_ks --seed $s --tag _seed$s
    $PY scripts/4_2_niche_response.py $R --tag _seed$s
    $PY scripts/4_3_niche_markers.py $R $G $V43 --tag _seed$s
done
$PY scripts/4_7_niche_seeds.py $R --seeds 1 2 3 4 --markers
```

CosMx only:

```bash
# where the NK cells sit (share per niche type, by label; descriptive, label-free niche types)
$PY scripts/4_9_state_location.py $R --state NK
# Responder-like regions in Non-responders (vs best response; effect on the predictions), neighbour enrichment,
#   representative tissues for the CPS maps and the robustness table (needs 1_7's outputs, 3_1 and 4_1)
$PY scripts/4_4_regions_and_neighbours.py $R --clinical outputs/report/clinical_cosmx.csv
# niche maps of the exemplars; 4_1 / 4_2 / 4_3 --plots_only redraw their figures from the saved outputs
$PY scripts/4_5_niche_maps.py $R --graphs run_5612_fov_25 run_5612_fov_6 run_5612_fov_26 run_5612_fov_23 --clinical outputs/report/clinical_cosmx.csv
$PY scripts/4_2_niche_response.py $R --plots_only --no_readout_panel                 # main-figure version (Fig 3c)
# mixed CPS evidence by best response, the responder-like islands, the continuum without the CPS (needs 1_7 and 3_1)
$PY scripts/4_6_cps_mixed_evidence.py $R --heterogeneity_dir outputs/CosMx/heterogeneity/ --graphs_dir $G --key $KEY
```

IMC only:

```bash
# Fig 5d: the DCB and NDB exemplars nearest their label's median tumor-core share (their out-of-fold maps: 1_7 --all_maps)
$PY scripts/4_5_niche_maps.py $R --graphs ROI009_S08_8134 ROI002_S10_16106 --ncols 2
```

CODEX only:

```bash
# Fig 5g: the DII exemplar, the median and the extreme CLR tissue by follicle-niche share
$PY scripts/4_5_niche_maps.py $R --graphs patient_7_label_0 patient_13_label_1 patient_17_label_1 --ncols 3
$PY scripts/4_2_niche_response.py $R --plots_only --no_readout_panel                 # main-figure version (Fig 5f)
# per-core reading: do CLR cores without the follicle niche still read CLR, and why (needs 1_7, 4_1, 2_2; read-only)
$PY scripts/4_10_core_scores.py $R --heterogeneity_dir outputs/CODEX/heterogeneity/ --niche_state "B cells"
```

### Stage 5: Sparse CCA (sCCA) analysis

```bash
# stage 5: sparse CCA (cells vs the patches containing them)
$PY scripts/5_1_fit_sparse_cca_cv.py $R --draws 5 -K 5 $X51
R=$R GPUS="$GPUS_CONV" PART=10 bash scripts/5_2_null_parallel.sh 2>&1 | tee logs/scca_null_$DATASET.log
$PY scripts/5_3_analyze_cca_models.py $R
# enrichment: CosMx gene sets and marker categories; IMC / CODEX marker categories
case $DATASET in
    cosmx) $PY scripts/5_4_scca_gene_set_enrichment.py $R
           $PY scripts/5_4_scca_gene_set_enrichment.py $R --annotation resources/marker_categories/cosmx.csv --annotation_only ;;
    *)     $PY scripts/5_4_scca_gene_set_enrichment.py $R --annotation resources/marker_categories/$DATASET.csv ;;
esac
# what each component is, per pole (names traceable). IMC / CODEX have few markers: the names rest on the top markers and
# the cell types carrying each pole, from 4_1's niches_types.npz
$PY scripts/5_7_scca_component_summary.py $R --annotation resources/marker_categories/$DATASET.csv \
    --names resources/scca_component_names/$DATASET.csv
$PY scripts/5_5_marker_concordance.py $R                                       # after 5_7: the overlap test leaves out its technical components
# 5_8 reads 5_7's summary and its provenance JSON: run 5_7 first
$PY scripts/5_8_scca_spatial_character.py $R $X58                          # global / local Moran's I and correlogram per component
# out-of-fold evidence by niche type and cell type (numbered 4_, but run after 5_3: the sCCA rows read its variates; also
#   needs 1_7 and 4_1 with its seeds). The core is the niche type with the most center cells of --core_state
$PY scripts/4_8_evidence_by_niche.py ${R%reasoning/} --core_state "$CORE" --min_cells 20
```

CosMx only:

```bash
# the main-text figure without the technical component C5 (plots/scca_component_summary_main; the CSVs are unchanged)
$PY scripts/5_7_scca_component_summary.py $R --annotation resources/marker_categories/cosmx.csv \
    --names resources/scca_component_names/cosmx.csv --drop_technical
# SORBET refitted on the sCCA directions vs PCA vs random directions: prepare writes the projection files and prints the
#   1_3 command (PROJECTIONS rows + its own reference); run that command (~13 rows x 30 jobs, GPU; apart from the ladder),
#   then summarize
$PY scripts/5_9_scca_directions.py prepare $R --exclude C5
# (run the 1_3_ablation_study.sh command printed by prepare)
$PY scripts/5_9_scca_directions.py summarize $R
```

`5_2_null_parallel.sh` fits the model and its fold stability first (`--select_only`), then the permutations of the stable components in parts of `PART` on the GPU slots, then merges them. Finished parts are kept, so rerunning it (with the same `PART`) only computes what is missing. The three datasets' nulls can run at once with one slot per GPU each.

## Reporting scripts (`R_*`)

The final set of scripts (`R_*`) generates reports across all three datasets. The run order is included below. Two additional scripts (`5_6` and `1_12`) are also run at this stage, as they report on specific parts of the pipeline.

```bash
python3 scripts/5_6_scca_fit_report.py                                   # sCCA fit across the three datasets
python3 scripts/R_reproducibility_tables.py                             # settings, datasets.csv, panel_<ds>.csv, software, statistics registry (in the image)
python3 scripts/1_12_power_analysis.py                                   # power of the method comparisons (needs 1_6's performance.csv and R_reproducibility_tables.py's datasets.csv)
python3 scripts/R_supplementary_data.py                                   # Supplementary Data 1-5 (zipped CSVs, outputs/supplementary_data/): needs R_reproducibility_tables.py's panels, 1_9, external/diagnose_published.py, 4_0, 5_2, 5_5, 5_7
python3 scripts/R_source_data.py --strict                                 # Source Data (outputs/source_data/): needs the learning directories and every report above
python3 scripts/R_check_outputs.py                                       # final check of outputs/ (read-only; logs/check_outputs_<date>.csv): exit 1 on any FAIL
```

| Script | What it does | Reads | Writes |
|---|---|---|---|
| `R_reproducibility_tables.py` | The reproducibility tables of the supplement: per cohort, the settings of SORBET (default settings) with seeds, splits and trainable parameters; the datasets; the marker panels; the installed software; the registry of every statistical test; an index of the training records of every fit | the reference runs' `args.json` and `train_<i>.json`, the split records, the graphs, the installed packages | `REPORT/table_settings.tex`, `settings.csv`, `table_datasets.tex`, `datasets.csv`, `panel_<ds>.csv`, `software.csv`, `table_statistics.tex`, `statistics_registry.csv`, `training_records_index.csv`, `training_records_summary.csv` |
| `R_supplementary_data.py` | Supplementary Data 1 to 5 as zipped CSV files with a README each: (1) marker panels and annotations (categories with their evidence; CosMx gene-set collections), (2) fit, model size, held-out performance and the diagnostics of every method, (3) concordance of the marker readouts, (4) the cell-type label of every cell, (5) the ranked sCCA loadings and structure correlations | the outputs of `R_reproducibility_tables`, `1_9`, `external/diagnose_published.py`, `4_0`, `5_2`, `5_5` and `5_7` | `outputs/supplementary_data/Supplementary_Data_<n>.zip` |
| `R_source_data.py` | The Source Data: the numbers behind every panel of Figs. 1 to 5, Table 1 and the Supplementary figures and tables, one CSV per panel, with an index (`README.csv`) naming the stage output and script behind each file. `--clinical_covariates` adds the patient-level clinical covariates; without it no clinical column is written | the learning directories and every report above; `R_source_data_schema.json` (the column allowlist) | `outputs/source_data/Source Data/`, `Source_Data.zip` |
| `R_check_outputs.py` | A read-only final check of `outputs/` against this file: files, value ranges, consistency across tables, bundle freshness and privacy (below) | all of `outputs/` | `logs/check_outputs_<date>.csv`; exit 1 on any FAIL |

Two files, `R_source_data_schema.json` (the columns `R_source_data.py` may publish, per file) and `R_si_numbers.json` (the supplement's label-to-number map), are additional data used for detailing the output structure and for building the supplementary information.

`R_check_outputs.py` also prints the key values (reference AUROC, kept sCCA components, map PCs, the 5_9 result) for comparison with the manuscript.

## Figure and table index

The Source Data index, `outputs/source_data/Source Data/README.csv` (written by `R_source_data.py`; also in the deposit), maps every panel of the main and supplementary figures and tables to its data file, the stage output it reads and the script that writes it. Supplementary Fig. 1 is artwork, Supplementary Table 7 is text, and Supplementary Table 73 lists the deposit.

## Notes

**Determinism.** The learned convolutions use nondeterministic scatter operations on the GPU. Consequently, results may differ slightly. Otherwise, all steps have the option of running with set seeds. Every run records its options in `perf/<run>/args.json`; the ablation summary lists any setting in which a row differs from the reference.
