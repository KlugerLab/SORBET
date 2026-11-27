# Reproducing the results

This file lists the commands that rebuild every result of the paper, in order, with their compute cost. There are three cohorts: IMC (NSCLC, 29 patients), CosMx (melanoma, 47 patients) and CODEX (CRC, 35 patients). Each patient has one graph, so every split is patient-level. Stage 0 builds the graphs, stage 1 the performance results (the reference model, the ablation ladder, the baselines), stages 2-5 the interpretation of one model fitted to all graphs.

Every script documents its inputs, options and outputs (`python3 scripts/<script> --help`; the `.sh` drivers in their header comments).

## Setup

Run everything **from the repository root** in the Docker image (README), with the root on the import path:

    export PYTHONPATH=$(pwd)        # the image sets it
    mkdir -p logs

**`external/` and `resources/`** are not part of the GitHub repository. See the README for how to obtain them.

**Threads.** The `.sh` drivers set the BLAS / OpenMP threads of each job. Before running a script directly with `python3` on a machine with more than 128 cores, cap them: the OpenBLAS bundled with numpy / scipy aborts above 128 threads.

    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6

**Check the install** (CPU, a few minutes each):

    python3 scripts/smoke_test_preprocessing.py && python3 scripts/smoke_test_patch_models.py --quick && \
        python3 scripts/smoke_test_baselines.py && python3 scripts/smoke_test_reasoning.py

**GPUs.** The drivers take a list of GPU slots (`GPUS`); repeat an index to run several jobs on one GPU ("1 1 2 2"). `scripts/gpu_pool.sh` hands each slot the next job. Every driver writes its jobs to `logs/<run>_<time>/jobs.txt`, and each job's log next to it.

**Per-dataset settings** come from `scripts/presets.sh` (`DATASET=imc|cosmx|codex`); any of them can be overridden from the environment. Start a new shell per dataset, or `unset L G KEY LOC EXTRA MARKER GRAPH REPEATS` first.

| | IMC | CosMx | CODEX |
|---|---|---|---|
| raw inputs | `data/IMC/raw_data/` | `data/CosMx/processed_data/` | `data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv` |
| graphs (`G`) | `data/IMC/graphs/` | `data/CosMx/graphs/` | `data/CODEX/graphs/` |
| locations (`LOC`) | `data/IMC/cell_locations.p` | `data/CosMx/processed_data/combined_polygons.p` (0.18 um/px) | `data/CODEX/cell_locations.p` (0.377442 um/px) |
| feature key (`KEY`) | `asinh_c5_rq995` | `pearson_c5` | `log_p100_zc4` |
| baselines' key (`BKEY`) | `asinh_c5_rq995` | `pearson_c5` | `log_p100_zc4` |
| partition anchor | `Cell_148Nd_PANCK` | `Mean.S100B` | `CD20` |
| learning dir (`L`) | `outputs/IMC/learning/` | `outputs/CosMx/learning/` | `outputs/CODEX/learning/` |
| labels (0 / 1) | NDB / DCB | Non-responder / Responder | DII / CLR |

## Compute

GPU-hours are measured on an NVIDIA RTX A4500 (20 GB) with several jobs per GPU where memory allows; most jobs need 2-6 GB. "CPU" steps need no GPU.

| Step | IMC | CosMx | CODEX | Notes |
|---|---|---|---|---|
| Stage 0: preprocessing | CPU, minutes | CPU, minutes | CPU, minutes | |
| Reference model (5 seeds x 10 repeats x 5 folds) | ~0.6 GPU-h | ~1.2 GPU-h | ~1.2 GPU-h | partition banks cached after the first fit |
| Full ablation ladder | ~8 GPU-h | ~28 GPU-h | ~28 GPU-h | includes the reference; learned convolutions 1 job per GPU |
| Generic baselines, clinical biomarkers | CPU, hours | CPU, hours | CPU, hours | Cell-MIL and attention-MIL dominate |
| Published baselines, GPU methods | ~10 GPU-h | ~20 GPU-h | ~40 GPU-h | SPACE-GM dominates; its jobs are single-core CPU-bound, so 2-3 share a GPU at no loss |
| Published baselines, CPU methods | ~1 h | ~3 h | ~2.5 h, 1 worker | CellCnn, CITRUS, Augur |
| CosMx slide hold-out | | ~0.1 GPU-h | | reference, generic, published, clinical |
| Reports (1_5 - 1_11) | CPU, minutes | CPU, minutes | CPU, minutes | |
| Stages 2: Combined Model| GPU, minutes | GPU, hour | GPU, hour | |
| Stages 2-4 | CPU, hour | CPU, hour | CPU, hour | 3_1 with 1000 permutations: CODEX hours on CPU |
| Stage 5: sCCA null (1000 permutations) | ~45 GPU-h | ~44 GPU-h | ~27 GPU-h | GPU-bound; ~3 jobs saturate a GPU; all three at once on 8 GPUs took 14.5 h |
| Stage 5: sCCA directions refit (5_9) | | ~1.3 GPU-h | | 390 jobs (13 rows x 3 seeds x 10 repeats), ~23 s each, 2 per GPU |

Measure a step from its driver log: every finished job prints `[gpu <g>] done <job> (<seconds>s)`.

## Stages 0 and 1: per dataset

Paste these first:

```bash
GPUS_LIGHT="1 1 2 2 3 3 4 4 5 5 6 6 7 7"     # cached models: 2 jobs per GPU
GPUS_CONV="1 2 3 4 5 6 7"                     # learned convolutions: 1 job per GPU
CONV="sage gcn gin gat gatv2 sgcproj"
LIGHT="ref base kern null_shuffle null_rewire null_labels std_all \
stat_mean stat_max stat_q90 stat_q75 stat_meanmax mix_fixed pool_mix pool_softmax pool_attn calib_none \
hops1 hops3 hops4 sgconv ppr ppr_only agg_max agg_maxstd kern_sm knn4 knn10 knn15 delaunay radius15 radius25 \
patch40 patch120 patch160 patch320 patch_whole level80 marker_none readout_uniform \
C0.001 C0.003 C0.01 C0.03 C0.3 C1 ep100 ep1000 clip0 clip3 clip10 bn1 frac25 frac50 frac75 ref_seeds \
bank1 bank5 noise10 noise20 noise30"
EXTRA_imc="correct anchor_cd8 anchor_cd3 anchor_dna anchor_hist3"
EXTRA_cosmx="anchor_cd3 anchor_cd45 anchor_dapi anchor_axl anchor_cxcl9 anchor_malat1 anchor_hbb drop_slide drop_sex"
EXTRA_codex="anchor_ck anchor_nak anchor_chga anchor_cd3 anchor_cd68"
```

`scripts/1_3_ablation_study.sh` lists what each row changes. The `ref` row is the reference model (SORBET).

**Splits.** To reproduce the published numbers, use the published `repeat_*/data_split.json` files and skip `1_0`. These files will be published upon publication of this work and are available upon request until then. `1_0 --seed 0` draws new, reproducible splits (10 repeats x 5 folds).

### IMC

```bash
# stage 0: graphs and cell coordinates
python3 scripts/0_preprocess_imc_nsclc.py
python3 scripts/0_preprocess_imc_locations.py
python3 scripts/1_0_setup_model.py data/IMC/graphs/ outputs/IMC/learning/ --seed 0
# cell types for the feat_types row (and stage 4)
python3 scripts/4_0_cell_states.py outputs/IMC/reasoning/ data/IMC/graphs/ --gates resources/marker_categories/gates_imc.csv --key asinh_c5_rq995

# the ablation ladder: light rows (incl. ref), learned convolutions, cell-identity rows
DATASET=imc ROWS="$LIGHT $EXTRA_imc" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_light.log
DATASET=imc ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_conv.log
DATASET=imc FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

# baselines
python3 scripts/1_2_fit_generic_baselines.py data/IMC/graphs/ outputs/IMC/learning/ asinh_c5_rq995
python3 scripts/1_4_clinical_biomarker.py imc 2>&1 | tee logs/clinical_imc.log
DATASET=imc GPUS="0 0 0 1 1 1" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_imc.log

# one table with every row and baseline (no fitting)
DATASET=imc ROWS="$LIGHT $CONV $EXTRA_imc feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_imc_all.log
```

### CosMx

```bash
# raw CosMx exports -> processed tables (crop of adjacent cores, >= 100 transcripts, radius graphs) and Supplementary Fig. S2
# clinical input: cosmx_patient_metadata.csv, one row per patient (the row is the patient; no identifier): the study's
# clinical columns and the patient's FOVs per run (TMA_5612, TMA_5619). The same file in data/CosMx/raw_data/
# 4_metadata/ (read by 0_preprocess_cosmx_summary.py, which prints its md5) and data/CosMx/processed_data/
# (read by 0_preprocess_cosmx_melanoma.py and 1_8_clinical_confounding.py)
python3 scripts/0_preprocess_cosmx_summary.py --write_processed data/CosMx/processed_data_rebuilt --check   # compares with data/CosMx/processed_data
python3 scripts/0_preprocess_cosmx_melanoma.py
python3 scripts/0_cell_accounting.py                     # cells dropped at graph building, all cohorts (after the IMC and CODEX stage 0; Supplementary Table 1)
python3 scripts/0_preprocess_cosmx_polygons.py          # needs the graphs
python3 scripts/1_0_setup_model.py data/CosMx/graphs/ outputs/CosMx/learning/ --seed 0
python3 scripts/4_0_cell_states.py outputs/CosMx/reasoning/ data/CosMx/graphs/ \
    --h5ad 5612:data/CosMx/processed_data/adata_combined_fovs_scvi_1.h5ad 5619:data/CosMx/processed_data/adata_combined_fovs_scvi_2.h5ad

DATASET=cosmx ROWS="$LIGHT $EXTRA_cosmx" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_light.log
DATASET=cosmx ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_conv.log
DATASET=cosmx FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

# Audit the raw panels used by count pseudobulk. This reads marker names and exits before fitting.
python3 scripts/1_2_fit_generic_baselines.py data/CosMx/graphs/ outputs/CosMx/learning/ pearson_c5 --check_count_panel
python3 scripts/1_2_fit_generic_baselines.py data/CosMx/graphs/ outputs/CosMx/learning/ pearson_c5 --counts
python3 scripts/1_4_clinical_biomarker.py cosmx 2>&1 | tee logs/clinical_cosmx.log
DATASET=cosmx GPUS="0 0 0 1 1 1" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_cosmx.log
GPUS="1 2 3 4 5" bash scripts/1_4_cosmx_slide_holdout.sh 2>&1 | tee logs/slide_cosmx.log    # train on one slide, test on the other

DATASET=cosmx ROWS="$LIGHT $CONV $EXTRA_cosmx feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_cosmx_all.log
```

### CODEX

```bash
python3 scripts/0_preprocess_codex_crc.py               # each patient's 4 cores side by side in one graph
python3 scripts/0_preprocess_codex_locations.py
python3 scripts/1_0_setup_model.py data/CODEX/graphs/ outputs/CODEX/learning/ --seed 0
python3 scripts/4_0_cell_states.py outputs/CODEX/reasoning/ data/CODEX/graphs/ --table data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv

DATASET=codex ROWS="$LIGHT $EXTRA_codex" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_light.log
DATASET=codex ROWS="ref $CONV" FIT="$CONV" GPUS="$GPUS_CONV" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_conv.log
DATASET=codex FIT="feat_types feat_geometry" ROWS="feat_types feat_geometry" GPUS="$GPUS_LIGHT" bash scripts/1_3_ablation_study.sh

python3 scripts/1_2_fit_generic_baselines.py data/CODEX/graphs/ outputs/CODEX/learning/ log_p100_zc4
python3 scripts/1_4_clinical_biomarker.py codex 2>&1 | tee logs/clinical_codex.log
DATASET=codex GPUS="1 2 3 4 5 6 7 1 2 3 4 5 6 7 1 2 3 4 5 6 7" bash scripts/1_2_fit_published_baselines.sh 2>&1 | tee logs/published_codex.log

DATASET=codex ROWS="$LIGHT $CONV $EXTRA_codex feat_types feat_geometry" COMPARE_ONLY=1 WITH_BASELINES=1 bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/abl_codex_all.log
```

**Only the reference** (no ladder): `DATASET=<ds> SEEDS="0 1 2 3 4" NAME=abl_<ds>_ref ARGS="--save_models" GPUS="$GPUS_LIGHT" bash scripts/1_1_fit_sgc_model.sh`. These are the same runs as the ladder's `ref` row.

**Published baselines** need their code first (`bash external/fetch_<method>.sh`; `external/README.md`). `METHODS="spacegm s3cima cytocommunity"` (GPU) or `METHODS="cellcnn citrus augur"` (CPU) runs a subset; `CPU_WORKERS` sets how many CPU jobs run at once; `SUMMARY_ONLY=1` rewrites the summary.

## Checks and stage 1 reports

```bash
python3 scripts/1_5_check_runs.py                                  # every job complete? (--since <YYYY-MM-DD_HHMM>)
GPUS="1 2 3" bash scripts/rerun_jobs.sh logs/<run>_<time>/jobs_failed.txt   # rerun failed jobs (after OOM: fewer slots per GPU)

# CosMx clinical covariates and batch; the batch model; then 1_8 again for its AUROC
python3 scripts/1_8_clinical_confounding.py cosmx
DATASET=cosmx NAME=batch_cosmx SEEDS="0 1 2" ARGS="--label_file outputs/report/batch_labels_cosmx.csv" GPUS="$GPUS_LIGHT" bash scripts/1_1_fit_sgc_model.sh
python3 scripts/1_8_clinical_confounding.py cosmx

# tissue heterogeneity of the reference's out-of-fold predictions
python3 scripts/1_7_tissue_heterogeneity.py outputs/IMC/learning/ --run "abl_imc_ref_p_s{seed}_C0.1" --all_maps --label_names NDB DCB
python3 scripts/1_7_tissue_heterogeneity.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1" --all_maps \
    --categories outputs/report/clinical_cosmx.csv --category_column best_response --label_names Non-responder Responder
python3 scripts/1_7_tissue_heterogeneity.py outputs/CODEX/learning/ --run "abl_codex_ref_p_s{seed}_C0.1" --all_maps --label_names DII CLR
# prediction variance across partition draws (SI table "Prediction variance across partition draws"; reads the same _p runs)
python3 scripts/1_13_partition_variance.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1"
python3 scripts/1_13_partition_variance.py outputs/IMC/learning/   --run "abl_imc_ref_p_s{seed}_C0.1"
python3 scripts/1_13_partition_variance.py outputs/CODEX/learning/ --run "abl_codex_ref_p_s{seed}_C0.1"

# reports -> outputs/report/
python3 scripts/1_6_report_performance.py --include generic clinical     # performance, ROC / PR / calibration, controls
python3 scripts/1_9_overfitting.py --include generic                     # train vs test, parameters, seed SD
python3 scripts/1_10_ablation_figure.py --xlim 0.3                        # ablation forest plots
python3 scripts/1_11_signal_location.py                                  # clustering of the evidence across cohorts (after 1_7 on all three)
python3 external/diagnose_published.py                                   # per-run diagnostics of every method (constant folds, HEIST epoch 0, null position)
# R_reproducibility_tables (reproducibility tables; writes datasets.csv and panel_<ds>.csv), then 1_12 (power; reads datasets.csv) and R_supplementary_data
# (Supplementary Data; reads the panels and the stage 2-5 outputs): run them last, in that order (end of the stage 5 block)
```

Figure helpers (`scripts/figures/`; they read the outputs above and fit nothing):

```bash
# Fig 1a: overview strip (tissue, k-NN graph, one partition, patch and sample predictions) of one tissue
python3 scripts/figures/fig1a_overview.py --graph run_5619_fov_12        # and the exemplars run_5612_fov_{25,6,26,23}
# Supplementary discordance figure, panel a: heterogeneity across the clinical classes (after 1_7 on CosMx)
python3 scripts/figures/sfig_discordance_classes.py --order PD SD PR CR
# Fig 2a inset: the CPS permutation null against the observed scores of one tissue (exact, from 3_1's saved weights)
python3 scripts/figures/fig2a_cps_null.py --graph run_5612_fov_23 --p 10
# stand-alone colourbars (probability, IDWS score / z, Cliff's delta, readout weight, signed, sequential)
python3 scripts/figures/colorbars.py
python3 scripts/figures/colorbars.py --only probability --label_names DII CLR --out_dir outputs/report/colorbars/codex/   # Fig 5h
# Fig 5c: what separates the labels, per kind of information kept (existing AUROCs; after 1_6, 1_3 and the controls; --dataset cosmx / codex for the SI)
python3 scripts/figures/fig5c_hypothesis_ladder.py --dataset imc
```

## Stages 2-5: interpretation

One combined model per dataset, fitted to every graph with the reference's settings (in-sample by design). Fit all three:

    GPUS="2 3 4" bash scripts/2_1_fit_combined_models.sh 2>&1 | tee logs/combined.log

Then, per dataset, in a new shell:

```bash
DATASET=cosmx; source scripts/presets.sh; R=$(dirname ${L%/})/reasoning/; mkdir -p $R
```

| Variable | IMC | CosMx | CODEX |
|---|---|---|---|
| `K` (UMAP neighbours, display) | 15 | 25 | 15 |
| `P` (IDWS power of the maps) | 5 | 10 | 10 |
| `NK` (niche types) | 6 | 6 | 8 |
| `4_3` values | `--values key --key $KEY` | `--values counts` | `--values key --key $KEY` |
| `5_1` extra | `--drop_x_markers_file resources/marker_groups/imc_technical.txt` | | |

```bash
# stage 2: cell and patch representations, maps, attributions
$PY scripts/2_2_sample_patch_embeddings.py $R --draws 5 --float16
$PY scripts/2_3_plot_cell_subgraph_embeddings.py $R                 # PCA (parallel analysis) and UMAPs; statistics/subgraph_pca_explained_variance.csv (an existing map: --variance_only)
$PY scripts/3_4_patch_attributions.py $R
$PY scripts/3_5_attribution_stability.py $R $L --run abl_${DATASET}_ref      # needs the ladder's ref runs (--save_models)

# stage 3: IDWS
$PY scripts/3_1_plot_idws_embeddings.py $R $K -p 1 2 5 10 --n_permutations 1000
$PY scripts/3_2_plot_idws_cell_plots.py $R -p $P
$PY scripts/3_6_cps_diagnostic.py $R                                   # does the CPS map keep the model's score? statistics/cps_diagnostic_{summary,tissues}.csv (read-only)
# CosMx sensitivity: IDWS without the head weights (the standardized representation), same number of PCs as the main run (60: 100
# permutations of the parallel analysis; idw_scores.npz records n_pcs). Not label-free: the pooled cell niches still use the statistic
# mixture of the combined model, which is fitted with the labels
$PY scripts/3_1_plot_idws_embeddings.py $R $K -p 1 2 5 10 --n_permutations 1000 --embedding standardized --space pcs --n_pcs 60 --tag _standardized

# stage 4: niches (4_0 as in stage 1 above, if not run yet)
$PY scripts/4_1_niches.py $R $G --hops 3 --k $NK --n_perm 20
$PY scripts/3_1_plot_idws_embeddings.py $R $K --from_scores                  # IDWS per niche type
$PY scripts/4_2_niche_response.py $R
$PY scripts/4_3_niche_markers.py $R $G --values counts                       # see the table for IMC / CODEX
# seed robustness of the niche types: 4_1 / 4_2 / 4_3 at k-means seeds 1-4 (outputs tagged; seed 0 is the main result), then 4_7
#   for s in 1 2 3 4; do $PY scripts/4_1_niches.py $R $G --hops 3 --k $NK --n_perm 20 --stability_ks --seed $s --tag _seed$s
#     $PY scripts/4_2_niche_response.py $R --tag _seed$s; $PY scripts/4_3_niche_markers.py $R $G --values counts --tag _seed$s; done
$PY scripts/4_7_niche_seeds.py $R --seeds 1 2 3 4 --markers
# CosMx: where the NK cells sit (share per niche type, by label; descriptive, label-free niche types)
$PY scripts/4_9_state_location.py $R --state NK
# CosMx: Responder-like regions in Non-responders (vs best response; effect on the predictions), neighbour enrichment,
#   representative tissues for the IDWS maps and the robustness table (needs 1_7's outputs, 3_1 and 4_1)
$PY scripts/4_4_regions_and_neighbours.py $R --clinical outputs/report/clinical_cosmx.csv
# CosMx: niche maps of the exemplars; 4_1 / 4_2 / 4_3 --plots_only redraw their figures from the saved outputs (4_2 --no_readout_panel: the main-figure version)
$PY scripts/4_5_niche_maps.py $R --graphs run_5612_fov_25 run_5612_fov_6 run_5612_fov_26 run_5612_fov_23 --clinical outputs/report/clinical_cosmx.csv
$PY scripts/4_2_niche_response.py $R --plots_only --no_readout_panel                 # main-figure version (CosMx Fig 3c; CODEX Fig 5f)
# CosMx: mixed CPS evidence by best response, the responder-like islands, the continuum without the CPS (needs 1_7 and 3_1)
$PY scripts/4_6_cps_mixed_evidence.py $R --heterogeneity_dir outputs/CosMx/heterogeneity/ --graphs_dir $G --key $KEY
#   CODEX (Fig 5g): the DII exemplar, the median and the extreme CLR tissue by follicle-niche share
#   $PY scripts/4_5_niche_maps.py $R --graphs patient_7_label_0 patient_13_label_1 patient_17_label_1 --ncols 3
#   CODEX: per-core reading, do CLR cores without the follicle niche still read CLR, and why (needs 1_7, 4_1, 2_2; read-only)
#   $PY scripts/4_10_core_scores.py $R --heterogeneity_dir outputs/CODEX/heterogeneity/ --niche_state "B cells"
#   IMC (Fig 5d): the DCB and NDB exemplars nearest their label's median tumor-core share (their out-of-fold maps: 1_7 --all_maps)
#   $PY scripts/4_5_niche_maps.py $R --graphs ROI009_S08_8134 ROI002_S10_16106 --ncols 2

# stage 5: sparse CCA (cells vs the patches containing them)
$PY scripts/5_1_fit_sparse_cca_cv.py $R --draws 5 -K 5                       # + the IMC extra
R=$R GPUS="0 1 2 3 4 5 6 7" PART=10 bash scripts/5_2_null_parallel.sh 2>&1 | tee logs/scca_null_$DATASET.log
$PY scripts/5_3_analyze_cca_models.py $R
$PY scripts/5_4_scca_gene_set_enrichment.py $R                                # CosMx: gene sets
$PY scripts/5_4_scca_gene_set_enrichment.py $R --annotation resources/marker_categories/cosmx.csv --annotation_only
#   IMC / CODEX: $PY scripts/5_4_scca_gene_set_enrichment.py $R --annotation resources/marker_categories/imc.csv  (codex.csv)
$PY scripts/5_5_marker_concordance.py $R
$PY scripts/5_7_scca_component_summary.py $R --annotation resources/marker_categories/cosmx.csv \
    --names resources/scca_component_names/cosmx.csv              # CosMx: what each component is, per pole (names traceable)
#   + --drop_technical: the main-text figure without C5 (plots/scca_component_summary_main)
#   IMC / CODEX (few markers: the names rest on the top markers and the cell types carrying each pole, from 4_1's niches_types.npz):
#   $PY scripts/5_7_scca_component_summary.py $R --annotation resources/marker_categories/imc.csv --names resources/scca_component_names/imc.csv  (codex)
# After upgrading, run 5_7 with this cohort's annotation and curated names before 5_8. Keep its
# scca_component_summary_provenance.json alongside the summary CSV. Both steps use the saved model.
$PY scripts/5_8_scca_spatial_character.py $R                               # global / local Moran's I and correlogram per component
#   CosMx: + --maps run_5612_fov_25 run_5612_fov_6 run_5612_fov_26 run_5612_fov_23 (the 4_4 exemplars: hotspot maps)
# CosMx: SORBET refitted on the sCCA directions vs PCA vs random directions (prepare, on the server: the projection files and
#   the 1_3 command, PROJECTIONS rows + its own reference, ~13 rows x 30 jobs; runs apart from the ladder), then the figure
$PY scripts/5_9_scca_directions.py prepare $R --exclude C5
$PY scripts/5_9_scca_directions.py summarize $R
# out-of-fold evidence by niche type and cell type (read-only; needs 1_7, 4_1 with its seeds, and 5_3's variates for the sCCA rows).
#   The core is the niche type with the most center cells of --core_state: IMC Tumour (default), CosMx Mal, CODEX "tumor cells"
$PY scripts/4_8_evidence_by_niche.py ${R%reasoning/} --core_state Tumour    # CosMx: --core_state Mal; CODEX: --core_state "tumor cells"

# once all three datasets are done
$PY scripts/5_6_scca_fit_report.py

# last, once for all datasets (they read the stage 1 reports and the stage 2-5 outputs of every dataset)
python3 scripts/R_reproducibility_tables.py                             # settings, datasets.csv, panel_<ds>.csv, software, statistics registry (in the image)
python3 scripts/1_12_power_analysis.py                                   # power of the method comparisons (needs 1_6's performance.csv and R_reproducibility_tables.py's datasets.csv)
python3 scripts/R_supplementary_data.py                                   # Supplementary Data 1-5 (zipped CSVs, outputs/supplementary_data/): needs R_reproducibility_tables.py's panels, 1_9, external/diagnose_published.py, 4_0, 5_2, 5_5, 5_7
python3 scripts/R_source_data.py --strict                                 # Source Data (outputs/source_data/): needs the learning directories and every report above
python3 scripts/R_check_outputs.py                                       # final check of outputs/ (read-only; logs/check_outputs_<date>.csv): exit 1 on any FAIL
```

`5_2_null_parallel.sh` fits the model and its fold stability first (`--select_only`), then the permutations of the stable components in parts of `PART` on the GPU slots, then merges them. Finished parts are kept, so rerunning it (with the same `PART`) only computes what is missing. The three datasets' nulls can run at once with one slot per GPU each.

## Reporting scripts (`R_*`)

The `R_` scripts run last, once for all three cohorts. They fit nothing. They read the stage outputs and write the supplementary tables, the Supplementary Data, the Source Data and a final check. Run them in the order below (the last block of stage 5 above).

| Script | What it does | Reads | Writes |
|---|---|---|---|
| `R_reproducibility_tables.py` | The reproducibility tables of the supplement: per cohort, the settings of SORBET (default settings) with seeds, splits and trainable parameters; the datasets; the marker panels; the installed software; the registry of every statistical test; an index of the training records of every fit | the reference runs' `args.json` and `train_<i>.json`, the split records, the graphs, the installed packages | `REPORT/table_settings.tex`, `settings.csv`, `table_datasets.tex`, `datasets.csv`, `panel_<ds>.csv`, `software.csv`, `table_statistics.tex`, `statistics_registry.csv`, `training_records_index.csv`, `training_records_summary.csv` |
| `R_supplementary_data.py` | Supplementary Data 1 to 5 as zipped CSV files with a README each: (1) marker panels, (2) fit, model size, held-out performance and the diagnostics of every method, (3) concordance of the marker readouts, (4) the cell-type label of every cell, (5) the ranked sCCA loadings and structure correlations | the outputs of `R_reproducibility_tables`, `1_9`, `external/diagnose_published.py`, `4_0`, `5_2`, `5_5` and `5_7` | `outputs/supplementary_data/Supplementary_Data_<n>.zip` |
| `R_source_data.py` | The Source Data: the numbers behind every panel of Figs. 1 to 5, Table 1 and the Supplementary figures and tables, one CSV per panel, with an index (`README.csv`) naming the stage output and script behind each file. `--clinical_covariates` adds the patient-level clinical covariates; without it no clinical column is written | the learning directories and every report above; `R_source_data_schema.json` (the column allowlist) | `outputs/source_data/Source Data/`, `Source_Data.zip` |
| `R_source_data_schema.json` | Not a script. The allowlist of the columns `R_source_data.py` may publish, per file | | |
| `R_check_outputs.py` | A read-only final check of `outputs/` against this run book: files, value ranges, consistency across tables, bundle freshness and privacy (below) | all of `outputs/` | `logs/check_outputs_<date>.csv`; exit 1 on any FAIL |

`R_source_data.py` builds in a staging directory and replaces the previous bundle only after the new one has been checked. `--strict` makes any item it cannot write an error. Columns are published by allowlist (`scripts/R_source_data_schema.json`): a table with a column that is not listed stops the build, and `--write_schema` drafts the list from a build for review without publishing. The patient-level clinical covariates are written only with `--clinical_covariates`. Without `--strict`, a build that cannot write every item (for example on a machine without the learning directories) does not replace a fuller bundle unless `--allow_partial` is given.

`R_check_outputs.py` checks outputs/ against this run book and changes nothing:
- **Files.** Every file a step above writes is present and readable. Figures come as `.png` / `.svg` (and `.pdf` where written). Each per-graph figure directory has one figure per graph.
- **Values.** p, q and AUROC columns lie within [0, 1].
- **Consistency.** Each cohort's per-graph tables hold the same graphs, as many as `datasets.csv` lists. The graph, label and cell counts match the paper's. The kept sCCA components agree from the 5_2 selection to the plots.
- **Bundles.** Supplementary Data and Source Data match their indexes and their ZIPs. Each bundle is newer than the outputs it reads (WARN: rebuild it).
- **Privacy.** No identifier column or CPID value appears, and Source Data has no clinical column unless built with `--clinical_covariates`.
- **Unexpected files.** It lists files that no step writes (WARN).

The learning directories are checked only where present (the reference runs; `1_5_check_runs.py` checks the jobs). `--strict` also fails on WARN; `--datasets` checks a subset. The key values (reference AUROC, kept sCCA components, map PCs, the 5_9 result) are printed for comparison with the text.

## Figure and table index

The Paper column gives the figure and table numbers of the revised manuscript (build of 26 Nov 2026).

`REPORT` = `outputs/report/`, `R` = `outputs/<DS>/reasoning/`, `H` = `outputs/<DS>/heterogeneity/`. Figures are written as `.png` and `.svg` (1_6, 1_9, 1_10, 1_11 and 5_6 also `.pdf`).

| Paper | Content | File(s) | Script |
|---|---|---|---|
| Table 1; Supp. Table 5 | Performance against the published methods | `REPORT/table_performance.tex`, `performance.csv` | `1_6` |
| Fig. 1d,e; Fig. 5a,b; Supp. Fig. 4 | ROC and precision-recall curves | `REPORT/roc_curves.*`, `pr_curves.*`, `roc_pr_grid.*`, `roc_<ds>.*`, `pr_<ds>.*` | `1_6` |
| Supp. Table 6 | Paired comparisons with each published method | `REPORT/table_roc_comparison.tex` | `1_6` |
| Supp. Table 6; Supp. Fig. 5 | Uncertainty and calibration | `REPORT/table_uncertainty_calibration.tex`, `calibration_curves_bins<n>[_sorbet].*` | `1_6` |
| Supp. Table 8 | Operating points | `REPORT/table_operating_points.tex` | `1_6` |
| Supp. Table 5 | All rows incl. generic and clinical baselines | `REPORT/table_supplementary.tex` | `1_6 --include generic clinical` |
| Supp. Table 5 | Graph contribution | `REPORT/table_graph_contribution.tex` | `1_6` |
| Supp. Table 10 | Label-permutation and spatial nulls | `REPORT/table_controls.tex`, `controls.csv` | `1_6` |
| Supp. Table 9 | Ablation ladder | `logs/abl_<ds>_<time>/abl_<ds>_summary.csv` | `1_3` |
| Supp. Figs. 6, 7 | Ablation forest plots | `REPORT/ablation_forest_{model,graph,patches,training,data}.*`, `ablation_forest.csv` | `1_10` |
| Supp. Table 11 | CosMx slide hold-out | `outputs/report/holdout_cosmx_summary.csv`, `outputs/report/holdout_cosmx_per_slide.csv` | `1_4_cosmx_slide_holdout.sh` |
| Supp. Fig. 9; Supp. Data 2 | Overfitting | `REPORT/overfitting.*`, `overfitting_<ds>.*`, `table_overfitting.tex` | `1_9` |
| Supp. Tables 3, 4; Supp. Fig. 3 | Clinical covariates and batch (CosMx) | `REPORT/clinical_<ds>.*`, `table_clinical_<ds>.tex`, `clinical_*_<ds>.csv` | `1_8` |
| Supp. Tables 1, 2, 71, 75; Supp. Data 1 | Settings, datasets, panels, software, statistics registry | `REPORT/table_settings.tex`, `table_datasets.tex`, `table_statistics.tex`, `panel_<ds>.csv`, `software.csv` | `R_reproducibility_tables` |
| Fig. 1f; Fig. 5d,h; Supp. Table 12; Supp. Figs. 10-12 | Tissue heterogeneity | `H/plots/heterogeneity_*`, `H/plots/maps*/` | `1_7` |
| Supp. Table 13 | Prediction variance across partition draws | `H/variance/variance_summary.csv` | `1_13` |
| Supp. Fig. 13 | Clustering of the model's evidence across the cohorts | `REPORT/signal_location.*`, `signal_location.csv` | `1_11` |
| Supp. Tables 73, 74 | Statistical power of the method comparisons (SI note) | `REPORT/power_summary.csv`, `power_comparisons.csv` | `1_12` |
| Fig 1a | Overview strip of one tissue | `REPORT/overview/<graph>/` | `figures/fig1a_overview` |
| Fig 2a (inset) | CPS permutation null against the observed scores, one tissue | `REPORT/idws_null_example/<graph>_p<p>.*` | `figures/fig2a_cps_null` |
| Supp. discordance a | Heterogeneity across the clinical classes | `REPORT/figure1/heterogeneity_panel.*` | `figures/sfig_discordance_classes` |
| Fig 5c | What separates the labels (AUROC per kind of information kept) | `REPORT/figure5/ladder_<dataset>.{svg,png,csv}` | `figures/fig5c_hypothesis_ladder` |
| Figs. 1-5 | Stand-alone colourbars | `REPORT/colorbars/<name>_{vertical,horizontal}.*` (CODEX label names: `colorbars/codex/`) | `figures/colorbars` |
| Fig. 2b; Supp. Figs. 18, 31, 41 | PCA and UMAPs of cells and patches | `R/plots/{cell_niche,subgraph}_*` | `2_3` |
| Supp. Figs. 30, 40, 49 | Head weights, contributions, cell score maps | `R/plots/attribution_*`, `cell_scores/<graph>` | `3_4` |
| Results 2.7 (CRC weights) | Attribution stability | `R/plots/attribution_stability`, `R/statistics/attribution_stability*.csv` | `3_5` |
| Fig. 2b-d,g; Supp. Tables 15-18, 40-42, 57-59; Supp. Figs. 21, 22, 34, 44 | IDWS embeddings and sample-level tests | `R/plots/idws_*` | `3_1` |
| Fig. 2c; Supp. Figs. 19, 20, 32, 33, 42, 43 | IDWS tissue maps | `R/plots/idw_<value>_p<p>_<label>_subset`, `per_graph_<value>_p<p>/` | `3_2` |
| Supp. Table 49 | Does the CPS map keep the model's score (PCs' share of the logit variance; tissue intensity; CPS weights vs intensity and label) | `R/statistics/cps_diagnostic_summary.csv`, `cps_diagnostic_tissues.csv` | `3_6` |
| Fig. 3b; Supp. Figs. 35 | Niche types | `R/plots/niche_types_<NAME>` | `4_1` |
| Fig. 3c,d; Fig. 5f; Supp. Tables 26-29, 43-46, 60-63; Supp. Figs. 36, 45 | Niche abundance and composition vs response | `R/plots/niche_response_<NAME>`, `niche_composition_<NAME>` | `4_2` |
| Fig. 3e,f; Supp. Tables 30, 47, 50, 64; Supp. Fig. 25 | Niche markers and gene-set enrichment | `R/plots/niche_markers_<NAME>`, `niche_enrichment_<NAME>`, `R/statistics/niche_enrichment_<NAME>.csv` | `4_3` |
| Supp. Table 32 | Where one cell state sits (share per niche type, by label) | `R/statistics/state_location_<state>.csv`, `state_location_<state>_tissues.csv` | `4_9` |
| Supp. Table 66 | Per-core reading of multi-core tissues (CODEX): cores without the defining niche, their composition, scores and markers | `R/statistics/core_scores.csv`, `core_tests.csv` | `4_10` |
| Fig. 3g; Fig. 5d,g | Niche maps of chosen tissues | `R/plots/niche_maps_<NAME>`, `niche_maps_<NAME>/<graph>` | `4_5` |
| Table 1; Supp. Tables 31, 48, 51, 65 | Out-of-fold evidence by niche type and cell type (core niche over the k-means seeds); its alignment with the sCCA variates | `R/statistics/evidence_by_niche_types.csv`, `evidence_scca_alignment.csv` | `4_8` |
| Fig. 2g,h; Supp. Tables 21, 23-25; Supp. Fig. 24 | Responder-like regions in Non-responders (CosMx): burden by best response, effect on the predictions, maps | `R/plots/regions_burden`, `regions_impact`, `regions_maps`, `R/statistics/regions_{graphs,tests,states}.csv` | `4_4` |
| Supp. Table 19 | Representative tissues for the IDWS maps (rule-based) | `R/plots/idws_exemplars`, `R/statistics/idws_exemplars.csv` | `4_4` |
| Supp. Table 22 | Robustness: per slide, leave one out, within-slide permutations, thresholds | `R/statistics/robustness.csv` | `4_4` |
| Supp. Table 18 | IDWS without the head weights (sensitivity; not label-free) | `R/statistics/idws_cell_types_standardized.csv`, `R/plots/idws_relative_types_standardized` | `3_1 --tag _standardized` |
| Fig. 2e,f; Supp. Table 20; Supp. Fig. 23 | Neighbour enrichment (log2 observed / expected) by label | `R/plots/neighbours_primary`, `neighbours_delta_hop<h>`, `R/statistics/neighbours_{oe,tests}.csv` | `4_4` |
| Supp. Tables 33, 52, 67; Supp. Figs. 26, 37, 46 | sCCA sparsity CV, null, component selection | `R/plots/scca_cv`, `scca_null`, `scca_model_fit`, `R/statistics/scca_null.csv` | `5_1`, `5_2` |
| Supp. Fig. 17 | sCCA fits of all datasets | `REPORT/scca_fit_grid.*` | `5_6` |
| Supp. Tables 34, 35, 53, 54, 68, 69; Supp. Figs. 27, 38, 47 | sCCA loadings, maps, response per component | `R/plots/scca_loadings_C<c>`, `scca_maps/`, `R/statistics/scca_response.csv` | `5_3` |
| Supp. Fig. 28; Supp. Table 72 | sCCA gene-set enrichment and marker categories | `R/plots/scca_enrichment/*`, `R/plots/scca_categories_<column>_C<c>` | `5_4` |
| Fig. 4b; Fig. 5e; Supp. Table 36 | sCCA component summary: per pole, gene sets (both nulls), categories, cell types carrying it, top genes, names | `R/plots/scca_component_summary[_main]`, `R/statistics/scca_component_{summary,sets,categories,cells}.csv` | `5_7` |
| Fig. 4c-f; Supp. Tables 37, 55, 70; Supp. Figs. 29, 39, 48 | Spatial character of the components: global Moran's I, pole hotspots (local Moran's I), domain size (correlogram) | `R/plots/scca_moran`, `scca_hotspots`, `scca_correlogram`, `scca_hotspot_maps`, `R/statistics/scca_{moran,lisa,correlogram,spatial_tests}.csv` | `5_8` |
| Fig. 4g; Supp. Table 38 | SORBET refitted on k sCCA directions vs k PCA directions vs random directions of the same sparsity, against every marker | `R/plots/scca_directions`, `R/scca_directions/scca_directions{,_comparison}.csv` | `5_9` |
| Supp. Data 3 | Concordance of the marker readouts | `R/plots/marker_concordance`, `R/statistics/table_marker_concordance.tex` | `5_5` |

## Notes

**Determinism.** Splits, partitions, nulls and training draws are seeded. On CPU, reruns of the cached models (sgc, kern) reproduce their predictions exactly; on GPU, the learned convolutions use nondeterministic scatter and differ slightly. Every run records its options in `perf/<run>/args.json`; the ablation summary lists any setting in which a row differs from the reference.

**Transductive, label-free steps.** Fitted without labels on cells that include the test graphs': the CosMx Pearson residuals (per FOV, so each graph uses its own cells only), the cell-type gates and the partition anchors (per graph). The clinical biomarkers are not among them: the Otsu threshold of a protein score and the gene mean and SD of a signature are refit on each split's training graphs (`1_4_clinical_biomarker.py`); only the descriptive all-graph AUROC it prints uses a threshold from all graphs. The input z-score uses each split's training graphs (`--standardize train`, the default); the `std_all` row fits it on all graphs instead. The combined model of stage 2 has no held-out graphs and standardizes over all cells. The IMC `correct` row adds an intensity correction fitted on the cells of all graphs (`--correct total`), which the reference does not use.

**Gene sets** (`resources/gene_sets/`, read by `4_3` and `5_4`). MSigDB release 2024.1.Hs, human symbols, downloaded 2026-11-05 from `https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/<file>` (MSigDB terms of use: https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp). Liberzon et al. 2015, Cell Systems; Liberzon et al. 2011, Bioinformatics.

| File | Collection | Sets | SHA-256 |
|---|---|---|---|
| `h.all.v2024.1.Hs.symbols.gmt` | Hallmark (`hallmark`) | 50 | `ee2463540042078bfa3f67828e1e223bb354446d9fbb4d22845866835ba5c772` |
| `c2.cp.reactome.v2024.1.Hs.symbols.gmt` | C2 Reactome (`reactome`) | 1736 | `9ea1b5e656597daf423e41c5ebcaa9892bfedf3292fff768605d7b0d5e5e9703` |
| `c5.go.bp.v2024.1.Hs.symbols.gmt` | C5 GO biological process (`gobp`) | 7608 | `71df041c352cc810c11847db328bb94925c5448a009f310d224f2e8baa60b792` |
| `c8.all.v2024.1.Hs.symbols.gmt` | C8 cell-type signatures (`celltypes`) | 840 | `05846d1dbadd6b86686362764d47a6268bdd14ad349e3469f338359d33994d60` |

The curated melanoma / immunotherapy sets (`curated/`) are converted from the papers' supplements by `scripts/convert_curated_gene_sets.pl`; the 7 primary sets are listed in `curated/primary.txt` (`resources/gene_sets/README.md`). Gene symbols are mapped to current HGNC approved symbols before matching (`resources/gene_sets/hgnc_symbol_map.tsv`, built by `scripts/build_hgnc_symbol_map.pl` from the HGNC complete set, downloaded 2026-11-07 from `https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt`).

**Marker categories** (`resources/marker_categories/`, `5_4 --annotation`): IMC / CODEX lineage and function per marker, checked against GO (`go_support.py`) and the Human Protein Atlas (`lineage_support.py`); CosMx lineage and program per gene by rule from the same HPA table (`cosmx_lineage.py`; README there).

| File | Source | Version | SHA-256 |
|---|---|---|---|
| `resources/go/go-basic.obo.gz` | http://purl.obolibrary.org/obo/go/go-basic.obo (gzipped here) | releases/2026-07-26 | `cebb98b045209f3e494ae822c4faf2ef006e1f1a94703b5985d0f045136b95a7` |
| `resources/go/goa_human.gaf.gz` | http://current.geneontology.org/annotations/goa_human.gaf.gz | GAF 2.2, 2026-05-21 | `db472faff1785878521693af62646546cea6af4a386609dd01c72c0554a46a30` |
| `resources/hpa/proteinatlas.tsv.zip` | https://www.proteinatlas.org/download/proteinatlas.tsv.zip | downloaded 2026-11-05; table 2026-06-03 | `ad401f8519ecdee5b67b0ad3bf28175d402d1ea0ad6c542b90fcab2bee39b470` |

Gene Ontology Consortium 2023, Genetics; Ashburner et al. 2000, Nat Genet (GO, CC BY 4.0). Karlsson et al. 2021, Sci Adv; Uhlen et al. 2019, Science; Uhlen et al. 2015, Science (HPA, CC BY-SA 4.0).
