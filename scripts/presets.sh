#!/bin/bash
# Per-dataset presets of the drivers (source it after setting DATASET; a later source for another DATASET in the same
# shell replaces the previous dataset's values, keeping values set by hand; used by 1_1_fit_sgc_model.sh,
# 1_3_ablation_study.sh, 1_2_fit_published_baselines.sh, 1_4_cosmx_slide_holdout.sh and 2_1_fit_combined_models.sh). Sets,
# unless already set:
#   L        learning directory (repeat_* split records)        G      OmicsGraph directory
#   KEY      node data key of the features                       LOC    --locations (and --px_size) of the cell coordinates
#   BKEY     node data key of the baselines (generic and published): KEY on every dataset, so every method has the
#            same input. (IMC until 2026-11-20: EXTRA --correct total, an intensity correction fitted on the cells of
#            all graphs, and BKEY asinh_c5_rq995_ctot, the stored corrected key; now only the ladder's correct row.
#            To reproduce those runs: EXTRA="--correct total" BKEY=asinh_c5_rq995_ctot)
#   EXTRA    dataset options (none for the paper's cohorts)      MARKER --marker anchoring the partitions (and --anchor_raw)
#   GRAPH    cell graph (default knn:6)                          PY     the python command (default python3 -u)
#   REPEATS  the repeats of L (default: all repeat_*)
#   LOGS     the drivers' log directory (default <repository root>/logs; per-run LOGDIR subdirectories)
#   OMP_, MKL_, OPENBLAS_, NUMEXPR_NUM_THREADS   exported as 6 for the driver's own python calls (each pool job gets
#            THREADS instead: gpu_pool.sh); the OpenBLAS of the numpy / scipy wheels aborts ("too many memory regions",
#            segmentation fault) when it starts a thread per core on machines of > 128 cores
# Also sets SCRIPTS (this directory) and ROOT (the repository root), exports PYTHONPATH with the root (import
# SORBET), and defines baseline_rows (summary rows of the baselines; below). Run the drivers from the repository root: the dataset paths below are relative to it.
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(dirname "$SCRIPTS")
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} \
       OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-6}
LOGS=${LOGS:-$ROOT/logs}
DATASET=${DATASET:?set DATASET=cosmx, imc, codex, xenium_brca or xenium_fibrosis}
# sourced again for another dataset in the same shell (or a subshell of it): drop the values the previous source set,
# so they are not kept as if they were overrides (a value set by hand, differing from the previous preset, is kept)
_PRESET_VARS="L G KEY BKEY LOC EXTRA MARKER GRAPH REPEATS"
if [ -n "${_PRESETS_FOR:-}" ] && [ "$_PRESETS_FOR" != "$DATASET" ]; then
    for _v in $_PRESET_VARS; do _p=_PRESET_$_v; [ "${!_v-}" == "${!_p-}" ] && unset $_v; done
fi
case $DATASET in
    cosmx) _L=outputs/CosMx/learning/; _G=data/CosMx/graphs/; _KEY=pearson_c5; _BKEY=$_KEY
           _LOC="--locations data/CosMx/processed_data/combined_polygons.p --px_size 0.18"; _EXTRA=""
           _MARKER="--marker Mean.S100B" ;;
    imc)   _L=outputs/IMC/learning/; _G=data/IMC/graphs/; _KEY=asinh_c5_rq995; _BKEY=$_KEY
           _LOC="--locations data/IMC/cell_locations.p"; _EXTRA=""
           _MARKER="--marker Cell_148Nd_PANCK --anchor_raw" ;;
    codex) _L=outputs/CODEX/learning/; _G=data/CODEX/graphs/; _KEY=log_p100_zc4; _BKEY=$_KEY
           # coordinates: pixels of the 1920 x 1440 px images (per image max 1919 x 1439); Schurch et al. 2020: "Lateral
           # resolution (nm/pixel): 377.442". Before 2026-11-06 read as um (patches of ~30 um, "80 um")
           _LOC="--locations data/CODEX/cell_locations.p --px_size 0.377442"; _EXTRA=""
           _MARKER="--marker CD20 --anchor_raw" ;; # until 2026-11-05: Cytokeratin (now the anchor_ck row)
    # supplementary cohorts (2026-11-18; provisional settings for a first check, not part of the paper's runs).
    # Coordinates in um (--px_size 1). Anchor EPCAM from the raw counts (provisional; no S100B-like protein in Xenium).
    xenium_brca) # TNBC, Xenium Prime 5K, 44 patients, pCR 1 / RD 0 (GSE348499). The 1,000 genes of highest residual variance
           # (0_xenium_brca_select_genes.py), cut to 4 tiles of 1 mm per patient (0_tile_graphs.py; TILES=epithelial,
           # the default: the most epithelial tiles, as FOVs / ROIs are placed in tumour; random: the sensitivity rule).
           # Whole sections (up to ~200k cells) did not fit the GPU (one tissue at a time); the tiles are FOV / core sized,
           # so the paper's settings apply (20 partition draws). Statistics cache in host memory.
           # GENES=all: every gene measured in all 44 sections (~5,100; graphs_all_tiles_<rule>, the same tiles and splits)
           # TILES=none: the whole sections (graphs_hvg1000, outputs/xenium_brca_whole/; needs the blocked gather / quantile
           # of 2026-11-18 to fit the GPU, and its own splits from 1_0_setup_model.py)
           _T=${TILES:-epithelial}
           if [ "$_T" == "none" ]; then _L=outputs/xenium_brca_whole/learning/; _G=data/xenium_brca/graphs_hvg1000/
              _LOC="--locations data/xenium_brca/processed_data/combined_polygons.p --px_size 1"
           else
              if [ "${GENES:-hvg1000}" == "all" ]; then _L=outputs/xenium_brca_all_tiles_$_T/learning/; _G=data/xenium_brca/graphs_all_tiles_$_T/
              else _L=outputs/xenium_brca_tiles_$_T/learning/; _G=data/xenium_brca/graphs_hvg1000_tiles_$_T/; fi
              _LOC="--locations data/xenium_brca/processed_data/combined_polygons_tiles_$_T.p --px_size 1"
           fi
           _KEY=pearson_c5; _BKEY=$_KEY
           _EXTRA="--cache_store cpu"
           # whole sections: the graphs' features (~12 GB for 3.05M cells x 1,000 genes) stay on the host too
           [ "$_T" == "none" ] && _EXTRA="--cache_store cpu --graph_store cpu"
           _MARKER="--marker EPCAM --anchor_raw" ;;
    xenium_fibrosis) # pulmonary fibrosis, Xenium 343 genes (GSE250346). FIB_LABEL=affect (default; 21 patients, more 1 /
           # less affected 0, mixed patients and controls left out) or disease (35 patients, fibrosis 1 / control 0).
           # 4 tiles of 1 mm per patient, round-robin over its TMA cores (0_tile_graphs.py --groups_csv; TILES=random, the
           # default: the cores were already placed by pathologists in more / less affected regions, and an epithelial
           # rule would pick the least fibrotic parenchyma; dense: the sensitivity rule)
           # TILES=none: the whole TMA cores of each patient side by side (graphs_<label>, outputs/xenium_fibrosis_<label>/)
           _FL=${FIB_LABEL:-affect}; _T=${TILES:-random}
           if [ "$_T" == "none" ]; then
              _L=outputs/xenium_fibrosis_${_FL}/learning/; _G=data/xenium_fibrosis/graphs_${_FL}/
              _LOC="--locations data/xenium_fibrosis/processed_data/cell_locations_${_FL}.p --px_size 1"
           else
              _L=outputs/xenium_fibrosis_${_FL}_tiles_$_T/learning/; _G=data/xenium_fibrosis/graphs_${_FL}_tiles_$_T/
              _LOC="--locations data/xenium_fibrosis/processed_data/cell_locations_${_FL}_tiles_$_T.p --px_size 1"
           fi
           _KEY=pearson_c5; _BKEY=$_KEY; _EXTRA="--cache_store cpu"
           _MARKER="--marker EPCAM --anchor_raw" ;;
    seaad) # SEA-AD middle temporal gyrus, MERFISH 140 genes, 27 donors (0_preprocess_seaad_merfish.py). SEAAD_LABEL=adnc
           # (default; AD neuropathological change Intermediate / High 1, Not AD / Low 0; 14 / 13) or dementia (10 / 17).
           # SEAAD_REGION=column (default; the authors' L1-L6 cortical column of each section, 2.4k-32k cells per donor) or
           # all (whole sections, up to 188k cells: graphs kept on the host). Anchors uniform (--marker none; no tumour-like
           # compartment; pre-specified 2026-11-18): the gene anchors are ladder rows. Sparse tissue (~440 cells / mm2,
           # median kNN edge ~35 um): an 80 um patch holds only a few cells (patch160 / patch320 rows: the scale check)
           _SL=${SEAAD_LABEL:-adnc}; _SR=${SEAAD_REGION:-column}
           _L=outputs/seaad_${_SL}_${_SR}/learning/; _G=data/seaad/graphs_${_SL}_${_SR}/; _KEY=pearson_c5; _BKEY=$_KEY
           _LOC="--locations data/seaad/processed_data/cell_locations_${_SL}_${_SR}.p --px_size 1"
           _EXTRA="--cache_store cpu"; [ "$_SR" == "all" ] && _EXTRA="--cache_store cpu --graph_store cpu"
           _MARKER="--marker none" ;;
    *) echo "Unknown DATASET $DATASET (cosmx, imc, codex, xenium_brca, xenium_fibrosis or seaad)" >&2; exit 1 ;;
esac
L=${L:-$_L}; G=${G:-$_G}; KEY=${KEY:-$_KEY}; BKEY=${BKEY:-$_BKEY}; LOC=${LOC:-$_LOC}; EXTRA=${EXTRA-$_EXTRA}; MARKER=${MARKER:-$_MARKER}
GRAPH=${GRAPH:-knn:6}
PY=${PY:-"python3 -u"}
REPEATS=${REPEATS:-$(ls -d $L/repeat_* 2>/dev/null | sed 's/.*repeat_//' | sort -n | tr '\n' ' ')}
[ -n "$REPEATS" ] || { echo "no repeat_* in $L" >&2; exit 1; }
for _v in $_PRESET_VARS; do printf -v _PRESET_$_v '%s' "${!_v-}"; done; _PRESETS_FOR=$DATASET

# baseline_rows DIR [C]: 1_3_summarize_ablation.py rows "label|tier|run", one per line, of the baselines fitted on the
# split records of DIR: the generic baselines (1_2_fit_generic_baselines.py, runs bl_<name>_<BKEY>_C<C>; only C, default
# 0.1, the reference's; prior and attention_mil have no C), the clinical biomarkers (1_4_clinical_biomarker.py, cb_*) and
# the published baselines (1_2_fit_published_baselines.sh, ext_*_<BKEY>*; HEIST's ext_heist_nonmarker_all_<BKEY or counts>)
baseline_rows() {
    local c=${2:-0.1} b run runs
    runs=$(ls $1/repeat_*/perf 2>/dev/null | grep -v ':$' | sort -u) # the runs of any repeat
    [ -n "$runs" ] || return 0
    for b in prior pseudobulk_mean pseudobulk_counts subgraph_mean subgraph_mean_shuffled cell_mil attention_mil composition cellular_neighborhoods; do
        for run in bl_${b}_${BKEY} bl_${b}_${BKEY}_C$c; do echo "$runs" | grep -qx "$run" && echo "bl_$b|base|$run"; done
    done
    for run in $(echo "$runs" | grep '^cb_'); do echo "$run|clinical|$run"; done
    for run in $(echo "$runs" | grep -E "^ext_[^_]+_${BKEY}([^A-Za-z0-9]|$)" | grep -vE "^ext_[^_]+_${BKEY}_ctot"); do echo "${run#ext_}|published|$run"; done # 1_2_fit_published_baselines.sh
    for run in $(echo "$runs" | grep -xE "ext_heist_nonmarker_all_(${BKEY}|counts)"); do echo "${run#ext_}|published|$run"; done # HEIST (CosMx: raw counts)
}
