#!/bin/bash
# Fits the published (literature) baselines of external/ (external/run_<method>.py, published code in external/src/) on
# one dataset with its default graphs and normalization key (presets.sh), over all repeats, in parallel on GPUs and CPUs,
# and summarizes the runs.
#
# Usage (from the repository root): DATASET=imc|cosmx|codex bash scripts/1_2_fit_published_baselines.sh
#   METHODS     default "spacegm s3cima cytocommunity cellcnn citrus augur heist nepsta"; a subset re-runs only those methods
#               (e.g., METHODS="heist nepsta"; the other methods' runs are kept and summarized only if listed)
#               GPU methods (torch): spacegm, s3cima, cytocommunity, heist, nepsta; CPU methods: cellcnn (tensorflow-cpu),
#               citrus, augur (R)
#   GPUS="0 1": GPU slots of the GPU methods (repeat an index for several jobs per GPU, "0 0 1 1"); without GPUS every
#               method runs on the CPU slots (SPACE-GM and CytoCommunity with --device cpu: slow)
#   CPU_WORKERS CPU method jobs run at once (default: cores / 8, at least 1); they run alongside the GPU jobs
#   THREADS     CPU threads per job (default: cores / (GPU slots + CPU_WORKERS), at most 64); Augur's --n_threads too
#   ARGS_<METHOD>  extra options of one runner, e.g. ARGS_SPACEGM="--num_iterations 20000", ARGS_AUGUR="--cell_types x.csv"
#               (ARGS_AUGUR="--rescore_only" with METHODS=augur re-scores an earlier Augur fit without R: its _top run)
#   TAG         suffix of the run names (default none: ext_<method>_<KEY>..., the runners' default names); set it when
#               ARGS_<METHOD> changes a method, so its runs do not overwrite the default ones
#   TF_PY       python of the TensorFlow environment for CellCnn (default /opt/tf/bin/python -u if present, else PY)
#   REFERENCE   summary reference "label|tier|pattern" (default: SORBET's reference runs, abl_<DATASET>_ref_f_s{seed}_C0.1
#               of the ladder / REPRODUCE, else sgc_<DATASET>_f_s{seed}_C0.1 (1_1_fit_sgc_model.sh's default name); without
#               either, the first method, with a message)
#   presets     L (learning dir), G (graphs), KEY, LOC (locations), PY, REPEATS (default all repeat_* of L), LOGS
#   SUMMARY_ONLY=1: only the summary of existing runs
#
# One job per (method, repeat), each running all folds of its repeat. Methods with cached inputs (CITRUS FCS files, Augur
# tables, SPACE-GM graphs and subgraph chunks, CytoCommunity KNN graphs, HEIST cell embeddings) build them first, once per
# method (--prepare_only), so that parallel jobs only read them; HEIST's on the first GPU slot (its published
# mutual-information step needs CUDA; without GPUS, on the CPU: slow). HEIST reads CosMx raw counts and the other datasets'
# KEY; NePSTA keeps its subgraphs in memory (--cache_subgraphs; ~3 GB per CosMx job). Jobs are listed longest first. Logs in LOGDIR (default
# $LOGS/published_baselines_<DATASET>_<time>/): prepare_<method>.log, gpu/<job>.log, cpu/<job>.log.
# Needs the published code (bash external/fetch_<method>.sh) and, for CITRUS / Augur, the R packages (the docker image).
set -u -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/presets.sh" # L G KEY BKEY LOC PY REPEATS (and SCRIPTS ROOT LOGS)
KEY=$BKEY # the baselines' key (presets.sh: the features' key)
source "$SCRIPTS/gpu_pool.sh" # gpu_pool JOBFILE LOGDIR "SLOTS"
METHODS=${METHODS:-"spacegm s3cima cytocommunity cellcnn citrus augur heist nepsta"}
GPUS=${GPUS:-}
TAG=${TAG:-}
EXT=$ROOT/external
if [ -z "${TF_PY:-}" ]; then
    if [ -x /opt/tf/bin/python ]; then TF_PY="/opt/tf/bin/python -u"; else TF_PY=$PY; fi
fi
set -- $LOC; LOC_FILE=$2 # the coordinates file alone (CytoCommunity's KNN graphs need no px_size)

is_gpu_method() { case $1 in spacegm|s3cima|cytocommunity|heist|nepsta) return 0 ;; *) return 1 ;; esac; }
has_cache() { case $1 in spacegm|cytocommunity|citrus|augur|heist) return 0 ;; *) return 1 ;; esac; }
src_dir() { case $1 in cellcnn) echo CellCnn ;; s3cima) echo S3-CIMA ;; spacegm) echo space-gm ;; cytocommunity) echo CytoCommunity ;;
                       heist) echo HEIST ;; nepsta) echo NePSTA ;; esac; }
HEIST_INPUT=$([ $DATASET = cosmx ] && echo counts || echo $KEY) # HEIST: raw counts (its own normalization) or KEY's intensities
method_args() { local v="ARGS_$(echo $1 | tr a-z A-Z)"; echo "${!v-}"; }
run_name() { # the run (perf directory) names of a method; Augur writes one run per combination of its cell types
    case $1 in
        citrus)        echo ext_citrus_${KEY}$TAG ;;
        augur)         echo ext_augur_${KEY}_kmeans10${TAG}_mean ext_augur_${KEY}_kmeans10${TAG}_cells ext_augur_${KEY}_kmeans10${TAG}_augur ext_augur_${KEY}_kmeans10${TAG}_top ;;
        cellcnn)       echo ext_cellcnn_${KEY}$TAG ;;
        s3cima)        echo ext_s3cima_${KEY}_BG$TAG ;;
        spacegm)       echo ext_spacegm_${KEY}$TAG ;;
        cytocommunity) echo ext_cytocommunity_${KEY}_kmeans10$TAG ;;
        heist)         echo ext_heist_nonmarker_all_${HEIST_INPUT}$TAG ;;
        nepsta)        echo ext_nepsta_${KEY}$TAG ;;
    esac
}
method_cmd() { # METHOD DEVICE (cpu or cuda:0): the runner command without --repeats
    local m=$1 dev=$2 name
    case $m in augur) name=ext_augur_${KEY}_kmeans10$TAG ;; *) name=$(run_name $m) ;; esac
    case $m in
        citrus)        echo "$PY $EXT/run_citrus.py $G $L $KEY --output_dirname $name $(method_args $m)" ;;
        augur)         echo "$PY $EXT/run_augur.py $G $L $KEY --n_threads $THREADS --output_dirname $name $(method_args $m)" ;;
        cellcnn)       echo "TF_NUM_INTRAOP_THREADS=$THREADS TF_NUM_INTEROP_THREADS=2 $TF_PY $EXT/run_cellcnn.py $G $L $KEY --output_dirname $name $(method_args $m)" ;;
        s3cima)        echo "$PY $EXT/run_s3cima.py $G $L $KEY $LOC --output_dirname $name $(method_args $m)" ;; # GPU if visible
        spacegm)       echo "$PY $EXT/run_spacegm.py $G $L $KEY $LOC --device $dev --output_dirname $name $(method_args $m)" ;;
        cytocommunity) echo "$PY $EXT/run_cytocommunity.py $G $L $KEY --locations $LOC_FILE --device $dev --output_dirname $name $(method_args $m)" ;;
        heist)         echo "$PY $EXT/run_heist.py $G $L $HEIST_INPUT $LOC --device $dev $([ $dev = cpu ] && echo --mi_device cpu) --output_dirname $name $(method_args $m)" ;;
        nepsta)        echo "$PY $EXT/run_nepsta.py $G $L $KEY $LOC --cache_subgraphs --output_dirname $name $(method_args $m)" ;; # GPU if visible
        *) echo "Unknown method $m (spacegm s3cima cytocommunity cellcnn citrus augur heist nepsta)" >&2; return 1 ;;
    esac
}

NPROC=$( (env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 8) # without the OMP_* limits, which GNU nproc obeys (presets exports OMP_NUM_THREADS)
NG=$(echo $GPUS | wc -w)
CPU_WORKERS=${CPU_WORKERS:-$(( NPROC / 8 > 0 ? NPROC / 8 : 1 ))}
export THREADS=${THREADS:-$(( NPROC / (NG + CPU_WORKERS) > 0 ? NPROC / (NG + CPU_WORKERS) : 1 ))}
[ $THREADS -gt 64 ] && THREADS=64 # OpenBLAS (numpy / scipy wheels) aborts above 128 threads

if [ -z "${SUMMARY_ONLY:-}" ]; then
    # 1. Published code present (fail early, not after hours of other jobs)
    for m in $METHODS; do
        method_cmd $m cpu > /dev/null || exit 1
        case $m in
            citrus|augur) pkg=$([ $m = citrus ] && echo citrus || echo Augur)
                          Rscript -e "suppressPackageStartupMessages(library($pkg))" > /dev/null 2>&1 \
                              || { echo "R package $pkg not installed (Rscript external/install_$m.R; the docker image)" >&2; exit 1; } ;;
            *) src=$(src_dir $m)
               [ -d $EXT/src/$src ] || { echo "external/src/$src missing: bash external/fetch_$m.sh" >&2; exit 1; }
               if [ $m = heist ]; then
                   [ -d $EXT/src/HEIST-weights ] || { echo "external/src/HEIST-weights missing: bash external/fetch_heist.sh" >&2; exit 1; }
                   $PY -c "import magic, pymetis, geovoronoi, safetensors, huggingface_hub" > /dev/null 2>&1 \
                       || { echo "HEIST's Python packages missing: pip install -r external/requirements_heist.txt (the docker image)" >&2; exit 1; }
               fi ;;
        esac
    done
    LOGDIR=${LOGDIR:-$LOGS/published_baselines_${DATASET}_$(date +%Y%m%d_%H%M%S)}; mkdir -p $LOGDIR/gpu $LOGDIR/cpu
    echo "== published baselines on $DATASET ($G, $L, key $KEY): $METHODS; repeats $REPEATS"
    echo "== GPU slots: ${GPUS:-none}; $CPU_WORKERS CPU workers; $THREADS threads per job; logs in $LOGDIR"

    # 2. Cached inputs, once per method (in parallel: each method has its own cache)
    pids=(); names=()
    for m in $METHODS; do
        has_cache $m || continue
        echo "[prepare] $m"
        visible=-1; dev=cpu # HEIST's embeddings need CUDA (its published step): the first GPU slot when there is one
        if [ $m = heist ] && [ $NG -gt 0 ]; then visible=${GPUS%% *}; dev=cuda:0; fi
        OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=$visible \
            bash -c "$(method_cmd $m $dev) --prepare_only" > $LOGDIR/prepare_$m.log 2>&1 &
        pids+=($!); names+=($m)
    done
    for k in "${!pids[@]}"; do
        wait ${pids[$k]} || { echo "== preparing ${names[$k]} failed: see $LOGDIR/prepare_${names[$k]}.log" >&2; exit 1; }
    done

    # 3. One job per (method, repeat): GPU methods on the GPU slots, the others on the CPU slots, both pools at once
    GJOBS=$LOGDIR/gpu/jobs.txt; CJOBS=$LOGDIR/cpu/jobs.txt; : > $GJOBS; : > $CJOBS
    for m in $METHODS; do
        if [ $NG -gt 0 ] && is_gpu_method $m; then jobs=$GJOBS; dev=cuda:0; else jobs=$CJOBS; dev=cpu; fi
        cmd=$(method_cmd $m $dev)
        for r in $REPEATS; do echo "${m}_r${r}|$cmd --repeats $r" >> $jobs; done
    done
    CPU_SLOTS=$(for i in $(seq $CPU_WORKERS); do echo -n "-1 "; done) # CUDA_VISIBLE_DEVICES=-1: no GPU visible
    rc=0; pids=()
    if [ -s $GJOBS ]; then gpu_pool $GJOBS $LOGDIR/gpu "$GPUS" & pids+=($!); fi
    if [ -s $CJOBS ]; then # the pool's "[gpu -1]" lines relabelled "[cpu]"
        ( gpu_pool $CJOBS $LOGDIR/cpu "$CPU_SLOTS" | sed -u 's/^\[gpu -1\]/[cpu]/'; exit ${PIPESTATUS[0]} ) & pids+=($!)
    fi
    for p in "${pids[@]}"; do wait $p || rc=1; done
    [ $rc -ne 0 ] && echo "== some jobs failed (see above); the summary below is incomplete"
fi

# 4. Summary: split-mean AUROC (SE over repeats) and pooled metrics of every run, against REFERENCE
ROWS=()
for m in $METHODS; do for n in $(run_name $m); do
    label=${n#ext_}; label=${label/_${KEY}/}; label=${label/_kmeans10/}; label=${label/_BG/}; ROWS+=("$label|ext|$n")
done; done
if [ -z "${REFERENCE:-}" ]; then
    for ref in abl_${DATASET}_ref sgc_${DATASET}; do # the ladder's reference (REPRODUCE), else 1_1_fit_sgc_model.sh's default name
        if ls -d $L/repeat_*/perf/${ref}_f_s*_C0.1 > /dev/null 2>&1; then REFERENCE="sorbet|core|${ref}_f_s{seed}_C0.1"; break; fi
    done
fi
if [ -z "${REFERENCE:-}" ]; then
    echo "== no SORBET reference (abl_${DATASET}_ref or sgc_${DATASET} runs) in $L: the first method is the reference"
    REFERENCE=${ROWS[0]}; ROWS=("${ROWS[@]:1}")
fi
echo
$PY $SCRIPTS/1_3_summarize_ablation.py $L --reference "$REFERENCE" ${ROWS[@]+--rows "${ROWS[@]}"} \
    --repeats $REPEATS --title "published baselines ($DATASET, $KEY), repeats $REPEATS" --csv $L/published_baselines_${DATASET}${TAG}.csv || rc=1
# a failed job or summary: non-zero exit (the summary above still ran, on whatever exists; folds of an earlier run of the
# same name may be among it, so refit the failed jobs before using the table)
if [ ${rc:-0} -ne 0 ]; then echo "== FAILED: some jobs or the summary did not finish (python3 scripts/1_5_check_runs.py lists the incomplete runs)"; exit 1; fi
