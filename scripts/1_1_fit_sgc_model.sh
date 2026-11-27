#!/bin/bash
# Fits the patch models (1_1_fit_sgc_model.py) with the per-dataset settings (the reference sgc_nf: MODEL=sgc; the
# distance-kernel model: MODEL=kern), optionally in parallel on GPUs, and summarizes the runs.
#
# Usage (from the repository root): DATASET=imc|cosmx|codex bash scripts/1_1_fit_sgc_model.sh
#   MODEL       sgc (default; 2 neighbour-mean hops; ARGS "--ppr", "--aggregators max std" add fixed blocks), kern
#               (Gaussian kernel means at 10 / 25 / 60 um), or a learned model: sage, gcn, gin, gat, gatv2 (ConvSorbet) or sgcproj (SGCProjSorbet) (2 x 32,
#               epochs chosen out-of-fold; not cached: much slower, and GPU reruns differ (nondeterministic scatter))
#   NAME        output run name (default: <MODEL>_<DATASET>); runs NAME_{f,p,a}_s<seed>_C<C>
#   SEEDS       default "0 1 2"; REPEATS: default all repeat_* of L; C: default 0.1
#   ARGS        extra 1_1_fit_sgc_model.py options (e.g. "--slow", "--calibration none", "--bandwidths 10 25")
#   presets     L (learning dir), G (graphs), KEY, LOC (locations), EXTRA, MARKER, GRAPH (default knn:6), PY
#   GPUS="0 1 2 3": one job per (seed, repeat) on these GPU slots (repeat an index for several jobs per GPU), per-job
#               logs in LOGDIR (default $LOGS/<NAME>_<time>/, LOGS: <repository root>/logs), THREADS CPU threads per job (default: cores / slots);
#               without GPUS: one process, in order
#   SUMMARY_ONLY=1: only the summary of existing runs
# Summary (per C; 1_3_summarize_ablation.py): AUROC, f - a (what the graph columns add), AUPR, F1, sensitivity,
# specificity, PPV, NPV, Brier and log loss of the model (f), and the uncalibrated mean patch probability (p) against it.
set -u -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/presets.sh" # L G KEY LOC EXTRA MARKER GRAPH PY REPEATS
MODEL=${MODEL:-sgc}
NAME=${NAME:-${MODEL}_$DATASET}
SEEDS=${SEEDS:-"0 1 2"}
C=${C:-0.1}
ARGS=${ARGS-}
CMD="$PY $SCRIPTS/1_1_fit_sgc_model.py $L $G $KEY $NAME $LOC --graph $GRAPH $EXTRA $MARKER --model $MODEL --C $C $ARGS"

source "$(dirname "${BASH_SOURCE[0]}")/gpu_pool.sh" # gpu_pool JOBFILE LOGDIR "SLOTS"

POOL_FAILED=0 # a failed fit: the summary still runs (it shows what exists), then the script exits non-zero
if [ -z "${SUMMARY_ONLY:-}" ]; then
    echo "== $NAME: $CMD --seed $SEEDS --repeats $REPEATS"
    if [ -n "${GPUS:-}" ]; then
        LOGDIR=${LOGDIR:-$LOGS/${NAME}_$(date +%Y%m%d_%H%M%S)}; mkdir -p $LOGDIR
        JOBS=$LOGDIR/jobs.txt; : > $JOBS
        for sd in $SEEDS; do for r in $REPEATS; do echo "${NAME}_s${sd}_r${r}|$CMD --seed $sd --repeats $r" >> $JOBS; done; done
        gpu_pool $JOBS $LOGDIR "$GPUS" || { POOL_FAILED=1; echo "== some jobs failed (see above); the summary below is incomplete"; }
    else
        $CMD --seed $SEEDS --repeats $REPEATS 2>&1 | { grep -v "it/s" || true; } || { echo "== the fit failed"; exit 1; }
    fi
fi

echo
for c in $C; do # the summary of each C: the model (f) with its metrics, and the uncalibrated patch mean (p) against it
    c=$(awk -v c=$c 'BEGIN {printf "%g", c}') # as the run names (Python's {C:g})
    $PY $SCRIPTS/1_3_summarize_ablation.py $L --reference "f|$MODEL|${NAME}_f_s{seed}_C${c}" --rows "p|$MODEL|${NAME}_p_s{seed}_C${c}" \
        --seeds $SEEDS --title "$NAME ($DATASET), C $c, repeats $REPEATS" || POOL_FAILED=1
done
if [ $POOL_FAILED -ne 0 ]; then
    echo "== FAILED: some fits or a summary did not finish. Runs of the same name from an earlier fit may still be on disk and are in the summary above; refit before using it"
    exit 1
fi
