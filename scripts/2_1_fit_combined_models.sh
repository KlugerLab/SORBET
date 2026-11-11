#!/bin/bash
# Fits the combined models of the interpretability stages: one model per dataset on all graphs (1_1_fit_sgc_model.py
# --all_graphs), with the reference's settings (presets.sh: key, locations, graph, anchor marker, dataset options; sgc,
# C 0.1), saved with its data options to <R>/models/combined_model.pt. Then 2_2 onwards read it (scripts/REPRODUCE.md,
# Interpretability).
#
# Usage (from the repository root): GPUS="2 3 4" bash scripts/2_1_fit_combined_models.sh 2>&1 | tee logs/combined.log
#   DATASETS    default "imc cosmx codex"
#   R_<dataset> reasoning directory (default: next to the learning directory, e.g. outputs/IMC/reasoning/ for
#               outputs/IMC/learning/; created if missing)
#   SEED        default 0 (one combined model per dataset)
#   MODEL, C    default sgc, 0.1 (the reference)
#   ARGS        extra 1_1_fit_sgc_model.py options
#   FORCE=1     refit a dataset whose combined model exists (default: skipped with a message, so a model the later
#               stages already used is not replaced silently)
#   GPUS        GPU slots (one job per dataset; gpu_pool.sh); without GPUS: one dataset after the other here
#   THREADS, LOGDIR (default $LOGS/combined_<time>/: jobs.txt and a log per dataset; 1_5_check_runs.py checks them)
set -u -o pipefail
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASETS=${DATASETS:-"imc cosmx codex"}
SEED=${SEED:-0}; MODEL=${MODEL:-sgc}; C=${C:-0.1}; ARGS=${ARGS-}
source $SCRIPTS/gpu_pool.sh # gpu_pool JOBFILE LOGDIR "SLOTS"
LOGS=${LOGS:-$(dirname $SCRIPTS)/logs}
LOGDIR=${LOGDIR:-$LOGS/combined_$(date +%Y%m%d_%H%M%S)}; mkdir -p $LOGDIR
JOBS=$LOGDIR/jobs.txt; : > $JOBS

for ds in $DATASETS; do
    # the dataset's presets in a subshell (presets.sh keeps variables that are already set)
    rv="R_$ds"
    line=$(DATASET=$ds SEED=$SEED MODEL=$MODEL C=$C ARGS="$ARGS" FORCE=${FORCE:-} R_GIVEN=${!rv:-} bash -c '
        source "'$SCRIPTS'/presets.sh" > /dev/null || exit 1
        R=${R_GIVEN:-$(dirname ${L%/})/reasoning/}
        if [ -f $R/models/combined_model.pt ] && [ -z "$FORCE" ]; then echo "SKIP|$R"; exit 0; fi
        mkdir -p $R
        echo "combined_$DATASET|$PY $SCRIPTS/1_1_fit_sgc_model.py $L $G $KEY combined_$DATASET $LOC --graph $GRAPH $EXTRA $MARKER --model $MODEL --C $C --seed $SEED --all_graphs --reasoning_dir $R $ARGS"
    ') || { echo "== $ds: presets failed (DATASET=$ds)"; exit 1; }
    case $line in
        SKIP\|*) echo "== $ds: ${line#SKIP|}models/combined_model.pt exists; skipped (FORCE=1 to refit)" ;;
        *) echo "$line" >> $JOBS; echo "== $ds: ${line#*|}" ;;
    esac
done

[ -s $JOBS ] || { echo "== nothing to fit"; exit 0; }
if [ -n "${GPUS:-}" ]; then
    gpu_pool $JOBS $LOGDIR "$GPUS" || { echo "== some fits failed (see above; python3 scripts/1_5_check_runs.py --log_dirs $LOGDIR)"; exit 1; }
else
    while IFS= read -r line; do
        name=${line%%|*}; cmd=${line#*|}
        echo "== $name"; bash -c "$cmd" < /dev/null 2>&1 | tee $LOGDIR/$name.log || { echo "== $name failed"; exit 1; }
    done < $JOBS
fi
echo "== combined models: $(cut -d'|' -f1 $JOBS | tr '\n' ' ')(logs in $LOGDIR)"
