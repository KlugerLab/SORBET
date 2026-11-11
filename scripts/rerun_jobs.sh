#!/bin/bash
# Reruns the jobs of a job file (e.g. jobs_failed.txt of 1_5_check_runs.py) on GPU slots, as the drivers ran them
# (gpu_pool.sh: the same commands, one worker per slot).
#
# Usage (from the repository root): GPUS="2 3 4 5 6 7" bash scripts/rerun_jobs.sh logs/<driver_time>/jobs_failed.txt
#   GPUS     GPU slots; fewer jobs per GPU than the first run after CUDA out-of-memory failures (e.g. one slot per GPU);
#            "-1 -1 -1" runs CPU jobs (e.g. published baselines from a cpu/ job file) on three CPU workers
#   THREADS  CPU threads per job (default: cores / slots)
#   LOGDIR   default <the job file's directory>/rerun_<time>/ (jobs.txt and a log per job; 1_5_check_runs.py checks it)
set -u -o pipefail
JOBFILE=${1:?usage: GPUS=... bash scripts/rerun_jobs.sh JOBFILE}
[ -s "$JOBFILE" ] || { echo "$JOBFILE: no jobs"; exit 0; }
[ -n "${GPUS:-}" ] || { echo "GPUS is not set (e.g. GPUS=\"2 3\"; \"-1 -1\" for CPU jobs)" >&2; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/gpu_pool.sh" # gpu_pool JOBFILE LOGDIR "SLOTS"
LOGDIR=${LOGDIR:-$(dirname "$JOBFILE")/rerun_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$LOGDIR"
cp "$JOBFILE" "$LOGDIR/jobs.txt"
echo "== rerunning $(grep -c . "$JOBFILE") jobs of $JOBFILE; logs in $LOGDIR"
gpu_pool "$LOGDIR/jobs.txt" "$LOGDIR" "$GPUS" || { echo "== some jobs failed again: python3 scripts/1_5_check_runs.py --log_dirs $LOGDIR"; exit 1; }
echo "== done: python3 scripts/1_5_check_runs.py --log_dirs $(dirname "$JOBFILE") (the original jobs should now be complete)"
