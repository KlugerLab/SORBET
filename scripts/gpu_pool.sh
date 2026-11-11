#!/bin/bash
# GPU job pool (source it): gpu_pool JOBFILE LOGDIR "SLOTS"
#   JOBFILE: one job per line, "name|command"; jobs run in file order (put the longest first).
#   SLOTS: GPU indices as CUDA numbers them, one worker each; repeat an index for several jobs per GPU ("1 1 2 2").
#   Each worker claims the next unclaimed job (an atomic mkdir per job: no job runs twice, an idle GPU takes the next),
#   runs it with CUDA_VISIBLE_DEVICES=<slot> and OMP_, MKL_, OPENBLAS_, NUMEXPR_NUM_THREADS=$THREADS (default: cores /
#   slots, at most 64: the OpenBLAS of the numpy / scipy wheels aborts above 128 threads), output in
#   LOGDIR/<name>.log. Prints one line per started / finished job; returns after all jobs (non-zero if any failed).
#   The claims of a previous pool in the same LOGDIR are cleared first (a rerun runs every job of the new JOBFILE).
gpu_pool() { # JOBFILE LOGDIR "SLOTS"
    local jobs=$1 logdir=$2 slots=($3)
    [ ${#slots[@]} -gt 0 ] || { echo "gpu_pool: no GPU slots given" >&2; return 1; }
    local claim=$logdir/.claimed
    rm -rf "$claim"; mkdir -p "$claim"
    local nproc_=$( (env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 8)
    local threads=${THREADS:-$(( nproc_ / ${#slots[@]} > 0 ? nproc_ / ${#slots[@]} : 1 ))}
    [ -z "${THREADS:-}" ] && [ $threads -gt 64 ] && threads=64
    local n=$(grep -c . "$jobs") k pids=()
    echo "== GPU pool: $n jobs on ${#slots[@]} slots (GPUs: ${slots[*]}; $threads CPU threads each); logs in $logdir"
    for k in "${!slots[@]}"; do
        (
            g=${slots[$k]}; i=0; fail=0
            while IFS= read -r line; do
                i=$((i + 1))
                [ -z "$line" ] && continue
                mkdir "$claim/$i" 2>/dev/null || continue # another worker has it
                name=${line%%|*}; cmd=${line#*|}
                echo "[gpu $g] start $name ($i/$n)"
                t0=$(date +%s)
                CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads \
                    bash -c "$cmd" > "$logdir/$name.log" 2>&1 < /dev/null # not the job file
                rc=$?
                [ $rc -ne 0 ] && fail=1
                echo "[gpu $g] done  $name ($(( $(date +%s) - t0 ))s$([ $rc -ne 0 ] && echo ", FAILED exit $rc: see $logdir/$name.log"))"
            done < "$jobs"
            exit $fail
        ) &
        pids+=($!)
    done
    local rc=0 pid
    for pid in "${pids[@]}"; do wait $pid || rc=1; done # only this pool's workers
    return $rc
}
