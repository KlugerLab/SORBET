#!/bin/bash
# The sCCA null (5_2_fit_sparse_cca_combined.py) on several GPUs: 5_2 --select_only (the fit and its fold stability:
# how many leading components are stable, the only ones that can be kept and so the only ones the null fits), the
# permutations in parts of PART (5_2 --null_range, into <R>/statistics/scca_null_parts/), then the full 5_2 run, which
# fits the data, reads the parts and computes any permutation still missing (a failed part is recomputed there). A part
# already computed with the same settings (5_2 null_settings: lambdax, components, null options, 5_1's statistics)
# ends at once, so rerunning this script redoes only what is missing or outdated.
#
# Usage (from the repository root, after 5_1):
#   R=outputs/CosMx/reasoning/ GPUS="0 1 2 3 4 5 6 7" bash scripts/5_2_null_parallel.sh 2>&1 | tee logs/scca_null.log
#   N_NULL  default 1000;  PART  permutations per job (default 25: ~2 h each at ~5 min per permutation)
#   ARGS    other 5_2 options, the same for the parts and the full run (e.g. "--null_groups types --cell_types X")
#   PY      default python3;  THREADS, LOGDIR (default logs/scca_null_<time>/)
#   GPUS    slots (gpu_pool.sh); repeat an index for two jobs per GPU if memory allows ("0 0 1 1")
set -u -o pipefail
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source $SCRIPTS/gpu_pool.sh
: ${R:?set R (the reasoning directory)}; : ${GPUS:?set GPUS}
N_NULL=${N_NULL:-1000}; PART=${PART:-25}; ARGS=${ARGS-}; PY=${PY:-python3}
LOGDIR=${LOGDIR:-$(dirname $SCRIPTS)/logs/scca_null_$(date +%Y%m%d_%H%M%S)}; mkdir -p $LOGDIR
CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY $SCRIPTS/5_2_fit_sparse_cca_combined.py $R $ARGS --select_only 2>&1 | tee $LOGDIR/select.log || exit 1
n_stable=$($PY -c "import json; print(json.load(open('$R/models/scca_stability.json'))['n_stable'])")
echo "== $n_stable leading stable components: the null fits them (--null_components in ARGS to change)"
JOBS=$LOGDIR/jobs.txt; : > $JOBS
if [ "$n_stable" -gt 0 ] || [[ " $ARGS " == *" --null_components "* ]]; then
    for ((s = 0; s < N_NULL; s += PART)); do # a part already computed with the same settings ends at once (5_2 checks it)
        e=$(( s + PART < N_NULL ? s + PART : N_NULL ))
        echo "scca_null_${s}_${e}|$PY $SCRIPTS/5_2_fit_sparse_cca_combined.py $R $ARGS --null_range $s $e" >> $JOBS
    done
fi
[ -s $JOBS ] && { gpu_pool $JOBS $LOGDIR "$GPUS" || echo "== some parts failed (see above); the full run computes them"; }
CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY $SCRIPTS/5_2_fit_sparse_cca_combined.py $R $ARGS --n_null $N_NULL 2>&1 | tee $LOGDIR/full.log
