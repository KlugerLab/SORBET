#!/usr/bin/env bash
# 1) Run attention + SpaNorm experiments (multi-GPU).
# 2) For each experiment's perf dir, run two-stage graph readout and report mean/median/max + KNeighbors.
# Run with nohup so it continues after disconnect:
#   nohup bash scripts/run_experiments_then_two_stage.sh > experiments_then_two_stage.log 2>&1 &
# Monitor: tail -f experiments_then_two_stage.log

set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
OUT_DIR="${OUT_DIR:-outputs/cosmx_training}"
REPEAT="${REPEAT:-0}"
N_EVALS="${N_EVALS:-25}"
SPLITS="${SPLITS:-all}"

echo "=== 1. Running attention + SpaNorm experiments (multi-GPU, parallel with separate Ray temp dirs) ==="
LOG_DIR="${OUT_DIR}/experiment_logs"
mkdir -p "$LOG_DIR"
python scripts/run_attention_and_spanorm_experiments.py \
  --output_dir "$OUT_DIR" \
  --n_evals "$N_EVALS" \
  --splits "$SPLITS" \
  --repeat "$REPEAT" \
  --parallel &
PY_PID=$!
echo "Started parallel experiments (PID $PY_PID). Early failure check in 90s..."
sleep 90
echo ""
echo "=== Early failure check (after ~90s) ==="
FAILED_LOGS=()
for f in "$LOG_DIR"/*_gpu*.log; do
  [ -f "$f" ] || continue
  if grep -q -E "Failed to register|Unable to register|Traceback|Exception:|exit code [1-9]|IOError:.*raylet" "$f" 2>/dev/null; then
    FAILED_LOGS+=("$f")
  fi
done
if [ ${#FAILED_LOGS[@]} -gt 0 ]; then
  echo "Possible failure(s) detected in:"
  for f in "${FAILED_LOGS[@]}"; do echo "  $f"; done
  echo "Last 25 lines of each:"
  for f in "${FAILED_LOGS[@]}"; do
    echo "--- $f ---"
    tail -25 "$f"
    echo ""
  done
else
  echo "No failure patterns found in experiment logs yet."
  echo "Recent activity (last 3 lines per log):"
  for f in "$LOG_DIR"/*_gpu*.log; do
    [ -f "$f" ] || continue
    echo "--- $f ---"
    tail -3 "$f"
  done
fi
echo "Waiting for parallel experiments to finish (PID $PY_PID)..."
wait $PY_PID
echo ""
echo "=== 2. Two-stage readout (mean, median, max, KNeighbors) per experiment ==="
PERF_ROOT="${OUT_DIR}/repeat_${REPEAT}/perf"
for name in baseline attention_simple attention_mlp set2set spanorm spanorm_attention; do
  PERF_DIR="${PERF_ROOT}/${name}"
  if [ ! -d "$PERF_DIR" ]; then
    echo "Skip $name (no $PERF_DIR)"
    continue
  fi
  echo "--- $name ---"
  python scripts/two_stage_graph_readout.py --perf_dir "$PERF_DIR" --models knn
  echo ""
done

echo "Done. Check $PERF_ROOT/<name>/stage2_summary.json and logs above."
