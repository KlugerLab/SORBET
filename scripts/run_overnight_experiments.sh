#!/bin/bash
# Run overnight experiments (learned aggregators + SpaNorm variations).
# Uses run_overnight_experiments.py: all GPUs, retries, error handling.
# Run from repo root.
#
# Foreground (with tee):  PYTHONPATH=. scripts/run_overnight_experiments.sh
# Background with nohup: NOHUP=1 PYTHONPATH=. nohup scripts/run_overnight_experiments.sh &
# Then: tail -f logs/overnight_experiments.log

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
export PYTHONPATH="$ROOT"

N_EVALS="${N_EVALS:-25}"
SPLITS="${SPLITS:-all}"
LOG_FILE="${LOG_FILE:-logs/overnight_experiments.log}"
NOHUP="${NOHUP:-0}"

CMD=(python scripts/run_overnight_experiments.py --output_root outputs --n_evals "$N_EVALS" --splits "$SPLITS" --stage2_readout none)

if [ "$NOHUP" = "1" ]; then
  echo "Starting in background (nohup). Log: $LOG_FILE"
  echo "Monitor: tail -f $LOG_FILE"
  : > "$LOG_FILE"   # truncate so old errors don't appear
  nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 &
  PID=$!
  echo $PID > logs/overnight.pid
  echo "PID: $PID (saved to logs/overnight.pid)"
  exit 0
fi

echo "Overnight experiments: n_evals=$N_EVALS, splits=$SPLITS"
echo "Log: $LOG_FILE"
echo "Start: $(date -Iseconds 2>/dev/null || date)"

if ! "${CMD[@]}" 2>&1 | tee "$LOG_FILE"; then
  echo "Overnight run exited with error. See $LOG_FILE" 1>&2
  exit 1
fi
echo "Done: $(date -Iseconds 2>/dev/null || date)"
