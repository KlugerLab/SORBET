#!/usr/bin/env bash
# Monitor master experiment 89: process count, main log tail, split JSON count.
# Usage: ./scripts/monitor_master_experiment_89.sh   (from repo root)

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT}/outputs/master_experiment_89/experiment_logs"
MAIN_LOG="${LOG_DIR}/master_89_main.log"
NOHUP_LOG="${LOG_DIR}/nohup_master_89.log"

echo "=== Master experiment 89 monitor ==="
echo ""

echo "--- Processes ---"
n_master=$(pgrep -c -f "run_master_experiment_89.py" 2>/dev/null || echo 0)
n_baseline=$(pgrep -c -f "run_baseline_export_perf.py" 2>/dev/null || echo 0)
echo "  run_master_experiment_89.py: $n_master"
echo "  run_baseline_export_perf.py: $n_baseline"
if [ "$n_master" -eq 0 ] && [ "$n_baseline" -eq 0 ]; then
  echo "  (no experiment processes running)"
fi
echo ""

echo "--- Split results (split_*.json) ---"
n_splits=$(find "${ROOT}/outputs/master_experiment_89" -name "split_*.json" 2>/dev/null | wc -l)
echo "  Total split JSON files: $n_splits"
echo ""

echo "--- Main log (last 15 lines) ---"
if [ -f "$MAIN_LOG" ]; then
  tail -15 "$MAIN_LOG"
else
  echo "  (no main log yet)"
fi
echo ""

echo "--- Nohup log (last 10 lines) ---"
if [ -f "$NOHUP_LOG" ]; then
  tail -10 "$NOHUP_LOG"
else
  echo "  (no nohup log yet)"
fi
