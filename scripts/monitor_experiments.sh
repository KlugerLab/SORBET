#!/usr/bin/env bash
# Monitor master experiment 89 + SCVI: processes, GPU, CPU, split count, log tails.
# Usage: ./scripts/monitor_experiments.sh   (from repo root)
#        watch -n 30 ./scripts/monitor_experiments.sh   # refresh every 30s

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT}/outputs/master_experiment_89/experiment_logs"
MAIN_LOG="${LOG_DIR}/master_89_main.log"
NOHUP_MASTER="${LOG_DIR}/nohup_master_89.log"
SCVI_LOG="${ROOT}/outputs/scvi_embedding_experiment.log"

echo "=== Experiments monitor ($(date)) ==="
echo ""

echo "--- Processes ---"
n_master=$(pgrep -c -f "run_master_experiment_89.py" 2>/dev/null) || n_master=0
n_baseline=$(pgrep -c -f "run_baseline_export_perf.py" 2>/dev/null) || n_baseline=0
n_scvi=$(pgrep -c -f "run_scvi_embedding_experiment.py" 2>/dev/null) || n_scvi=0
n_compute_scvi=$(pgrep -c -f "compute_scvi_embeddings.py" 2>/dev/null) || n_compute_scvi=0
echo "  run_master_experiment_89.py: $n_master"
echo "  run_baseline_export_perf.py: $n_baseline"
echo "  run_scvi_embedding_experiment.py: $n_scvi"
echo "  compute_scvi_embeddings.py: $n_compute_scvi"
echo ""

echo "--- GPU utilization ---"
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -12 || echo "  nvidia-smi failed"
else
  echo "  nvidia-smi not available"
fi
echo ""

echo "--- CPU (experiment-related) ---"
n_py=$(pgrep -c -f "run_master_experiment_89|run_baseline_export_perf|run_scvi_embedding|compute_scvi_embeddings" 2>/dev/null) || n_py=0
echo "  Experiment Python/bash processes: $n_py"
echo ""

echo "--- Master: split_*.json count ---"
n_splits=$(find "${ROOT}/outputs/master_experiment_89" -name "split_*.json" 2>/dev/null | wc -l)
echo "  Total: $n_splits"
echo ""

echo "--- SCVI: embeddings .npz count ---"
n_npz=$(find "${ROOT}/data/CosMx/scvi_embeddings" -name "*.npz" 2>/dev/null | wc -l)
echo "  data/CosMx/scvi_embeddings/*.npz: $n_npz"
echo ""

echo "--- Master nohup log (last 12 lines) ---"
if [ -f "$NOHUP_MASTER" ]; then
  tail -12 "$NOHUP_MASTER"
else
  echo "  (no log yet)"
fi
echo ""

echo "--- SCVI log (last 15 lines) ---"
if [ -f "$SCVI_LOG" ]; then
  tail -15 "$SCVI_LOG"
else
  echo "  (no log yet)"
fi
echo ""

echo "--- Done ---"
echo ""
echo "To rerun: Master: nohup python scripts/run_master_experiment_89.py --n_gpus 8 >> outputs/master_experiment_89/experiment_logs/nohup_master_89.log 2>&1 &"
echo "          SCVI:   export SORBET_COSMX_RAW_DIR='/path/to/raw_data/8 Metadata' SORBET_COSMX_PROCESSED_DIR='/path/to/processed_data'; nohup python scripts/run_scvi_embedding_experiment.py >> outputs/scvi_embedding_experiment.log 2>&1 &"
