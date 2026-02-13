#!/usr/bin/env bash
# Run the full CosMx pipeline from raw data exactly as intended:
# 1. Raw preprocessing (with MNN via scvi)
# 2. Subgraph extraction
# 3. Setup folds
# 4. Baseline training (all splits, normalization_key=mnn, 25 evals per split)
#
# Prerequisites: pip install scvi-tools
# Raw data: /banach1/joe/SORBET_raw/data/CosMx/
# Run from repo root: bash scripts/run_full_pipeline_from_raw.sh

set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"

RAW_DIR="/banach1/joe/SORBET_raw/data/CosMx/raw_data/8 Metadata"
PROC_DIR="/banach1/joe/SORBET_raw/data/CosMx/processed_data"
GRAPHS_DIR="$(pwd)/data/CosMx/graphs"
OUT_DIR="$(pwd)/outputs/cosmx_training"
MASKS="$(pwd)/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p"

echo "=== 1. Raw -> graphs (with MNN) ==="
python scripts/0_preprocess_cosmx_raw_to_graphs.py \
  --raw_data_dir "$RAW_DIR" \
  --processed_data_dir "$PROC_DIR" \
  --output_data_dir "$GRAPHS_DIR"

echo "=== 2. Subgraph extraction ==="
python scripts/0_1_preprocess_subgraph_extraction.py --skip_imc --skip_codex

echo "=== 3 & 4. Setup folds + baseline (all splits, mnn, 25 evals) ==="
python scripts/run_baseline_export_perf.py \
  --graphs_dir "$GRAPHS_DIR" \
  --output_dir "$OUT_DIR" \
  --subgraph_masks "$MASKS" \
  --normalization_key mnn \
  --n_evals 25 \
  --splits all

echo "Done. Perf JSONs: $OUT_DIR/repeat_0/perf/base_run/"
echo "Run fail-case analysis: PYTHONPATH=. python scripts/run_fail_case_analysis.py --perf_dir $OUT_DIR/repeat_0/perf/base_run --graphs_dir $GRAPHS_DIR"
