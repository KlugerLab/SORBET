#!/bin/bash
# Run full SORBET training pipeline on CosMx data.
# Prereqs: torch, torch-geometric, SORBET deps (use Docker or pip install -r requirements.txt)
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.

INPUT=data/cosmx_processed/input_data
BASE=data/cosmx_processed
GRAPHS=$BASE/graphs_py/znormalized
MASKS=$BASE/subgraph_masks/microenvironment.p
SPLITS=$BASE/folds
PARAMS=scripts/parameters.json
OUT=outputs/cosmx_training

# 1. Data handling: convert -> normalize -> subgraphs
echo "=== Step 1: Data handling ==="
python scripts/run_data_handling.py "$INPUT" --output_base "$BASE"

# 2. Setup k-fold splits
echo "=== Step 2: Setup folds ==="
python scripts/1_0_setup_model.py "$GRAPHS" "$SPLITS" --n_folds 5 --n_repeats 2

# 3. Fit model (first repeat, first fold)
echo "=== Step 3: Fit model ==="
python scripts/1_1_fit_model.py "$SPLITS/repeat_0" "$PARAMS" "$GRAPHS" "$MASKS" "z-normalize" "$OUT" -i 0 -n 5
