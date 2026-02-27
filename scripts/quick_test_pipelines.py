#!/usr/bin/env python3
"""
Quick test that SCVI and master pipelines run without error.
- SCVI: 1 repeat, 1 split, fixed + HPO (n_evals=2). Needs CosMx raw data (or skip_compute) and produces graphs_scvi.
- Master: --test (first 2 tasks only).
Both use 8 GPUs. Run from repo root: PYTHONPATH=. python scripts/quick_test_pipelines.py

Requires: SORBET/learning/train.py (train_model, _training_hyperparamters_types). If train.py is empty, restore it from backup.
"""
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    env = {**os.environ, "PYTHONPATH": ROOT}
    scvi_script = os.path.join(ROOT, "scripts", "run_scvi_embedding_experiment.py")
    master_script = os.path.join(ROOT, "scripts", "run_master_experiment_89.py")

    n_gpus = 8
    print("=== Quick test: SCVI (1 repeat, 1 split, fixed+HPO) ===")
    r = subprocess.run(
        [sys.executable, scvi_script,
         "--n_repeats", "1", "--splits", "0", "--n_gpus", str(n_gpus),
         "--run_hpo", "--n_evals", "2"],
        cwd=ROOT, env=env)
    if r.returncode != 0:
        print("SCVI quick test FAILED.")
        sys.exit(1)
    print("SCVI quick test OK.\n")

    print("=== Quick test: Master (2 tasks) ===")
    r = subprocess.run(
        [sys.executable, master_script, "--n_gpus", str(n_gpus), "--test"],
        cwd=ROOT, env=env)
    if r.returncode != 0:
        print("Master quick test FAILED.")
        sys.exit(1)
    print("Master quick test OK.")
    print("\nBoth pipelines passed. You can run: python scripts/run_scvi_then_master.py")


if __name__ == "__main__":
    main()
