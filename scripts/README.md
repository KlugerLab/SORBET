# Scripts
Scripts used to reproduce results from the main SORBET paper. Scripts are grouped by the order in which they should be run. By leading index:

**0. Preprocessing (CosMx raw data)** - Run before learning if starting from raw CosMx data:
- `0_preprocess_cosmx_to_sorbet.py` - Converts raw CosMx exprMat + metadata to SORBET format. Uses scanpy-style QC (filter low-quality cells by genes/counts/negative probes/area) and selects highly variable markers. Outputs `cell_profiles.csv`, `graph_edges.csv`, etc.
  ```bash
  python scripts/0_preprocess_cosmx_to_sorbet.py /path/to/CosMx --output_dir data/cosmx_processed
  python scripts/0_preprocess_cosmx_to_sorbet.py /path/to/CosMx --test_sample  # Test on one FOV
  ```

**Data Handling** - Convert to OmicsGraph, normalize, extract subgraphs (see `Tutorial_1_Data_Handling.ipynb`). Use `data/cosmx_processed/input_data/` as input_data_dirpath.

1. Scripts to train models
2. Scripts to train a combined model for downstream interpretability analyses
3. Scripts to run the IDW score analyses
4. Script to run the TCN analysis
5. Script to run the CCA analysis

**Fail-case analysis (CosMx baseline + improvements):**
- `run_baseline_export_perf.py` – Run baseline GCN for CosMx and write per-split perf JSONs. Use with `--graphs_dir`, `--output_dir`, `--subgraph_masks`, `--normalization_key`; optionally `--splits 0` and `--n_evals 8` for a quick run.
- `cosmx_baseline_params.json` – Default hyperparameters; `input_dims` can be inferred from data if omitted.
- After running, use `notebooks/explore_fail_cases_and_improvement_tests.ipynb` to identify failing test graphs and choose improvements. See `docs/FAIL_CASE_ANALYSIS_AND_IMPROVEMENT_TESTS.md`.

To run a script, move it to the root directory of this project.
