# Baselines for SORBET comparison

Four baselines are included for comparison with SORBET:

- **Augur**: Cell-type-aware Random Forest with weighted combination across cell types.
- **CITRUS**: Hierarchical clustering → graph-level features → logistic regression.
- **CytoCommunity**: Dense GNN with min-cut pooling (PyTorch Geometric).
- **Space-GM**: Subgraph GNN with cell type and biomarker expression features.

## Data format

Baselines expect the same graph data as SORBET:

- **Graph directory**: HDF5 files per graph with `vertices`, `edges`, `graph_label`, and `node_data/<data_key>/data` and `markers`.
- **Splits directory**: For each `repeat_*` subdir, a `data_split.json` with `[train, val, test]` graph ID lists.

## Running baselines

From the repo root:

1. **Preprocess cell types** (for Augur and Space-GM):

   ```bash
   python3 -m SORBET.baselines.preprocess data/CosMx/graphs -k log_normalize -f outputs/CosMx/baselines/cell_types.p
   ```

2. **Run each baseline** (see `scripts/run_baselines_*.py`):

   ```bash
   # CITRUS
   python3 scripts/run_baselines_citrus.py data/CosMx/graphs outputs/CosMx/learning outputs/CosMx/baselines --data_key log_normalize

   # CytoCommunity
   # A same-split runner is not currently implemented in this checkout.

   # Space-GM (needs cell_types.p)
   python3 scripts/run_baselines_spacegm.py data/CosMx/graphs outputs/CosMx/learning outputs/CosMx/baselines/cell_types.p outputs/CosMx/baselines --data_key log_normalize

   # Augur (needs cell_types.p)
   python3 scripts/run_baselines_augur.py data/CosMx/graphs outputs/CosMx/learning outputs/CosMx/baselines/cell_types.p outputs/CosMx/baselines --data_key log_normalize
   ```

3. **Run all and plot ROC comparison**:

   ```bash
   DATA_DIR=data/CosMx/graphs SPLITS_DIR=outputs/CosMx/learning BASELINES_DIR=outputs/CosMx/baselines ./scripts/run_baselines_cosmx.sh
   ```

4. **Combine results only** (after running baselines):

   ```bash
   python3 scripts/run_baselines_combine_plots.py outputs/CosMx/baselines --plot_file outputs/CosMx/baselines/roc_comparison.png
   ```

## Dependencies

- **All baselines** need graph data in HDF5 format; the code uses `h5py` (added to main `requirements.txt`).
- **Augur, CITRUS**: `numpy`, `scipy`, `scikit-learn`, `tqdm` (in main requirements).
- **Preprocess**: `anndata`, `scanpy[leiden]` (in main requirements).
- **CytoCommunity, Space-GM**: `torch_geometric`, `torch_scatter`. Install optionally:
  ```bash
  pip install -r requirements-baselines.txt
  ```
  (PyTorch is already in main requirements.)

If you only run Augur and CITRUS, you do not need to install `requirements-baselines.txt`.
