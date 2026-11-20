# SORBET: Spatial 'Omics Reasoning for Binary Label Tasks

SORBET classifies tissue samples, such as tumours from patients who did or did not respond to immunotherapy, directly from spatially resolved omics measurements (spatial proteomics or transcriptomics). Each sample is a graph of cells. SORBET scores small tissue patches with a graph model and combines them into one prediction per sample. It then explains that prediction: which cells and patches carry the signal, which cell niches differ between the labels, and which programs link a cell's own profile to its surrounding tissue.

![overview_figure](assets/Overview.png)

The code has two phases:

- **Learning:** sample classification from cell graphs (`SORBET/learning`).
- **Reasoning:** interpretation of the fitted model: attributions, inverse-distance-weighted scores (IDWS), niches and sparse CCA (`SORBET/reasoning`).

## Repository layout

| Path | Content |
|---|---|
| `SORBET/data_handling/` | `OmicsGraph`, the common graph format, and preprocessing |
| `SORBET/learning/` | Patch partitions, the SORBET models and the training loop |
| `SORBET/reasoning/` | Attributions, IDWS, niches, sparse CCA, gene-set enrichment and the statistical tests |
| `SORBET/baselines/` | Generic baselines (pseudobulk, multiple-instance learning, composition, ...) and the evaluation format |
| `external/` | Adapters for the published comparison methods (SPACE-GM, S3-CIMA, CytoCommunity, CellCnn, CITRUS, Augur). **Included with permanent data repository** |
| `scripts/` | The numbered pipeline (`0_*` preprocessing to `5_*` sparse CCA), drivers and smoke tests |
| `resources/` | Gene sets, marker categories and their sources (with checksums). **Included with permanent data repository** |

**Due to varying licenses, `external/` and `resources/` are not part of this GitHub repository (previously published code / datasets).** They will be included in the permanent repository upon publication of this work and are available upon request until then. Place both at the repository root: evaluation of the published comparison methods need `external/`, and the cell typing, gene-set and marker analyses need `resources/`.

## Installation

SORBET was developed in Python 3.10 and tested on Ubuntu 20.04 with CUDA 11.7. A GPU is recommended; most jobs need 2-6 GB of GPU memory.

### Docker (recommended)

The image holds the environment: Python 3.10, PyTorch 1.13.1 with CUDA 11.7, PyTorch Geometric 2.8.1, R for CITRUS and Augur, and a separate TensorFlow environment for CellCnn. The repository itself is mounted into the container.

```bash
# To run published comparisons, please include external/ in the root directory prior to build.
docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t sorbet .
docker run -it -d --gpus all --name sorbet \
    --mount "type=bind,src=$(pwd),dst=/spatial_omics_reimp" --workdir /spatial_omics_reimp sorbet /bin/bash
docker exec -it sorbet bash
```

The build takes about 30 minutes. Mount `data/` and `outputs/` from elsewhere with further `--mount` options if they live outside the repository. The image records its full environment (`/opt/sorbet/pip_freeze.txt`, `/opt/sorbet/r_packages.csv`).

### pip

```bash
pip install -r requirements.txt
pip install --no-index pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-1.13.1+cu117.html
pip install torch-geometric==2.8.1
export PYTHONPATH=$(pwd)
```

The PyG wheel index must match your torch and CUDA versions. The published comparison methods need the Docker image.

### Check the install

```bash
python3 scripts/smoke_test_preprocessing.py && python3 scripts/smoke_test_patch_models.py --quick && \
    python3 scripts/smoke_test_baselines.py && python3 scripts/smoke_test_reasoning.py
```

Each test runs on CPU on synthetic data in a few minutes. The same tests run on every push (`.github/workflows/smoke_tests.yml`).

See the [unit-test instructions](SORBET/test/README.md) to run the package unit suite.

## Usage

Scripts run from the repository root. For example, on the IMC cohort:

```bash
python3 scripts/0_preprocess_imc_nsclc.py                       # raw CSVs -> data/IMC/graphs/
python3 scripts/0_preprocess_imc_locations.py
python3 scripts/1_0_setup_model.py data/IMC/graphs/ outputs/IMC/learning/ --seed 0      # 10 x 5-fold patient splits
DATASET=imc GPUS="0 0 1 1" bash scripts/1_1_fit_sgc_model.sh   # the reference model on every split
python3 scripts/1_3_summarize_ablation.py --help                # tables of the runs
```

Every script describes its inputs, options and outputs (`python3 scripts/<script> --help`; the `.sh` drivers in their header comments). `scripts/presets.sh` holds the per-dataset paths and settings.

## Reproducing the paper

[`scripts/REPRODUCE.md`](scripts/REPRODUCE.md) lists every command, per dataset, with its compute cost in GPU-hours, and includes an index from each figure and table to the script that makes it.

## Data

| Cohort | Samples | Label | Source |
|---|---|---|---|
| IMC, non-small cell lung cancer | 29 patients | durable clinical benefit (DCB / NDB) | [2] |
| CosMx, melanoma | 47 patients | response to immunotherapy | This Paper |
| CODEX, colorectal cancer | 35 patients | CLR / DII (Schürch et al. 2020, Cell) | [1] |

[1] Schürch CM, Bhate SS, Barlow GL, *et al*. Coordinated Cellular Neighborhoods Orchestrate Antitumoral Immunity at the Colorectal Cancer Invasive Front. Cell. 2020 Sep 3;182(5):1341-1359.e19. https://doi.org/10.1016/j.cell.2020.07.005
[2] Lin Y-WE, Shnitzer T, Talmon R, *et al.* (2021) Graph of graphs analysis for multiplexed data with application to imaging mass cytometry. PLoS Comput Biol 17(3): e1008741. https://doi.org/10.1371/journal.pcbi.1008741



## Citation

> Shay Shimonov, Joseph M Cunningham, Ronen Talmon, Lilach Aizenbud, Shruti J Desai, David Rimm, Kurt Schalper, Harriet Kluger, Yuval Kluger. **SORBET: Automated cell-neighborhood analysis of spatial transcriptomics or proteomics for interpretable sample classification via GNN.** _bioRxiv_ 2024. doi: [10.1101/2023.12.30.573739](https://doi.org/10.1101/2023.12.30.573739)

```bibtex
@article{shimonov2024sorbet,
  title   = {SORBET: Automated cell-neighborhood analysis of spatial transcriptomics or proteomics for interpretable sample classification via GNN},
  author  = {Shimonov, Shay and Cunningham, Joseph M and Talmon, Ronen and Aizenbud, Lilach and Desai, Shruti J and Rimm, David and Schalper, Kurt and Kluger, Harriet and Kluger, Yuval},
  journal = {bioRxiv},
  year    = {2024},
  doi     = {10.1101/2023.12.30.573739}
}
```

## License

BSD 3-Clause (`LICENSE`). The published comparison methods fetched into `external/src/` keep their own licenses; SPACE-GM's repository has none, so do not redistribute the fetched copy.
