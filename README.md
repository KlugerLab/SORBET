# SORBET: Automated cell-neighborhood analysis of spatial transcriptomics or proteomics for interpretable sample classification

SORBET classifies tissue samples, such as tumors from patients who did or did not respond to immunotherapy, directly from spatially resolved omics measurements (spatial proteomics or transcriptomics). Each sample is a graph of cells. SORBET scores small tissue subgraphs (patches in the code) with a graph model and combines them into one prediction per sample. It then explains that prediction: which cells and subgraphs carry the signal, which cell niches differ between the labels, and which programs link a cell's own profile to its surrounding tissue.

![overview_figure](assets/Overview.png)

The code has two phases:

- **Learning:** sample classification from cell graphs (`SORBET/learning`).
- **Reasoning:** interpretation of the fitted model: attributions, Cell Phenotypes Similarity (CPS; IDWS in the code), typed cell niches (TCN) and sparse CCA (`SORBET/reasoning`).

## Repository layout

| Path | Content |
|---|---|
| `SORBET/data_handling/` | `OmicsGraph`, the common graph format, and preprocessing |
| `SORBET/learning/` | Subgraph (patch) partitions, the SORBET models and the training loop |
| `SORBET/reasoning/` | Attributions, CPS (IDWS), TCN niches, sparse CCA, gene-set enrichment and the statistical tests |
| `SORBET/baselines/` | Generic baselines (pseudobulk, multiple-instance learning, composition, ...) and the evaluation format |
| `scripts/` | The numbered pipeline (`0_*` preprocessing to `5_*` sparse CCA), drivers, smoke tests and the figure helpers (`scripts/figures/`) |
| `external/` | Adapters for the eight published comparison methods (SPACE-GM, CytoCommunity, S3-CIMA, NePSTA, HEIST, CellCnn, CITRUS, Augur) and their diagnostics |
| `resources/` | Gene sets, marker categories and their sources (with checksums) |

**`external/` and `resources/` are not part of this GitHub repository, because of the licenses of the published code and data they hold.** Both are distributed with the code archive, which will be released with the code freeze upon publication. Place both at the repository root. The published comparison methods need `external/`, and the cell typing, gene-set and marker analyses need `resources/`.

## Installation

SORBET was developed in Python 3.10 and tested on Ubuntu 20.04 with CUDA 11.7. A GPU is recommended; most jobs need 2-6 GB of GPU memory.

### Docker (recommended)

The image holds the environment and the repository itself is mounted into the container. The `Dockerfile` has two targets:

- `core`: Python 3.10, PyTorch 1.13.1 with CUDA 11.7, PyTorch Geometric 2.8.1 and R. It is everything SORBET needs and it builds from this repository alone.
- `comparators` (the default): `core` plus the environment of the published comparison methods (the R packages of CITRUS and Augur, HEIST's additional Python packages, and a separate TensorFlow environment for CellCnn). It needs `external/` at the repository root, with the published code fetched (`external/fetch_<method>.sh`), before the build.

```bash
# SORBET only (builds from a clone of this repository)
docker build --target core --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t sorbet .
# or, with the published comparison methods (the default target; needs external/):
# docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t sorbet .
docker run -it -d --gpus all --name sorbet \
    --mount "type=bind,src=$(pwd),dst=/spatial_omics_reimp" --workdir /spatial_omics_reimp sorbet /bin/bash
docker exec -it sorbet bash
```

The `core` target takes about 5-10 minutes to build. The `comparators` target takes about 40 minutes, most of it spent installing the R packages and the CellCnn environment. Both times depend on the network and the machine.

The two images of the paper are also deposited with the data, as `docker save` archives. Load one instead of building it, then start the container as above:

```bash
docker load -i docker_images/sorbet_0.9.0_comparators.tar.gz   # or sorbet_0.9.0_core.tar.gz
docker image inspect --format '{{.Id}}' sorbet                  # the image ID listed in Supplementary Table 73 (and the deposit's image_digests.txt)
```

Mount `data/` and `outputs/` from elsewhere with further `--mount` options if they live outside the repository. The image records its full environment (`/opt/sorbet/pip_freeze.txt`, `/opt/sorbet/r_packages.csv`). Package versions are fixed: the Python packages by `constraints.txt`, the exact versions of the environment the paper's results were computed in, and the R packages of the `comparators` target by a dated CRAN snapshot (`CRAN_REPO`, default Posit Package Manager 2026-11-08).

### pip

```bash
pip install -r requirements.txt -c constraints.txt
pip install --no-index pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-1.13.1+cu117.html -c constraints.txt
pip install torch-geometric==2.8.1 -c constraints.txt
export PYTHONPATH=$(pwd)
```

The PyG wheel index must match your torch and CUDA versions. `-c constraints.txt` installs the exact versions of the paper's environment; leave it out to let pip resolve newer releases of the unpinned dependencies. The published comparison methods need the Docker image (the `comparators` target).

### Check the install

```bash
python3 scripts/smoke_test_preprocessing.py && python3 scripts/smoke_test_patch_models.py --quick && \
    python3 scripts/smoke_test_baselines.py && python3 scripts/smoke_test_reasoning.py
```

Each test runs on CPU on synthetic data in a few minutes. The same tests run on every push (`.github/workflows/smoke_tests.yml`).

The package unit tests are described under [Testing](#testing).

## Usage

Scripts run from the repository root. For example, on the IMC cohort:

```bash
python3 scripts/0_preprocess_imc_nsclc.py                       # raw CSVs -> data/IMC/graphs/
python3 scripts/0_preprocess_imc_locations.py
python3 scripts/1_0_setup_model.py data/IMC/graphs/ outputs/IMC/learning/ --seed 0      # 10 x 5-fold patient splits
DATASET=imc ROWS="ref" GPUS="0 0 1 1" bash scripts/1_3_ablation_study.sh   # the reference model on every split (runs abl_imc_ref_*, which the report scripts read)
python3 scripts/1_6_report_performance.py --help                # performance tables and curves of the runs
```

Every script describes its inputs, options and outputs (`python3 scripts/<script> --help`; the `.sh` drivers in their header comments). `scripts/presets.sh` holds the per-dataset paths and settings.

## Reproducing the paper

[`scripts/REPRODUCE.md`](scripts/REPRODUCE.md) is a step-by-step guide to reproducing every result in the manuscript, with its compute cost.

## Testing

The unit tests cover the `SORBET` package on synthetic inputs and temporary files. They also run on every push and pull request (`.github/workflows/smoke_tests.yml`). Run them from the repository root:

```bash
python3 -m unittest discover -s SORBET/test -t . -v
```

On a machine with more than 128 cores, cap the BLAS threads first. The OpenBLAS bundled with numpy and scipy aborts above 128 threads (`scripts/REPRODUCE.md`, Setup).

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
```

The test directory mirrors the package: the tests of `SORBET/learning/hierarchy.py` are in `SORBET/test/learning/test_hierarchy.py`. To run one module:

```bash
python3 -m unittest SORBET.test.learning.test_hierarchy -v
```

## Data

| Cohort | Patients | Labels (1 / 0) | Source |
|---|---|---|---|
| CosMx, metastatic melanoma | 47 | Responder (PR / CR) / Non-responder (SD / PD), best response to immunotherapy (RECIST 1.1) | This paper; cohort described in [1, 2] |
| IMC, non-small cell lung cancer | 29 | durable clinical benefit (DCB) / no durable benefit (NDB) | [3] |
| CODEX, colorectal cancer | 35 | Crohn's-like reaction (CLR) / diffuse inflammatory infiltration (DII) | [4] |

The melanoma dataset, with its de-identified clinical metadata, and the NSCLC dataset are in the data deposit (`data_<cohort>.tar.gz`; checksums in its `README.md`), available to reviewers during review and on Zenodo with a DOI upon publication. The CRC cell table is `CRC_clusters_neighborhoods_markers.csv` of the Mendeley Data deposit of Schürch et al. (doi:10.17632/mpjzbtfgfr.1). Cell-type labels for every cell are in Supplementary Data 4.

[1] Kluger HM, Zito CR, Turcu G, *et al.* PD-L1 Studies Across Tumor Types, Its Differential Expression and Predictive Value in Patients Treated with Immune Checkpoint Inhibitors. Clin Cancer Res. 2017;23(15):4270-4279. https://doi.org/10.1158/1078-0432.CCR-16-3146

[2] Wong PF, Wei W, Smithy JW, *et al.* Multiplex Quantitative Analysis of Tumor-Infiltrating Lymphocytes and Immunotherapy Outcome in Metastatic Melanoma. Clin Cancer Res. 2019;25(8):2442-2449. https://doi.org/10.1158/1078-0432.CCR-18-2652

[3] Lin Y-WE, Shnitzer T, Talmon R, *et al.* Graph of graphs analysis for multiplexed data with application to imaging mass cytometry. PLoS Comput Biol. 2021;17(3):e1008741. https://doi.org/10.1371/journal.pcbi.1008741

[4] Schürch CM, Bhate SS, Barlow GL, *et al.* Coordinated Cellular Neighborhoods Orchestrate Antitumoral Immunity at the Colorectal Cancer Invasive Front. Cell. 2020;182(5):1341-1359.e19. https://doi.org/10.1016/j.cell.2020.07.005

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
