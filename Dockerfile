# SORBET image: Python 3.10, torch 1.13.1 (CUDA 11.7 wheels) + PyG, R (CITRUS, Augur, SeuratObject), and a TensorFlow venv for CellCnn.
# The repository is bind-mounted at /spatial_omics_reimp (build_sorbet_docker.sh); the image holds the environment only.
# Build (from the repository root; .dockerignore keeps the context to requirements.txt and external/):
#   docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t joe:SORBET .
# Optional: --build-arg CRAN_REPO=<date-pinned CRAN snapshot> to fix the R package versions (default: current CRAN).
# BASE: pin a digest for an exactly reproducible build (docker image inspect python:3.10 --format '{{index .RepoDigests 0}}').
ARG BASE=python:3.10
FROM ${BASE}
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG CRAN_REPO=https://cloud.r-project.org

RUN apt-get update && apt-get install -y --no-install-recommends \
        r-base r-base-dev libcurl4-openssl-dev libxml2-dev libssl-dev libuv1-dev pkg-config \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

SHELL ["/bin/bash", "-c"]
WORKDIR /spatial_omics_reimp

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# --- Torch Geometric. The wheel index must match torch / CUDA (torch-1.13.1+cu117) ---
RUN PYG=https://data.pyg.org/whl/torch-1.13.1+cu117.html \
    && pip install --no-cache-dir --no-index pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f $PYG \
    && pip install --no-cache-dir torch-geometric==2.8.1

# --- SeuratObject for scripts/0_export_xenium_fibrosis.R (reads the GSE250346 Seurat RDS; Matrix ships with r-base).
# SeuratObject defines the Seurat classes and LayerData, which is all the export needs; full Seurat is not required ---
RUN Rscript -e 'options(repos = c(CRAN = Sys.getenv("CRAN_REPO"))); install.packages("SeuratObject", lib = "/usr/local/lib/R/site-library"); \
        if (!requireNamespace("SeuratObject", quietly = TRUE)) stop("SeuratObject failed to install")'

# --- External (literature) baselines (external/README.md); the runners' R packages, HEIST's Python packages and the CellCnn venv ---
COPY external/run_*.py external/install_*.R external/requirements_*.txt /opt/external/
COPY external/src /opt/external/src
RUN set -e; cd /opt/external; export CRAN_REPO=${CRAN_REPO}; \
    if [ -f run_citrus.py ]; then Rscript install_citrus.R /usr/local/lib/R/site-library; fi; \
    if [ -f run_augur.py ];  then Rscript install_augur.R  /usr/local/lib/R/site-library; fi; \
    if [ -f run_heist.py ];  then pip install --no-cache-dir -r requirements_heist.txt; fi; \
    if [ -f run_cellcnn.py ]; then \
        python -m venv --system-site-packages /opt/tf && \
        /opt/tf/bin/pip install --no-cache-dir tensorflow-cpu==2.15.1 flowio; \
        TF_SITE=$(/opt/tf/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') && \
        mkdir -p $TF_SITE/jax && \
        echo 'raise ImportError("jax is hidden in /opt/tf: the main environment jax needs ml_dtypes >= 0.5, TensorFlow 2.15 needs 0.3")' \
            > $TF_SITE/jax/__init__.py; \
    fi; \
    rm -rf /opt/external

# The environment record of the image (pip freeze, R packages), for the reproducibility appendix
RUN mkdir -p /opt/sorbet && pip freeze > /opt/sorbet/pip_freeze.txt \
    && Rscript -e 'ip <- installed.packages()[, c("Package", "Version")]; write.csv(ip, "/opt/sorbet/r_packages.csv", row.names = FALSE)'

# Scripts run from the repository root with it on the path (scripts/REPRODUCE.md); numba (umap, pynndescent) and
# matplotlib need writable caches for the non-root user (site-packages belongs to root)
ENV PYTHONPATH=/spatial_omics_reimp \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib

RUN addgroup --gid $GROUP_ID user
RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user
USER user
