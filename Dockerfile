# SORBET image: Python 3.10, torch 1.13.1 (CUDA 11.7 wheels) + PyG and R. The repository is bind-mounted at
# /spatial_omics_reimp when the container is started (docker run --mount); the image holds the environment only.
#
# Two targets (build from the repository root; .dockerignore keeps the context to requirements.txt, constraints.txt and
# external/):
#   core         everything SORBET itself needs (the package, scripts/ and the smoke tests). Needs only this repository:
#                  docker build --target core --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t sorbet .
#   comparators  (the default: the last stage) core plus the environment of the published comparison methods: the R
#                packages of CITRUS and Augur, HEIST's Python packages and a TensorFlow venv for CellCnn. Needs external/
#                at the repository root (distributed with the code-freeze archive, not with this repository) with the
#                published code fetched first (external/fetch_<method>.sh); the adapters themselves run from the
#                mounted repository:
#                  docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t sorbet .
# Package versions: the Python packages are fixed by constraints.txt (the exact versions of the environment the results were computed in) and,
# for CellCnn's venv, external/constraints_cellcnn.txt; the R packages by CRAN_REPO, a dated CRAN snapshot (default:
# the Posit Package Manager snapshot of the CRAN of the image the results were computed in), and the comparators build
# stops if the installed R packages differ from external/r_packages_expected.csv (that image's record).
# --build-arg CRAN_REPO=https://cloud.r-project.org builds against current CRAN, which that check will then refuse.
# BASE: pin a digest for an exactly reproducible build (docker image inspect python:3.10 --format '{{index .RepoDigests 0}}').
# Both targets end with the same steps (environment record, paths, user): keep the two blocks identical.
ARG BASE=python:3.10
# ------------------------------------------------------------------------------------------------------------------- env
# the layers both targets share
FROM ${BASE} AS env

RUN apt-get update && apt-get install -y --no-install-recommends \
        r-base r-base-dev libcurl4-openssl-dev libxml2-dev libssl-dev libuv1-dev pkg-config \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

SHELL ["/bin/bash", "-c"]
WORKDIR /spatial_omics_reimp

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt -c constraints.txt

# --- Torch Geometric. The wheel index must match torch / CUDA (torch-1.13.1+cu117) ---
RUN PYG=https://data.pyg.org/whl/torch-1.13.1+cu117.html \
    && pip install --no-cache-dir --no-index pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f $PYG -c constraints.txt \
    && pip install --no-cache-dir torch-geometric==2.8.1 -c constraints.txt

# ------------------------------------------------------------------------------------------------------------------ core
# SORBET's own environment; no file of external/ is read, so this target builds from a clone of the public repository
FROM env AS core
ARG USER_ID=1000
ARG GROUP_ID=1000

# The environment record of the image (pip freeze, R packages), for the reproducibility appendix
RUN mkdir -p /opt/sorbet && pip freeze > /opt/sorbet/pip_freeze.txt \
    && Rscript -e 'ip <- installed.packages()[, c("Package", "Version")]; write.csv(ip, "/opt/sorbet/r_packages.csv", row.names = FALSE)'

# Scripts run from the repository root with it on the path; numba (umap, pynndescent) and
# matplotlib need writable caches for the non-root user (site-packages belongs to root)
ENV PYTHONPATH=/spatial_omics_reimp \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib

RUN addgroup --gid $GROUP_ID user
RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user
USER user

# ----------------------------------------------------------------------------------------------------------- comparators
# --- External (literature) baselines; the runners' R packages, HEIST's Python packages and the CellCnn venv ---
FROM env AS comparators
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG CRAN_REPO=https://packagemanager.posit.co/cran/2026-11-08
COPY external/run_*.py external/install_*.R external/requirements_*.txt external/constraints_*.txt external/r_packages_expected.csv /opt/external/
COPY external/src /opt/external/src
RUN set -e; cd /opt/external; export CRAN_REPO=${CRAN_REPO}; \
    if [ -f run_citrus.py ]; then Rscript install_citrus.R /usr/local/lib/R/site-library; fi; \
    if [ -f run_augur.py ];  then Rscript install_augur.R  /usr/local/lib/R/site-library; fi; \
    if [ -f run_heist.py ];  then pip install --no-cache-dir -r requirements_heist.txt -c /spatial_omics_reimp/constraints.txt; fi; \
    if [ -f run_cellcnn.py ]; then \
        python -m venv --system-site-packages /opt/tf && \
        /opt/tf/bin/pip install --no-cache-dir tensorflow-cpu==2.15.1 flowio -c constraints_cellcnn.txt; \
        TF_SITE=$(/opt/tf/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') && \
        mkdir -p $TF_SITE/jax && \
        echo 'raise ImportError("jax is hidden in /opt/tf: the main environment jax needs ml_dtypes >= 0.5, TensorFlow 2.15 needs 0.3")' \
            > $TF_SITE/jax/__init__.py; \
    fi; \
    # the R packages must be those the results were computed with (external/r_packages_expected.csv, the record of that
    # image); compared as sorted Package-Version pairs, since the row order depends on the library paths and the locale
    if [ -f run_citrus.py ] && [ -f run_augur.py ]; then Rscript -e ' \
        key <- function(d) sort(paste(d[, "Package"], d[, "Version"])); \
        want <- key(read.csv("r_packages_expected.csv")); have <- key(installed.packages()); \
        miss <- setdiff(want, have); extra <- setdiff(have, want); \
        if (length(miss) + length(extra) > 0) { writeLines(c(paste("expected, not installed:", miss), paste("installed, not expected:", extra))); \
            stop("R packages differ from external/r_packages_expected.csv (CRAN_REPO snapshot or Bioconductor release changed?)") }; \
        cat(length(want), "R packages match external/r_packages_expected.csv\n")'; fi; \
    rm -rf /opt/external   # the copy only installs the methods' dependencies; the adapters run from the mounted repository

# The environment record of the image (pip freeze, R packages), for the reproducibility appendix
RUN mkdir -p /opt/sorbet && pip freeze > /opt/sorbet/pip_freeze.txt \
    && Rscript -e 'ip <- installed.packages()[, c("Package", "Version")]; write.csv(ip, "/opt/sorbet/r_packages.csv", row.names = FALSE)'

# Scripts run from the repository root with it on the path; numba (umap, pynndescent) and
# matplotlib need writable caches for the non-root user (site-packages belongs to root)
ENV PYTHONPATH=/spatial_omics_reimp \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib

RUN addgroup --gid $GROUP_ID user
RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user
USER user
