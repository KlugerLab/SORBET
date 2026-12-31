# SORBET unit tests

From the repository root, with the project's Python dependencies installed, run

```sh
python3 -m unittest discover -s SORBET/test -t . -v
```

The directory structure mirrors the source package. For example, tests for `SORBET/learning/hierarchy.py` live in `learning/test_hierarchy.py`. Isolated may be run as follows:
```python3 -m unittest SORBET.test.learning.test_hierarchy -v```

Tests use synthetic inputs and temporary files. On a machine with more than
128 cores, set `OPENBLAS_NUM_THREADS` (and `OMP_NUM_THREADS`) to 6 or fewer
first. The OpenBLAS bundled with numpy and scipy aborts above 128 threads.
