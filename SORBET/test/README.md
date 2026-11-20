# SORBET unit tests

From the repository root, with the project's Python dependencies installed, run

```sh
python -m unittest discover -s SORBET/test -t . -v
```

The directory structure mirrors the source package. For example, tests for
`SORBET/learning/hierarchy.py` live in `learning/test_hierarchy.py`. To run that
module alone, use `python -m unittest SORBET.test.learning.test_hierarchy -v`.

Tests use synthetic inputs and temporary files.
