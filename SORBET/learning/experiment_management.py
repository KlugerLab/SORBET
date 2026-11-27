"""Create and load split records of repeated cross-validation.

A split record is one directory per repeat of a cross-validation split,
named repeat_<r> by convention. It holds the split and the output
directories of the runs on that split:

    data_split.json  Per fold, the [train, val, test] lists of graph keys.
    perf/<run>/      Predictions of a run, one split_<fold>.json per fold
                     (see SORBET.baselines.evaluation.write_perf).
    models/<run>/    Fitted models of a run.
    plots/           Created empty.
    baselines/       Created empty.

A graph key is the string that identifies a graph in the dataset (see
SORBET.learning.data_loading). The functions of this module create the
four directories and write data_split.json. The run subdirectories are
written by the callers.

SORBET.reasoning.experiment_management defines a separate record, the
reasoning directory, for the interpretability outputs.
"""
import os
import json
from pathlib import Path
from uuid import uuid4
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class ExperimentRecord:
    """Hold the paths of a split record (see the module docstring).

    Args:
        data_split: Per fold, the (train, val, test) lists of graph keys.
            None until the split is written or loaded.
        data_split_file: Path of data_split.json.
        output_dir: Absolute path of the record's directory.
        baselines_dir: Path of baselines/.
        models_dir: Path of models/.
        perf_dir: Path of perf/.
        plots_dir: Path of plots/.
    """
    data_split: Optional[List[List[list]]]
    data_split_file: str
    output_dir: str
    baselines_dir: str
    models_dir: str
    perf_dir: str
    plots_dir: str

_split_fname = "data_split.json"
_baselines_dname = "baselines"
_models_dname = "models"
_perf_dname = "perf"
_plots_dname = "plots"

def create_data_split_record(split: List[Tuple[list, ...]], output_directory: str) -> Tuple[List[Tuple[list, ...]], ExperimentRecord]:
    """Write a split record.

    data_split.json is overwritten. The output directories are created when
    missing and kept, with their content, when present.

    Args:
        split: Per fold, the (train, val, test) lists of graph keys.
        output_directory: Directory of the record, created if needed.

    Returns:
        The split and its ExperimentRecord.
    """
    os.makedirs(output_directory, exist_ok=True)
    record = _get_directory_structure(output_directory)
    for dirpath in [record.baselines_dir, record.models_dir, record.perf_dir, record.plots_dir]:
        os.makedirs(dirpath, exist_ok=True)
    record.data_split = split
    with open(record.data_split_file, 'w+') as ofile:
        json.dump(split, ofile)
    return split, record

def load_data_split_record(directory: str) -> Tuple[List[List[list]], ExperimentRecord]:
    """Load a split record written by create_data_split_record.

    Args:
        directory: Directory of the record.

    Returns:
        The split and its ExperimentRecord. The split is read from JSON, so
        every fold is a list of lists.

    Raises:
        AssertionError: If the directory does not exist.
        FileNotFoundError: If the directory has no data_split.json.
    """
    record = _get_directory_structure(directory)
    with open(record.data_split_file, 'r') as ifile:
        split = json.load(ifile)
    record.data_split = split
    return split, record

def _get_directory_structure(dirpath: str) -> ExperimentRecord:
    """Return the ExperimentRecord of an existing record directory.

    Raises:
        AssertionError: If the directory does not exist.
    """
    dirpath = os.path.abspath(dirpath)
    assert os.path.exists(dirpath), f'{dirpath}: no such split record'
    return ExperimentRecord(
            data_split=None,
            data_split_file=os.path.join(dirpath, _split_fname),
            output_dir=dirpath,
            baselines_dir=os.path.join(dirpath, _baselines_dname),
            models_dir=os.path.join(dirpath, _models_dname),
            perf_dir=os.path.join(dirpath, _perf_dname),
            plots_dir=os.path.join(dirpath, _plots_dname))

def atomic_json(path, data) -> None:
    """Write data as JSON so that a reader never sees a partial file.

    The data are written to a temporary file in the same directory, which
    then replaces path in one step. An existing file keeps its permission
    bits.

    Args:
        path: Destination file. Its directory must exist.
        data: JSON-serializable object.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("x") as stream:
            if path.exists():
                os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
            json.dump(data, stream)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
