"""Split records: one directory per repeat of a cross-validation split (repeat_<r>/), holding the split
(data_split.json: per fold [train, val, test] graph ids) and the output directories of the runs on it: perf/<run>/
(split_<fold>.json predictions; read by every summary), models/<run>/, plots/ and baselines/ (created empty; unused by
the current scripts). SORBET.reasoning has its own record (a reasoning directory) of the
interpretability outputs.
"""
import os
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class ExperimentRecord:
    """The file structure of a split record (see module docstring); data_split: per fold (train, val, test) id lists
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

def create_data_split_record(split: List[Tuple[list]], output_directory: str) -> Tuple[List[Tuple[list]], ExperimentRecord]:
    """Writes a split record: the split (data_split.json, overwritten) and its output directories (kept if present)

    Args:
        split: per fold (train, val, test) graph ids
        output_directory: the record's directory (created if needed)

    Returns:
        The split and its ExperimentRecord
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
    """A split record written by create_data_split_record

    Args:
        directory: the record's directory

    Returns:
        The split and its ExperimentRecord
    """
    record = _get_directory_structure(directory)
    with open(record.data_split_file, 'r') as ifile:
        split = json.load(ifile)
    record.data_split = split
    return split, record

def _get_directory_structure(dirpath: str) -> ExperimentRecord:
    """The ExperimentRecord of a record directory (which must exist)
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
