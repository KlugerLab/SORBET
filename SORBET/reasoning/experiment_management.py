"""Define the directory layout for analyses of a combined model.

The reasoning directory holds the checkpoint in models/, the cell and
patch representations from SORBET.reasoning.patch_embeddings in
embeddings/, and analysis outputs in statistics/ and plots/. The
record helpers take the reasoning directory as their only argument.
Cross-validation split records are managed by
SORBET.learning.experiment_management.

Stored file and attribute names say "subgraph" (sg_embeddings.npz,
subgraph_embedding_file) where the prose says patch.
"""
import os
from dataclasses import dataclass

@dataclass
class LearningRecord:
    """Paths of a reasoning directory (see the module docstring).

    Attributes:
        model_dir: Directory models/.
        statistics_dir: Directory statistics/.
        embeddings_dir: Directory embeddings/.
        plots_dir: Directory plots/.
        cell_embedding_file: Path of embeddings/cell_embeddings.npz.
        subgraph_embedding_file: Path of the patch embedding file,
            embeddings/sg_embeddings.npz.
    """
    model_dir: str
    statistics_dir: str
    embeddings_dir: str
    plots_dir: str
    cell_embedding_file: str
    subgraph_embedding_file: str

_model_dname = "models"
_statistics_dname = "statistics"
_embeddings_dname = "embeddings"
_plots_dname = "plots"
_cell_embeddings_fname = "cell_embeddings.npz"
_sg_embeddings_fname = "sg_embeddings.npz"

def create_data_split_record(output_directory: str) -> LearningRecord:
    """Create a reasoning directory and its subdirectories.

    Existing directories are kept.

    Args:
        output_directory: The reasoning directory.

    Returns:
        The LearningRecord of the directory.
    """
    os.makedirs(output_directory, exist_ok=True)
    record = _get_directory_structure(output_directory)
    for dirpath in [record.model_dir, record.statistics_dir, record.embeddings_dir, record.plots_dir]:
        os.makedirs(dirpath, exist_ok=True)
    return record

def load_data_split_record(input_directory: str) -> LearningRecord:
    """Return the LearningRecord of an existing reasoning directory.

    Args:
        input_directory: The reasoning directory, as created by
            create_data_split_record.

    Raises:
        AssertionError: If the directory does not exist.
    """
    return _get_directory_structure(input_directory)

def _get_directory_structure(dirpath: str) -> LearningRecord:
    """Return the LearningRecord of a reasoning directory, which must exist."""
    dirpath = os.path.abspath(dirpath)
    assert os.path.exists(dirpath), f'{dirpath}: no such reasoning directory'
    
    model_dirpath = os.path.join(dirpath, _model_dname)
    statistics_dirpath = os.path.join(dirpath, _statistics_dname)
    embeddings_dirpath = os.path.join(dirpath, _embeddings_dname)
    plots_dirpath = os.path.join(dirpath, _plots_dname)
    cell_embedding_fpath = os.path.join(embeddings_dirpath, _cell_embeddings_fname)
    sg_embedding_fpath = os.path.join(embeddings_dirpath, _sg_embeddings_fname)

    return LearningRecord(
            model_dir = model_dirpath,
            statistics_dir = statistics_dirpath,
            embeddings_dir = embeddings_dirpath,
            plots_dir = plots_dirpath,
            cell_embedding_file = cell_embedding_fpath,
            subgraph_embedding_file = sg_embedding_fpath
            )
