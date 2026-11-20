"""Read precomputed cell and patch embedding files."""
import numpy as np

def load_model_precomputed_embedding(ofpath: str):
    """Load the main arrays from a cell or patch embedding file.

    Use patch_embeddings.load_embeddings to read every stored array. The
    stored key subgraphs holds the cell or patch names.

    Args:
        ofpath: Path of the .npz file.

    Returns:
        (embeddings, labels, subgraphs, vertices, predictions) for a
        cell file, which is recognized by its vertices array, and
        (embeddings, labels, subgraphs, predictions) otherwise.
        predictions is None when the file has none.
    """
    npzf = np.load(ofpath, allow_pickle=True)
    predictions = npzf['predictions'] if 'predictions' in npzf.files else None
    if "vertices" in npzf.files:
        return npzf['embeddings'], npzf['labels'], npzf['subgraphs'], npzf['vertices'], predictions

    return npzf['embeddings'], npzf['labels'], npzf['subgraphs'], predictions
