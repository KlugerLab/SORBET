"""Reading the embedding files of the interpretability pipeline (2_2: embeddings/cell_embeddings.npz, sg_embeddings.npz).
The subgraph-model loaders and the scanpy cell clustering that were here are in
archive/sorbet_legacy/reasoning_2026-11-05/reasoning_utils_gcn.py.
"""
import numpy as np

def load_model_precomputed_embedding(ofpath: str):
    """The main arrays of an embedding file of 2_2 (cell or patch file; every array: patch_embeddings.load_embeddings)

    Args:
        ofpath: the .npz file

    Returns:
        (embeddings, labels, subgraphs, vertices, predictions) for a cell file (it has vertices), (embeddings, labels,
        subgraphs, predictions) otherwise; predictions None when the file has none
    """
    npzf = np.load(ofpath, allow_pickle=True)
    predictions = npzf['predictions'] if 'predictions' in npzf.files else None
    if "vertices" in npzf.files:
        return npzf['embeddings'], npzf['labels'], npzf['subgraphs'], npzf['vertices'], predictions

    return npzf['embeddings'], npzf['labels'], npzf['subgraphs'], predictions
