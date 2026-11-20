import numpy as np

from SORBET.data_handling import OmicsGraph


def chain_graph(features, label, first_id=10, markers=("signal", "constant")):
    features = np.asarray(features)
    vertices = [first_id + 10 * i for i in range(len(features))]
    return OmicsGraph(vertices, list(zip(vertices, vertices[1:])), features, list(markers), [label])


def signal_graphs():
    """Two graphs per class, with unequal sizes and a constant second marker."""
    profiles = [([1, 2, 1], 0), ([7, 8, 9, 8, 7], 1), ([2, 3, 2, 1], 0), ([8, 9, 8, 9], 1)]
    return [
        chain_graph(np.column_stack((signal, np.full(len(signal), 4))), label, first_id=100 * i)
        for i, (signal, label) in enumerate(profiles, start=1)
    ]
