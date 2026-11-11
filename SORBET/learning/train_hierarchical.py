"""Training and prediction loop of the patch models (models/sorbet_sgc.py SGCSorbet, sorbet_kernel.py KernelSorbet,
sorbet_conv.py ConvSorbet) on whole graphs with dynamic partitions (dataset_hierarchical.py): each epoch draws a new
partition of every training graph from its bank (rng.integers, then a rng.permutation of the batch order); test
predictions average the graph probabilities over the first `test_draws` partitions of each test graph.

train_sgc.py has the same loop for the cached (fast) models, with the same draws, and the cross-fitted calibration /
epoch selection (fit_sgc_crossfit), which uses train_hierarchical_model's callback for its checkpoints.
The pretraining of the screens' hierarchical encoders is in archive/sorbet_legacy/.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .dataset_hierarchical import HierarchicalGraphs

def train_hierarchical_model(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs,
        train_ids: List[str], epochs: int = 200, learning_rate: float = 1e-2, batch_size: int = -1,
        rng: np.random.Generator = None, print_step: int = 0,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        callback: Optional[Callable[[int, Any], bool]] = None) -> Tuple[Any, List[float]]:
    """Trains a model with Adam (L2 regularization by the model's l2_penalty).

    Args:
        model_type, model_init_params: model class and its arguments
        graphs: dataset with the partition banks (its seed selects the banks)
        train_ids: training graph file names
        epochs, learning_rate: optimization
        batch_size: graphs per step (-1: all training graphs, one full-batch step per epoch)
        rng: generator of the partition draws
        print_step: print the mean loss every print_step epochs (0: never)
        device: device to train on
        callback: called as callback(epoch, model) after every epoch (model in eval mode); True stops the training

    Returns:
        The trained model (in eval mode) and the mean loss per epoch
    """
    rng = np.random.default_rng(0) if rng is None else rng
    model = model_type(**model_init_params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    batch_size = len(train_ids) if batch_size <= 0 else batch_size
    losses = list()
    for epoch in range(epochs):
        model.train()
        indices = rng.integers(graphs.bank_size, size=len(train_ids)) # one random bank entry per graph
        order = rng.permutation(len(train_ids))
        epoch_losses = list()
        for start in range(0, len(train_ids), batch_size):
            sel = order[start:start + batch_size]
            data = graphs.batch([train_ids[i] for i in sel], [int(indices[i]) for i in sel], device)
            out = model.forward_full(data.x, data.edge_index, data.batch, **data.hierarchy_kwargs())
            loss = model.loss(out, data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        losses.append(float(np.mean(epoch_losses)))
        if print_step and (epoch + 1) % print_step == 0:
            print(f'Epoch {epoch + 1}: loss {losses[-1]:.4f}')
        if callback is not None:
            model.eval()
            if callback(epoch + 1, model): break
    return model.eval(), losses

def predict_hierarchical(model, graphs: HierarchicalGraphs, test_ids: List[str], test_draws: int = 20, batch_size: int = -1,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    """Graph and patch predictions on the first test_draws partitions of each test graph.

    Returns:
        graph ids (file names), graph labels, graph probabilities (mean over draws), and per patch: ids
        (graph file name, d<draw>p<patch>), labels (of the graph), probabilities and readout weights
    """
    batch_size = len(test_ids) if batch_size <= 0 else batch_size
    graph_probs = {gf: list() for gf in test_ids}
    labels = {gf: graphs.label(gf) for gf in test_ids}
    sub_ids, sub_labs, sub_probs, sub_att = list(), list(), list(), list()
    model.eval()
    with torch.no_grad():
        for draw in range(test_draws):
            for start in range(0, len(test_ids), batch_size):
                ids = test_ids[start:start + batch_size]
                assert draw < graphs.bank_size, f'draw {draw} from a bank of {graphs.bank_size} partitions'
                data = graphs.batch(ids, [draw] * len(ids), device)
                out = model.forward_full(data.x, data.edge_index, data.batch, **data.hierarchy_kwargs())
                gp = model.graph_probabilities(out).cpu().numpy()
                pp = torch.sigmoid(out["instance"]).cpu().numpy()
                pg, att = out["patch_graph"].cpu().numpy(), out["attention"].cpu().numpy()
                for k, gf in enumerate(ids):
                    graph_probs[gf].append(float(gp[k]))
                    idx = np.where(pg == k)[0]
                    sub_ids.extend((gf, f'd{draw}p{j}') for j in range(len(idx)))
                    sub_labs.extend([labels[gf]] * len(idx))
                    sub_probs.extend(pp[idx].tolist()); sub_att.extend(att[idx].tolist())
    return (list(test_ids), [labels[gf] for gf in test_ids], [float(np.mean(graph_probs[gf])) for gf in test_ids],
            sub_ids, sub_labs, sub_probs, sub_att)
