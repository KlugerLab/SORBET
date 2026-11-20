"""Train and predict with patch models on whole graphs.

The loop serves the patch models that compute their cell embedding on every
batch (SGCSorbet, KernelSorbet, ConvSorbet and SGCProjSorbet in
SORBET.learning.models) on a HierarchicalGraphs dataset. Each epoch uses
one random draw of every training graph from its bank (rng.integers, then
an rng.permutation of the batch order). Test predictions average the graph
probabilities over the first test_draws draws of each test graph.

SORBET.learning.train_sgc has the same loop for the cached models, with the
same draws. Its cross-fitted calibration and epoch selection
(fit_sgc_crossfit) use the callback of train_hierarchical_model for the
checkpoints.

A graph key is the string that identifies a graph in
HierarchicalGraphs.graphs.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .dataset_hierarchical import HierarchicalGraphs

def train_hierarchical_model(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs,
        train_ids: List[str], epochs: int = 200, learning_rate: float = 1e-2, batch_size: int = -1,
        rng: Optional[np.random.Generator] = None, print_step: int = 0,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        callback: Optional[Callable[[int, Any], bool]] = None) -> Tuple[Any, List[float]]:
    """Train a patch model with Adam.

    The L2 regularization is part of the model's loss (its l2_penalty), not
    of the optimizer.

    Args:
        model_type: Patch model class.
        model_init_params: Keyword arguments of the model's constructor.
        graphs: Dataset with the partition banks. Its seed selects the banks.
        train_ids: Graph keys of the training graphs.
        epochs: Number of epochs.
        learning_rate: Adam learning rate.
        batch_size: Graphs per step. A value <= 0 uses all training graphs,
            which is one full-batch step per epoch.
        rng: Generator of the draws and of the batch order. Defaults to a
            generator seeded with 0.
        print_step: Print the mean loss every print_step epochs. 0 never
            prints.
        device: Device to train on.
        callback: Called as callback(epoch, model) after every epoch, with
            the one-based epoch and the model in eval mode. A true return
            value stops the training.

    Returns:
        The trained model in eval mode and the mean loss of every completed
        epoch (a list of floats).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    model = model_type(**model_init_params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    batch_size = len(train_ids) if batch_size <= 0 else batch_size
    losses = list()
    for epoch in range(epochs):
        model.train()
        # One random draw per graph.
        indices = rng.integers(graphs.bank_size, size=len(train_ids))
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
    """Predict graphs and patches on the first draws of each test graph.

    Args:
        model: Trained patch model. It is switched to eval mode.
        graphs: Dataset with the partition banks. Its seed selects the banks.
        test_ids: Graph keys of the test graphs.
        test_draws: Number of draws scored per graph. Draws
            0 .. test_draws - 1 of the bank are used.
        batch_size: Graphs per forward pass. A value <= 0 uses all test
            graphs at once.
        device: Device for the forward passes.

    Returns:
        A tuple of seven lists. The first three have one entry per test
        graph, in the order of test_ids: the graph keys, the graph labels
        and the graph probabilities (mean over the draws). The last four
        have one entry per patch of every draw: the patch IDs as
        (graph key, "d<draw>p<patch>"), the label of the patch's graph, the
        patch probabilities (sigmoid of the patch logits) and the readout
        weights.

    Raises:
        AssertionError: If test_draws exceeds graphs.bank_size.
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
