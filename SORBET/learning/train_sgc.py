"""Train the cached patch models and calibrate the graph scores.

Training loops:
    SGCSorbet trains with train_hierarchical.train_hierarchical_model and
    predicts with predict_hierarchical. The cached models (SGCSorbetFast,
    KernelSorbetFast) train with train_sgc_fast and predict with
    predict_sgc_fast. These mirror the former with the same draws from the
    same generator and the same full-batch Adam steps, computed from cached
    per-patch statistics (SGCStatisticsCache). The result is the same model
    up to floating point.

Cross-fitted calibration (fit_sgc_crossfit, any patch model):
    The training graphs are split into stratified inner folds. Per fold,
    the model trained on the other folds scores the held-out graphs on
    oof_draws draws. The calibration is fitted on those out-of-fold
    readouts. It is graph logit = alpha * readout / scale + beta with
    alpha > 0, so it is monotone in the readout. The model refitted on all
    training graphs takes the calibration and scores the test graphs. The
    calibration sets the scale of the probabilities (log loss) and barely
    changes the AUROC.

Epoch selection (select_epochs, for learned cell embeddings such as
ConvSorbet):
    Each inner fold also records its held-out loss at a checkpoint every
    eval_step epochs. The loss is the patch BCE weighted by the loss
    weights of the patches, averaged over the graphs. The loss curve is
    smoothed by a centered moving average over 2 * (smooth // 2) + 1
    checkpoints. A fold stops after patience checkpoints without
    improvement (0: never). The number of epochs is the median of the
    folds' best checkpoints, on the checkpoint grid. The calibration uses
    each fold's readouts at that epoch (its last checkpoint if it stopped
    earlier), and the refit trains for that many epochs.

Standardization:
    input_standardization returns the mean and sd of the cell features over
    the cells of the given graphs. Passing all graphs, test graphs
    included, is label-free but transductive.

Regularization:
    l2_from_C maps C to the model's l2_penalty as
    1 / (2 * C * c_draws * n), with n the number of training patches of one
    draw.

A graph key is the string that identifies a graph in
HierarchicalGraphs.graphs.
"""
from typing import Any, Dict, List, Optional, Tuple

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from .dataset_hierarchical import HierarchicalGraphs
from .train_hierarchical import train_hierarchical_model, predict_hierarchical
from .models.sorbet_sgc_fast import CachedStatistics, SGCStatisticsCache

_default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def input_standardization(graphs: HierarchicalGraphs, ids: Optional[List[str]] = None) -> Tuple[List[float], List[float]]:
    """Return the mean and sd of every cell feature over the cells of graphs.

    Args:
        graphs: Dataset of the graphs.
        ids: Graph keys of the graphs to pool. None uses all graphs.

    Returns:
        Two lists with one float per feature, the mean and the unbiased sd.
        The sd is at least 1e-8. A feature that is constant over these cells
        therefore keeps a near-zero sd. A cell outside ids that carries
        another value of it (for example, a one-hot cell type absent from
        the training graphs) then standardizes to a very large value, which
        the model bounds only through head_clip. Its head weight has no data
        gradient and decays to zero under the L2 penalty over a full fit.
    """
    ids = sorted(graphs.graphs) if ids is None else ids
    X = torch.cat([graphs.graphs[gf].x for gf in ids]).double()
    return X.mean(0).float().tolist(), X.std(0).clamp(min=1e-8).float().tolist()

def n_patches(graphs: HierarchicalGraphs, graph_fname: str, index: int = 0) -> int:
    """Return the number of patches of one draw of a graph.

    Args:
        graphs: Dataset of the graphs.
        graph_fname: Graph key.
        index: Zero-based index of the draw in the bank.
    """
    return int(np.max(graphs.bank(graph_fname)[index][0])) + 1

def l2_from_C(C: float, graphs: HierarchicalGraphs, ids: List[str], c_draws: int = 5) -> float:
    """Return the L2 penalty for an inverse regularization strength.

    The penalty is 1 / (2 * C * c_draws * n), where n is the number of
    patches of the graphs in their first draw.

    Args:
        C: Inverse regularization strength.
        graphs: Dataset of the graphs.
        ids: Graph keys of the training graphs.
        c_draws: Draw-count factor of the penalty.
    """
    return 1.0 / (2 * C * c_draws * sum(n_patches(graphs, gf) for gf in ids))

def train_sgc_fast(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs, train_ids: List[str],
        cache: Optional[SGCStatisticsCache] = None, epochs: int = 300, learning_rate: float = 1e-2, batch_size: int = -1,
        rng: Optional[np.random.Generator] = None, print_step: int = 0, device: torch.device = _default_device,
        callback=None) -> Tuple[Any, List[float]]:
    """Train a cached patch model from cached per-patch statistics.

    The function mirrors train_hierarchical.train_hierarchical_model for
    SGCSorbetFast and KernelSorbetFast, with the same draws from rng and the
    same Adam steps.

    Args:
        model_type: Cached patch model class, a subclass of
            CachedStatistics.
        model_init_params: Keyword arguments of the model's constructor.
        graphs: Dataset with the partition banks. Its seed selects the banks.
        train_ids: Graph keys of the training graphs.
        cache: Statistics cache of the dataset. None creates a new cache on
            the device.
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

    Raises:
        AssertionError: If model_type is not a subclass of CachedStatistics,
            or the cache holds statistics of another model configuration.
    """
    assert issubclass(model_type, CachedStatistics), 'train_sgc_fast: SGCSorbetFast or KernelSorbetFast'
    rng = np.random.default_rng(0) if rng is None else rng
    cache = SGCStatisticsCache(graphs, device) if cache is None else cache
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
            ids, idx = [train_ids[i] for i in sel], [int(indices[i]) for i in sel]
            st, pg, mass, y = cache.batch(model, ids, idx)
            loss = model.loss(model.forward_stats(st, pg, len(ids), mass), y)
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

def predict_sgc_fast(model: CachedStatistics, cache: SGCStatisticsCache, test_ids: List[str], test_draws: int = 20, batch_size: int = -1):
    """Predict graphs and patches from cached per-patch statistics.

    The function mirrors train_hierarchical.predict_hierarchical. The
    dataset is that of the cache.

    Args:
        model: Trained cached patch model. It is switched to eval mode.
        cache: Statistics cache of the dataset.
        test_ids: Graph keys of the test graphs.
        test_draws: Number of draws scored per graph. Draws
            0 .. test_draws - 1 of the bank are used.
        batch_size: Graphs per forward pass. A value <= 0 uses all test
            graphs at once.

    Returns:
        A tuple of seven lists. The first three have one entry per test
        graph, in the order of test_ids: the graph keys, the graph labels
        and the graph probabilities (mean over the draws). The last four
        have one entry per patch of every draw: the patch IDs as
        (graph key, "d<draw>p<patch>"), the label of the patch's graph, the
        patch probabilities (sigmoid of the patch logits) and the readout
        weights.

    Raises:
        AssertionError: If test_draws exceeds the bank size of the dataset.
    """
    graphs = cache.graphs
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
                out = model.forward_cached(cache, ids, [draw] * len(ids))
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

@torch.no_grad()
def score_graph(model, graphs: HierarchicalGraphs, graph_fname: str, draws: List[int], device: torch.device = _default_device,
        cache: Optional[SGCStatisticsCache] = None, ablate: bool = False) -> List[Dict[str, torch.Tensor]]:
    """Score one graph alone on several draws.

    Args:
        model: Patch model. It is switched to eval mode.
        graphs: Dataset of the graph.
        graph_fname: Graph key.
        draws: Zero-based indices of the draws in the bank.
        device: Device of the batches when the model is not scored from the
            cache.
        cache: Optional statistics cache. A cached model with a cache is
            scored with forward_cached. Every other case uses forward_full.
        ablate: Also score the model with its graph-derived columns ablated.

    Returns:
        One output dictionary per draw (see PatchSorbet.forward_stats for
        the keys). With ablate, each dictionary also holds the output
        dictionary of the ablated model under "ablated".
    """
    model.eval()
    out = list()
    for d in draws:
        if isinstance(model, CachedStatistics) and cache is not None:
            o = model.forward_cached(cache, [graph_fname], [d])
            if ablate: o["ablated"] = model.forward_cached(cache, [graph_fname], [d], ablate=True)
        else:
            data = graphs.batch([graph_fname], [d], device)
            o = model.forward_full(data.x, data.edge_index, data.batch, **data.hierarchy_kwargs())
            if ablate: o["ablated"] = model.forward_full(data.x, data.edge_index, data.batch, ablate=True, **data.hierarchy_kwargs())
        out.append(o)
    return out

def inner_folds(ids: List[str], labels: List[int], K: int, rng: np.random.Generator) -> List[List[str]]:
    """Split graphs into stratified folds.

    The graphs of each label are shuffled and dealt round-robin from a
    random start fold. The number of folds is at least 2 and at most the
    size of the smaller class, so every fold has graphs of both labels.

    Args:
        ids: Graph keys.
        labels: Label of each graph, 0 or 1, in the order of ids.
        K: Requested number of folds.
        rng: Generator of the shuffles and start folds.

    Returns:
        A list of folds, each a list of graph keys.

    Raises:
        AssertionError: If a label is larger than 1 or a class has fewer
            than two graphs.
    """
    counts = np.bincount(labels, minlength=2)
    assert len(counts) == 2 and counts.min() >= 2, f'inner_folds: binary labels with >= 2 graphs per label (counts {counts.tolist()})'
    K = max(2, min(K, int(counts.min())))
    folds = [list() for _ in range(K)]
    for lab in (0, 1):
        idx = [i for i, l in enumerate(labels) if l == lab]
        rng.shuffle(idx)
        start = int(rng.integers(K))
        for j, i in enumerate(idx): folds[(start + j) % K].append(ids[i])
    return folds

def fit_calibration(readouts: torch.Tensor, labels: torch.Tensor, steps: int = 300, learning_rate: float = 0.05):
    """Fit the calibration of the graph logit on readouts.

    The model is p = sigmoid(alpha * readout / scale + beta), fitted by BCE
    with Adam. alpha = softplus(.) > 0 starts at 1 and beta at 0. scale is
    the sd of the first column of the readouts (the weighted mean when
    pool_stats starts with "mean"), so alpha starts on unit scale. scale is
    1 for a single unit and at least 1e-6.

    With several statistics per unit, the readout is the mixture
    softmax(w) . statistics. The weights w are fitted jointly and start at
    0 (an equal mixture).

    Args:
        readouts: Tensor of shape (n_units,) or (n_units, n_statistics),
            with the statistics in the order of the model's pool_stats.
        labels: Label of each unit, 0 or 1, shape (n_units,).
        steps: Number of Adam steps.
        learning_rate: Adam learning rate.

    Returns:
        A tuple (alpha, beta, scale, weights). The first three are floats.
        weights is the list of mixture weights, or None for one statistic.
    """
    R = readouts[:, None] if readouts.dim() == 1 else readouts
    # The sd is nan for a single readout.
    scale = float(torch.nan_to_num(R[:, 0].std(), nan=1.0).clamp(min=1e-6))
    # softplus(alpha_raw) = 1 at the start.
    alpha_raw = torch.tensor(float(np.log(np.e - 1)), device=R.device, requires_grad=True)
    beta = torch.zeros((), device=R.device, requires_grad=True)
    theta = torch.zeros(R.size(1), device=R.device, requires_grad=R.size(1) > 1)
    opt = torch.optim.Adam([alpha_raw, beta] + ([theta] if R.size(1) > 1 else []), lr=learning_rate)
    V, y = R / scale, labels.to(R.dtype)
    for _ in range(steps):
        v = V[:, 0] if R.size(1) == 1 else V @ torch.softmax(theta, 0)
        loss = F.binary_cross_entropy_with_logits(F.softplus(alpha_raw) * v + beta, y)
        opt.zero_grad(); loss.backward(); opt.step()
    weights = None if R.size(1) == 1 else torch.softmax(theta, 0).detach().cpu().tolist()
    return float(F.softplus(alpha_raw)), float(beta), scale, weights

def fit_readout_weights(units: List[Dict[str, torch.Tensor]], labels: torch.Tensor, kind: str, steps: int = 300,
        learning_rate: float = 0.05, hidden: int = 8, l2: float = 1e-2, seed: int = 0):
    """Fit the reweighting of the readout weights with the calibration.

    The model of a unit (one draw of one graph) is
    p = sigmoid(alpha * readout / scale + beta), where the readout is the
    sum over its patches of a'_p * logit_p and a' are the fixed readout
    weights reweighted by the scores of
    SORBET.learning.models.sorbet_sgc.readout_scores. alpha, beta and the
    parameters of the scores are fitted jointly by BCE with Adam. alpha and
    beta start as in fit_calibration. scale is the sd over the units of the
    readout with the fixed weights, as in fit_calibration.

    "softmax" has one parameter, tau, which starts at 0 (the fixed
    weights). Its scale is the sd of all patch logits and is not fitted.
    "gated" starts with w = 0 (the fixed weights) and with V and U drawn
    from a normal distribution of sd 1 / sqrt(F) by its own generator, so
    the global generator of torch is not advanced. Its loss adds l2 times
    the sum of the squares of V, U and w.

    Args:
        units: One dictionary per unit with logit (patch logits, shape
            (P,)), weight (fixed readout weights, shape (P,), summing to
            1) and, for "gated", embedding (the input of the head, shape
            (P, F)).
        labels: Label of each unit, 0 or 1, shape (n_units,).
        kind: "softmax" or "gated".
        steps: Number of Adam steps.
        learning_rate: Adam learning rate.
        hidden: Hidden width of "gated".
        l2: Penalty of the weights of "gated".
        seed: Seed of the generator of the initial V and U of "gated".

    Returns:
        A tuple (calibration, params, readouts). calibration is
        (alpha, beta, scale, None), as returned by fit_calibration. params
        holds the fitted parameters of the scores as detached tensors, by
        the names of readout_scores. readouts is the fitted, uncalibrated
        readout of each unit, shape (n_units,).

    Raises:
        AssertionError: If kind is not "softmax" or "gated".
    """
    from .models.sorbet_sgc import readout_scores, reweight_readout
    assert kind in ("softmax", "gated"), 'fit_readout_weights: softmax | gated'
    n = len(units)
    logit = torch.cat([u["logit"] for u in units]).detach()
    a = torch.cat([u["weight"] for u in units]).detach()
    pg = torch.cat([torch.full((u["logit"].numel(),), i, dtype=torch.long, device=logit.device) for i, u in enumerate(units)])
    readout = lambda w: torch.zeros(n, device=logit.device, dtype=logit.dtype).index_add_(0, pg, w * logit)
    scale = float(torch.nan_to_num(readout(a).std(), nan=1.0).clamp(min=1e-6))
    alpha_raw = torch.tensor(float(np.log(np.e - 1)), device=logit.device, requires_grad=True)
    beta = torch.zeros((), device=logit.device, requires_grad=True)
    X = None
    if kind == "softmax":
        params = {"tau": torch.zeros((), device=logit.device, dtype=logit.dtype, requires_grad=True),
                  "scale": torch.nan_to_num(logit.std(), nan=1.0).clamp(min=1e-6)}
        fitted = [params["tau"]]
    else:
        X = torch.cat([u["embedding"] for u in units]).detach()
        gen = torch.Generator().manual_seed(seed)
        draw = lambda: (torch.randn(hidden, X.size(1), generator=gen) / X.size(1) ** 0.5).to(device=X.device, dtype=X.dtype).requires_grad_()
        zeros = lambda: torch.zeros(hidden, device=X.device, dtype=X.dtype, requires_grad=True)
        params = {"V": draw(), "bV": zeros(), "U": draw(), "bU": zeros(), "w": zeros()}
        fitted = list(params.values())
    opt = torch.optim.Adam([alpha_raw, beta] + fitted, lr=learning_rate)
    y = labels.to(logit.dtype)
    fit = lambda: readout(reweight_readout(a, readout_scores(kind, logit, X, params), pg, n))
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(F.softplus(alpha_raw) * fit() / scale + beta, y)
        if kind == "gated": loss = loss + l2 * sum((params[k] ** 2).sum() for k in ("V", "U", "w"))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): readouts = fit()
    return (float(F.softplus(alpha_raw)), float(beta), scale, None), {k: v.detach() for k, v in params.items()}, readouts

def _held_out_loss(outs: List[Dict[str, torch.Tensor]], y: int) -> float:
    """Return the held-out patch loss of one graph.

    The loss is the patch BCE with the graph's label, weighted by the loss
    weights of the patches (normalized to sum to 1) and averaged over the
    draws.

    Args:
        outs: Output dictionary of the model for each draw.
        y: Label of the graph.
    """
    return float(np.mean([float((o["instance_weight"] / o["instance_weight"].sum() * F.binary_cross_entropy_with_logits(o["instance"],
            torch.full_like(o["instance"], float(y)), reduction='none')).sum()) for o in outs]))

def fit_sgc_crossfit(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs, train_ids: List[str],
        test_ids: List[str], C: float, c_draws: int = 5, epochs: int = 300, learning_rate: float = 1e-2, folds: int = 3,
        oof_draws: int = 3, test_draws: int = 20, calibration_steps: int = 300, calibration_lr: float = 0.05,
        rng: Optional[np.random.Generator] = None, cache: Optional[SGCStatisticsCache] = None,
        device: torch.device = _default_device, calibrate: bool = True, train_draws: int = 1, select_epochs: bool = False,
        eval_step: int = 5, smooth: int = 3, patience: int = 10, conv_C: Optional[float] = None,
        reweight_l2: float = 1e-2) -> Dict[str, Any]:
    """Fit a patch model with optional cross-fitted calibration.

    Calibration uses readouts from inner folds of train_ids. With epoch
    selection, each fold scores checkpoints by held-out patch loss. The
    median best checkpoint is snapped to the evaluation grid, breaking
    ties in favor of the earlier checkpoint. Calibration uses readouts
    from that epoch or each fold's last checkpoint if it stopped earlier.
    The final model is refit on all training graphs for the chosen epoch
    count, then scored on the test graphs.

    With reweight "softmax" or "gated" in model_init_params, the
    reweighting of the readout weights is fitted with the calibration
    (fit_readout_weights) on the patches of the inner held-out graphs,
    scored by the inner model that did not train on them at the calibration
    epoch. The inner fits and the refit are those of the same model without
    reweight. Without calibration the reweighting is not fitted, and the
    model reads out with the fixed weights.

    The function uses the dataset and input standardization it was given.
    It does not refit feature preprocessing inside the inner folds.

    Args:
        model_type: Patch model class, such as SGCSorbet, KernelSorbet,
            their cached variants, or ConvSorbet.
        model_init_params: Constructor arguments excluding l2_penalty and
            conv_l2, which are computed separately for each fit.
        graphs: Dataset containing the graphs and partition banks.
        train_ids: Graph keys used for inner folds and the final refit.
        test_ids: Graph keys to score after the final refit.
        C: Inverse regularization strength passed to l2_from_C.
        c_draws: Draw-count factor used by l2_from_C to scale the penalty.
        epochs: Training epochs, or the maximum when selecting epochs.
        learning_rate: Adam learning rate for model training.
        folds: Requested number of stratified inner folds. The smaller
            class caps the number of folds and must have at least two
            graphs when calibration is enabled.
        oof_draws: Number of draws per inner held-out graph.
        test_draws: Number of draws to score per test graph.
        calibration_steps: Number of optimizer steps for calibration.
        calibration_lr: Adam learning rate for calibration.
        rng: Generator for fold assignment and training draws. Defaults to
            a generator seeded with 0. Seed PyTorch separately to control
            the model's initialization.
        cache: Statistics cache shared across fits for cached models.
            A cache is created when omitted for those models.
        device: Device for fitting and scoring.
        calibrate: Fit calibration from inner held-out predictions. False
            fits once on train_ids and uses the sigmoid of the readout.
        train_draws: Number of draws to score per training graph.
        select_epochs: Select the refit length by inner held-out loss.
            Requires calibration and at least one training epoch.
        eval_step: Interval between checkpoint evaluations. The final
            epoch is included if it falls outside the regular grid.
        smooth: Smoothing of each fold's checkpoint losses before its best
            checkpoint is chosen. The losses are replaced by a centered
            moving average over 2 * (smooth // 2) + 1 checkpoints,
            truncated at both ends of the curve. An odd value is the
            window length, and 1 disables the smoothing.
        patience: Stop an inner fit after this many checkpoints without
            improvement in smoothed loss. Zero disables early stopping.
        conv_C: Optional inverse regularization strength for the learned
            convolution or projection weights and graph-derived head
            columns. Defaults to C for ConvSorbet and its subclasses.
        reweight_l2: Penalty of the weights of the "gated" reweighting.

    Returns:
        A dictionary with these fields:
            model: The refitted model in evaluation mode.
            calibration: (alpha, beta, scale, pool_weights), or None when
                calibration is disabled. pool_weights is None for a single
                readout statistic.
            test, train: Predictions by graph key. Each value contains
                f (graph probability), p (weighted mean of uncalibrated
                patch probabilities), and a (graph probability with
                graph-derived columns zeroed). Scores average over the
                first test_draws or train_draws draws of the bank.
            patches: Three parallel lists of test patch IDs, graph labels,
                and patch probabilities. IDs are
                (graph key, "d<draw>p<patch>").
            folds: Inner held-out lists of graph keys, empty without
                calibration.
            losses: Mean training loss for each epoch of the refit.
            epochs: Number of refit epochs.
            selection: Per-fold best checkpoints, last checkpoints, and
                held-out loss curves under fold_best, fold_last, and curves.
                None when epoch selection is disabled.
            inner_oof: Out-of-fold predictions of the training graphs by
                graph key, or None without calibration or with reweight
                (see inner_fitted). Each value contains
                y (the label trained on) and p (the calibrated graph
                probability from the inner model that did not train on the
                graph, averaged over its oof_draws draws). The calibration
                is the one fitted on these same readouts.
            inner_fitted: With reweight, the same layout as inner_oof.
                The patch logits come from the inner model that did not
                train on the graph, but the reweighting and the calibration
                are fitted on these same graphs with their labels, so the
                probabilities are fitted values and not out-of-fold
                predictions (a gated reweighting separates random labels).
                They must not be used to choose a threshold. None otherwise.
            readout_weights: Fitted parameters of the reweighting as nested
                lists by name, or None without reweight or calibration.

    Raises:
        AssertionError: If model_init_params supplies either penalty,
            epoch selection lacks calibration or a training epoch,
            conv_C is supplied for a model outside the ConvSorbet family,
            reweight "gated" is requested for a model of the ConvSorbet
            family (its patch columns differ between fits), or calibration
            is enabled and a class of train_ids has fewer
            than two graphs.
    """
    assert 'l2_penalty' not in model_init_params and 'conv_l2' not in model_init_params, 'fit_sgc_crossfit: the penalties follow from C / conv_C'
    assert not select_epochs or calibrate, 'select_epochs: needs the inner folds (calibrate)'
    assert not select_epochs or epochs >= 1, 'select_epochs: needs at least one epoch (a checkpoint)'
    rng = np.random.default_rng(0) if rng is None else rng
    fast = issubclass(model_type, CachedStatistics)
    if fast and cache is None: cache = SGCStatisticsCache(graphs, device)
    from .models.sorbet_conv import ConvSorbet
    learned = issubclass(model_type, ConvSorbet)
    assert conv_C is None or learned, 'conv_C: ConvSorbet only'
    reweight = model_init_params.get("reweight", "none")
    assert not (reweight == "gated" and learned), 'reweight gated: models with fixed patch columns only (not ConvSorbet)'
    label = graphs.label
    def train(ids, n_epochs, callback=None):
        """Train a model on ids with the penalties that follow from C."""
        params = {**model_init_params, 'l2_penalty': l2_from_C(C, graphs, ids, c_draws)}
        if learned: params['conv_l2'] = l2_from_C(C if conv_C is None else conv_C, graphs, ids, c_draws)
        if fast: return train_sgc_fast(model_type, params, graphs, ids, cache, n_epochs, learning_rate, rng=rng, device=device, callback=callback)
        return train_hierarchical_model(model_type, params, graphs, ids, n_epochs, learning_rate, rng=rng, device=device, callback=callback)
    checkpoints = list(range(eval_step, epochs + 1, eval_step))
    if not checkpoints or checkpoints[-1] != epochs: checkpoints.append(epochs)
    inner, calibration, E, selection, inner_oof, readout_weights, inner_fitted = list(), None, epochs, None, None, None, None
    if calibrate:
        inner = inner_folds(train_ids, [label(gf) for gf in train_ids], folds, rng)
        oof = list() # per fold: epoch -> (readouts, labels)
        fold_models = list() # with reweight, per fold: (model, epoch -> state dict)
        selection = {"fold_best": list(), "fold_last": list(), "curves": list()}
        for fold in inner:
            scores, curve, seen, states = dict(), list(), list(), dict()
            def record(epoch, model, fold=fold, scores=scores):
                """Store the fold's readouts at an epoch and return its loss.
                """
                rs, ys, gs, losses = list(), list(), list(), list()
                for gf in fold:
                    outs = score_graph(model, graphs, gf, list(range(oof_draws)), device, cache)
                    rs.extend(o["readout_stats"][0] for o in outs); ys.extend([label(gf)] * len(outs)); gs.extend([gf] * len(outs))
                    losses.append(_held_out_loss(outs, label(gf)))
                scores[epoch] = (rs, ys, gs)
                return float(np.mean(losses))
            def callback(epoch, model, curve=curve, seen=seen, states=states):
                """Record a checkpoint and return True when the fold stops."""
                if epoch not in checkpoints: return False
                if reweight != "none": states[epoch] = copy.deepcopy(model.state_dict())
                curve.append(record(epoch, model)); seen.append(epoch)
                sm = _smooth(curve, smooth)
                return patience > 0 and len(sm) - 1 - int(np.argmin(sm)) >= patience
            model, _ = train([gf for gf in train_ids if gf not in fold], epochs, callback if select_epochs else None)
            if not select_epochs: record(epochs, model); seen.append(epochs)
            oof.append(scores)
            if reweight != "none": fold_models.append((model, states))
            selection["fold_best"].append(seen[int(np.argmin(_smooth(curve, smooth)))] if select_epochs else epochs)
            selection["fold_last"].append(seen[-1]); selection["curves"].append(curve)
        # The median of the folds' best checkpoints, snapped to the grid.
        # Ties go to the earlier checkpoint.
        if select_epochs:
            E = min(checkpoints, key=lambda e: (abs(e - float(np.median(selection["fold_best"]))), e))
        readouts, ys, gs = list(), list(), list()
        for scores, last in zip(oof, selection["fold_last"]):
            rs, y, g = scores[min(E, last)]
            readouts.extend(rs); ys.extend(y); gs.extend(g)
        if reweight == "none":
            calibration = fit_calibration(torch.stack(readouts), torch.tensor(ys, device=device), calibration_steps, calibration_lr)
            with torch.no_grad():
                R = torch.stack(readouts); R = R[:, None] if R.dim() == 1 else R
                alpha, beta, scale, weights = calibration
                v = R[:, 0] if weights is None else R @ torch.tensor(weights, dtype=R.dtype, device=R.device)
        else:
            # The patches of the held-out graphs at the calibration epoch,
            # scored again by each fold's model (the readouts above keep
            # no patches).
            units, ys, gs = list(), list(), list()
            for fold, (fold_model, states), last in zip(inner, fold_models, selection["fold_last"]):
                if select_epochs: fold_model.load_state_dict(states[min(E, last)])
                for gf in fold:
                    with torch.no_grad(): outs = score_graph(fold_model, graphs, gf, list(range(oof_draws)), device, cache)
                    units.extend({"logit": o["instance"], "weight": o["attention"], "embedding": o["embedding"]} for o in outs)
                    ys.extend([label(gf)] * len(outs)); gs.extend([gf] * len(outs))
            calibration, fitted, v = fit_readout_weights(units, torch.tensor(ys, device=device), reweight, calibration_steps, calibration_lr,
                    model_init_params.get("reweight_hidden", 8), reweight_l2)
            alpha, beta, scale, _ = calibration
            readout_weights = {k: p_.cpu().tolist() for k, p_ in fitted.items()}
            del fold_models, units
        # The calibrated probability of each training graph: the readouts of
        # the inner model that did not train on it, through the calibration
        # fitted above, averaged over its draws (as "f" below). Without
        # reweight these are out-of-fold up to the two calibration parameters.
        # With reweight the read-out weights are fitted on these graphs too,
        # so the values are returned as inner_fitted, not inner_oof.
        with torch.no_grad(): probs = torch.sigmoid(alpha * v / scale + beta).cpu().tolist()
        inner_oof = dict()
        for gf, y, pr in zip(gs, ys, probs): inner_oof.setdefault(gf, {"y": int(y), "draws": list()})["draws"].append(pr)
        inner_oof = {gf: {"y": v_["y"], "p": float(np.mean(v_["draws"]))} for gf, v_ in inner_oof.items()}
        if reweight != "none": inner_oof, inner_fitted = None, inner_oof
    model, losses = train(train_ids, E)
    if calibration is not None: model.set_calibration(*calibration)
    if readout_weights is not None: model.set_readout_weights(readout_weights)
    patches = (list(), list(), list())
    def predict(ids, draws, record=False):
        """Score graphs on draws and optionally record their patches."""
        out = dict()
        for gf in ids:
            outs = score_graph(model, graphs, gf, draws, device, cache, ablate=True)
            out[gf] = {"f": float(np.mean([float(model.graph_probabilities(o)[0]) for o in outs])),
                       "p": float(np.mean([float(model.mean_patch_probabilities(o)[0]) for o in outs])),
                       "a": float(np.mean([float(model.graph_probabilities(o["ablated"])[0]) for o in outs]))}
            if record:
                for d, o in zip(draws, outs):
                    pp = torch.sigmoid(o["instance"]).cpu().tolist()
                    patches[0].extend((gf, f'd{d}p{j}') for j in range(len(pp))); patches[1].extend([label(gf)] * len(pp)); patches[2].extend(pp)
        return out
    test = predict(test_ids, list(range(test_draws)), record=True)
    return {"model": model, "calibration": calibration, "test": test, "train": predict(train_ids, list(range(train_draws))),
            "patches": patches, "folds": inner, "losses": losses, "epochs": E, "selection": selection if select_epochs else None,
            "inner_oof": inner_oof, "inner_fitted": inner_fitted, "readout_weights": readout_weights}

def save_patch_model(fpath: str, model, model_type, params: Dict[str, Any], **info):
    """Save a fitted patch model.

    The file holds the class name, the constructor arguments, the state dict
    (calibration included) and the extra entries.

    Args:
        fpath: Output path. Its parent directories are created.
        model: Fitted model.
        model_type: Class of the model. load_patch_model looks its name up
            in SORBET.learning.models.
        params: Constructor arguments of the model.
        **info: Extra entries of the saved dictionary.
    """
    os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
    torch.save({"model_type": model_type.__name__, "params": params, "state_dict": model.state_dict(), **info}, fpath)

_DEFAULT_BUFFERS = {"pool_weights"}

def load_patch_model(fpath: str, device: torch.device = _default_device):
    """Load a model saved by save_patch_model.

    A state dict without the pool_weights buffer is accepted. The buffer
    then keeps its default, an equal mixture, and a note is printed. A saved
    SGCProjSorbet without project_input in its arguments is built with
    project_input=True.

    Args:
        fpath: Path of the saved model.
        device: Device of the returned model.

    Returns:
        The model in eval mode on the device, and the saved dictionary.

    Raises:
        AssertionError: If the state dict has unexpected entries or lacks
            entries other than pool_weights.
    """
    from . import models
    d = torch.load(fpath, map_location='cpu')
    # A saved SGCProjSorbet without project_input projected its own
    # columns too.
    if d["model_type"] == "SGCProjSorbet" and "project_input" not in d["params"]:
        d["params"] = dict(d["params"], project_input=True)
    model = getattr(models, d["model_type"])(**d["params"])
    # Buffers missing from a saved state dict keep their defaults.
    # pool_weights (the readout mixture) defaults to equal weights, which is
    # exact for a model that reads out the mean only.
    missing, unexpected = model.load_state_dict(d["state_dict"], strict=False)
    assert not unexpected and set(missing) <= _DEFAULT_BUFFERS, f'{fpath}: state dict mismatch (missing {missing}, unexpected {unexpected})'
    if missing: print(f'{fpath}: saved without {", ".join(missing)} (an older model): defaults used')
    return model.to(device).eval(), d

def _smooth(curve: List[float], k: int) -> List[float]:
    """Return the centered moving average of a loss curve.

    The window has 2 * (k // 2) + 1 checkpoints, which is k for odd k. It is
    truncated at both ends of the curve.
    """
    return [float(np.mean(curve[max(0, i - k // 2): i + k // 2 + 1])) for i in range(len(curve))]
