"""Training of the SGC patch models (models/sorbet_sgc.py SGCSorbet, models/sorbet_sgc_fast.py SGCSorbetFast) on whole
graphs with dynamic partitions (dataset_hierarchical.py), and the cross-fitted calibration of their graph scores.

SGCSorbet trains with train_hierarchical.train_hierarchical_model and predicts with predict_hierarchical; SGCSorbetFast
with train_sgc_fast / predict_sgc_fast, which mirror them (the same partition draws from the same generator, the same
full-batch Adam steps) from cached per-patch statistics (SGCStatisticsCache): the same model up to floating point.

fit_sgc_crossfit (any of the patch models): the training graphs split into stratified inner
folds; per fold, the model trained on the other folds scores the held-out graphs on `oof_draws` partitions; the
calibration (graph logit = alpha * readout / scale + beta, alpha > 0, so monotone in the readout) is fitted on those
out-of-fold readouts; the model refitted on all training graphs takes it and scores the test graphs. The calibration
sets the probabilities' scale (log loss), barely the AUROC. With select_epochs (for the learned ConvSorbet), each inner
fold also records the held-out loss (instance-weighted patch BCE, mean over graphs; moving average over `smooth`
checkpoints every `eval_step` epochs; a fold stops after `patience` checkpoints without improvement, 0: never); the
epochs are the median of the folds' best checkpoints (on the grid), the calibration uses each fold's readouts at that
epoch (its last checkpoint if it stopped earlier), and the refit trains for that many epochs.

Standardization: input_standardization gives the cell features' mean / sd over the cells of the given graphs (pass all
graphs, test graphs included, as screened: label-free, but transductive; report it).
Regularization: l2_from_C maps C to the model's l2_penalty as 1 / (2 C c_draws n), n the training patches of one draw.
"""
from typing import Any, Dict, List, Optional, Tuple

import os

import numpy as np
import torch
import torch.nn.functional as F

from .dataset_hierarchical import HierarchicalGraphs
from .train_hierarchical import train_hierarchical_model, predict_hierarchical
from .models.sorbet_sgc_fast import CachedStatistics, SGCStatisticsCache

_default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def input_standardization(graphs: HierarchicalGraphs, ids: Optional[List[str]] = None) -> Tuple[List[float], List[float]]:
    """Mean and sd (unbiased; at least 1e-8) of every cell feature over the cells of graphs ids (None: all graphs)
    """
    ids = sorted(graphs.graphs) if ids is None else ids
    X = torch.cat([graphs.graphs[gf].x for gf in ids]).double()
    return X.mean(0).float().tolist(), X.std(0).clamp(min=1e-8).float().tolist()

def n_patches(graphs: HierarchicalGraphs, graph_fname: str, index: int = 0) -> int:
    """Patches of bank entry `index` of a graph
    """
    return int(np.max(graphs.bank(graph_fname)[index][0])) + 1

def l2_from_C(C: float, graphs: HierarchicalGraphs, ids: List[str], c_draws: int = 5) -> float:
    """l2_penalty = 1 / (2 C c_draws n), n the patches of the graphs ids in their first draw
    """
    return 1.0 / (2 * C * c_draws * sum(n_patches(graphs, gf) for gf in ids))

def train_sgc_fast(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs, train_ids: List[str],
        cache: Optional[SGCStatisticsCache] = None, epochs: int = 300, learning_rate: float = 1e-2, batch_size: int = -1,
        rng: np.random.Generator = None, print_step: int = 0, device: torch.device = _default_device,
        callback=None) -> Tuple[Any, List[float]]:
    """As train_hierarchical_model (same arguments, the same draws from rng; callback(epoch, model) after every epoch,
    True stops) for SGCSorbetFast / KernelSorbetFast, from the cache (None: a new one on the device)

    Returns:
        The trained model (in eval mode) and the mean loss per epoch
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
        indices = rng.integers(graphs.bank_size, size=len(train_ids)) # one random bank entry per graph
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
    """As predict_hierarchical, from the cache: graph ids, graph labels, graph probabilities (mean over draws), and per
    patch: ids (graph file name, d<draw>p<patch>), labels, probabilities and readout weights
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
    """Per draw: forward_full of the graph alone (from the cache for SGCSorbetFast) and, with ablate, the ablated model's
    ("ablated")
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
    """Stratified K folds (each label shuffled, dealt round-robin from a random start; K at most the smaller class, so
    every fold has graphs of both labels). Labels must be 0 / 1 with at least 2 graphs each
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
    """p = sigmoid(alpha * readout / scale + beta) by BCE (Adam; alpha = softplus(.) > 0 from 1, beta from 0; scale = the
    sd of the first column, the weighted mean, so alpha starts on unit scale). readouts: units, or units x statistics
    (the model's pool_stats): the readout is then the mixture softmax(w) . statistics, w fitted jointly from 0 (equal)

    Returns:
        alpha, beta, scale, and the mixture weights (None for one statistic)
    """
    R = readouts[:, None] if readouts.dim() == 1 else readouts
    scale = float(torch.nan_to_num(R[:, 0].std(), nan=1.0).clamp(min=1e-6)) # (nan: a single out-of-fold readout)
    alpha_raw = torch.tensor(float(np.log(np.e - 1)), device=R.device, requires_grad=True) # softplus = 1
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

def _held_out_loss(outs: List[Dict[str, torch.Tensor]], y: int) -> float:
    """Mean over draws of the instance-weighted patch BCE of one graph
    """
    return float(np.mean([float((o["instance_weight"] / o["instance_weight"].sum() * F.binary_cross_entropy_with_logits(o["instance"],
            torch.full_like(o["instance"], float(y)), reduction='none')).sum()) for o in outs]))

def fit_sgc_crossfit(model_type, model_init_params: Dict[str, Any], graphs: HierarchicalGraphs, train_ids: List[str],
        test_ids: List[str], C: float, c_draws: int = 5, epochs: int = 300, learning_rate: float = 1e-2, folds: int = 3,
        oof_draws: int = 3, test_draws: int = 20, calibration_steps: int = 300, calibration_lr: float = 0.05,
        rng: Optional[np.random.Generator] = None, cache: Optional[SGCStatisticsCache] = None,
        device: torch.device = _default_device, calibrate: bool = True, train_draws: int = 1, select_epochs: bool = False,
        eval_step: int = 5, smooth: int = 3, patience: int = 10, conv_C: Optional[float] = None) -> Dict[str, Any]:
    """The cross-fitted, calibrated model (see module docstring) for SGCSorbet, KernelSorbet, their fast versions or
    ConvSorbet (cache: shared across the fits; None: a new one). The l2_penalty of every fit is l2_from_C(C) of its
    training graphs (model_init_params must not set it; conv_C: ConvSorbet's conv_l2 likewise, default C). torch's
    generator initializes the models (the inner folds', then the refit's): seed it before. calibrate=False: one fit on
    the training graphs, uncalibrated (graph probability = sigmoid of the readout; no epoch selection).

    Returns:
        "model": the refitted (calibrated) model; "calibration": (alpha, beta, scale, pool weights or None) or None; "test" / "train": per
        test graph / training graph (on its first train_draws partitions), "f" (the model's probability), "p" (the
        uncalibrated mean patch probability), "a" (f with the graph-derived columns ablated), each the mean over the
        draws; "patches": the test patches' ids (graph, d<draw>p<patch>), labels and probabilities; "folds": the inner
        folds; "losses": the refit's mean loss per epoch; "epochs": the refit's epochs; "selection": with select_epochs,
        per fold its best and last checkpoint and held-out loss curve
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
    label = graphs.label
    def train(ids, n_epochs, callback=None):
        params = {**model_init_params, 'l2_penalty': l2_from_C(C, graphs, ids, c_draws)}
        if learned: params['conv_l2'] = l2_from_C(C if conv_C is None else conv_C, graphs, ids, c_draws)
        if fast: return train_sgc_fast(model_type, params, graphs, ids, cache, n_epochs, learning_rate, rng=rng, device=device, callback=callback)
        return train_hierarchical_model(model_type, params, graphs, ids, n_epochs, learning_rate, rng=rng, device=device, callback=callback)
    checkpoints = list(range(eval_step, epochs + 1, eval_step))
    if not checkpoints or checkpoints[-1] != epochs: checkpoints.append(epochs)
    inner, calibration, E, selection = list(), None, epochs, None
    if calibrate:
        inner = inner_folds(train_ids, [label(gf) for gf in train_ids], folds, rng)
        oof = list() # per fold: epoch -> (readouts, labels)
        selection = {"fold_best": list(), "fold_last": list(), "curves": list()}
        for fold in inner:
            scores, curve, seen = dict(), list(), list()
            def record(epoch, model, fold=fold, scores=scores):
                rs, ys, losses = list(), list(), list()
                for gf in fold:
                    outs = score_graph(model, graphs, gf, list(range(oof_draws)), device, cache)
                    rs.extend(o["readout_stats"][0] for o in outs); ys.extend([label(gf)] * len(outs))
                    losses.append(_held_out_loss(outs, label(gf)))
                scores[epoch] = (rs, ys)
                return float(np.mean(losses))
            def callback(epoch, model, curve=curve, seen=seen):
                if epoch not in checkpoints: return False
                curve.append(record(epoch, model)); seen.append(epoch)
                sm = _smooth(curve, smooth)
                return patience > 0 and len(sm) - 1 - int(np.argmin(sm)) >= patience
            model, _ = train([gf for gf in train_ids if gf not in fold], epochs, callback if select_epochs else None)
            if not select_epochs: record(epochs, model); seen.append(epochs)
            oof.append(scores)
            selection["fold_best"].append(seen[int(np.argmin(_smooth(curve, smooth)))] if select_epochs else epochs)
            selection["fold_last"].append(seen[-1]); selection["curves"].append(curve)
        if select_epochs: # the median of the folds' best checkpoints, snapped to the grid (ties: the earlier)
            E = min(checkpoints, key=lambda e: (abs(e - float(np.median(selection["fold_best"]))), e))
        readouts, ys = list(), list()
        for scores, last in zip(oof, selection["fold_last"]):
            rs, y = scores[min(E, last)]
            readouts.extend(rs); ys.extend(y)
        calibration = fit_calibration(torch.stack(readouts), torch.tensor(ys, device=device), calibration_steps, calibration_lr)
    model, losses = train(train_ids, E)
    if calibration is not None: model.set_calibration(*calibration)
    patches = (list(), list(), list())
    def predict(ids, draws, record=False):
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
            "patches": patches, "folds": inner, "losses": losses, "epochs": E, "selection": selection if select_epochs else None}

def save_patch_model(fpath: str, model, model_type, params: Dict[str, Any], **info):
    """Saves a fitted patch model: its class name, arguments, state dict (calibration included) and any info
    """
    os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
    torch.save({"model_type": model_type.__name__, "params": params, "state_dict": model.state_dict(), **info}, fpath)

_DEFAULT_BUFFERS = {"pool_weights"}

def load_patch_model(fpath: str, device: torch.device = _default_device):
    """A model saved by save_patch_model (eval mode, on device) and the saved dictionary
    """
    from . import models
    d = torch.load(fpath, map_location='cpu')
    if d["model_type"] == "SGCProjSorbet" and "project_input" not in d["params"]: # saved before the own markers passed through
        d["params"] = dict(d["params"], project_input=True)
    model = getattr(models, d["model_type"])(**d["params"])
    # buffers added since some models were saved keep their defaults (pool_weights: the readout mixture, equal weights;
    # the saved models before it read out the mean only, where the default is exact)
    missing, unexpected = model.load_state_dict(d["state_dict"], strict=False)
    assert not unexpected and set(missing) <= _DEFAULT_BUFFERS, f'{fpath}: state dict mismatch (missing {missing}, unexpected {unexpected})'
    if missing: print(f'{fpath}: saved without {", ".join(missing)} (an older model): defaults used')
    return model.to(device).eval(), d

def _smooth(curve: List[float], k: int) -> List[float]:
    """Centered moving average over k checkpoints
    """
    return [float(np.mean(curve[max(0, i - k // 2): i + k // 2 + 1])) for i in range(len(curve))]
