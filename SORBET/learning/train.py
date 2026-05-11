from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import time
from tqdm import tqdm as tqdm

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from .dataset import TorchOmicsDataset
from .train_utils import set_random_seed

@dataclass
class ModelParameters:
    epochs: int = 200
    learning_rate: float = 1e-3
    batch_size: int = -1
    validate_step: int = 2
    restarts: int = 5

# NOTE: Used in hyperparamter_optimization.py to automatically detect / suggest model paramters
_training_hyperparamters_types = [
        ('epochs', int, False),
        ('learning_rate', float, True),
        ('batch_size', int, False),
        ('validate_step', int, False),
        ('restarts', int, False)
        ]

def train_model(
        model_type, model_init_params: Dict[str, Any],
        dataset: List[TorchOmicsDataset],
        optimizer_type: torch.optim = torch.optim.Adam,
        epochs: int = 200, learning_rate: float = 1e-3, batch_size: int = -1, validate_step: int = 2, restarts: int = 5,
        progressbar: bool = False, print_lvl: int = 0, tensorboard_dir: str = None,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"), random_seed: int = None,
        report_callback=None, graph_soft_labels: Optional[Dict[str, float]] = None, **kwargs
        ) -> Tuple[Any, Tuple[np.ndarray, np.ndarray, Any], Tuple[float, float], List[List[float]], List[Tuple[int, float]]]:
    """Trains a new model according to the chosen parameters.

    Args:
        model_type: the choice of model to train. See models/.
        model_init_params: model hyperparameters passed to initialize the model. See models/model_specification.py.
        dataset: list of TorchOmicsDataset's to train on. Can be of length two or three.
            If length two, the first and last datasets are treated as the train and test sets, respectively.
            If length three, the second dataset is treated as the validation set.
        optimizer_type: choice of optimizer
        epochs: maximum number of epochs
        learning_rate: learning rate hyperparameter
        batch_size: batch size for data iterator
        validate_step: number of epochs between evaluation of the validation set
        restarts: number of random models to train
        progressbar: whether to plot a progressbar tracking epochs
        print_lvl: display level. Higher integers correspond to more information printed.
        tensorboard_dir: output directory to put tensorboard results in
        device: device to train model on
        random_seed: set a random seed

    Returns:
        Five results: the trained model, two lists of predictions and labels, AUROC and Average Precision,
            a list of lists of train losses (per epoch), and the validation loss (as a list of tuples of [epoch, validation loss])
    """
    if random_seed is not None:
        set_random_seed(random_seed)

    params = ModelParameters(epochs, learning_rate, batch_size, validate_step, restarts)

    if len(dataset) == 3:
        train, val, test = dataset
        cross_validate = True
    elif len(dataset) == 2:
        train, test = dataset
        cross_validate = False
    else:
        raise ValueError(f'Passed datasets have unhandled length. Assumes training structure from lengths 2 or 3. Does not handle passed length: {len(dataset)}')

    batch_size = params.batch_size if params.batch_size > 0 else len(train)

    best_model, best_loss = None, np.inf
    best_train_losses, best_val_losses = None, None
    n_restarts = params.restarts if params.restarts >= 1 else 1
    for restart in range(n_restarts):
        tensorboard_descriptor = f'/restart_{restart}_{str(time.time()).replace(".","_")}'
        logger = SummaryWriter(log_dir=tensorboard_dir + tensorboard_descriptor) if tensorboard_dir is not None else None
        train_loss, val_loss = list(), list()

        model = model_type(**model_init_params)
        model.to(device)
        optimizer = optimizer_type(model.parameters(), lr=params.learning_rate)
        collate_fn = kwargs.get("collate_fn")
        resample_each_epoch = kwargs.get("resample_each_epoch", False)
        for epoch in tqdm(range(params.epochs), disable=(not progressbar)):
            if resample_each_epoch and hasattr(train, "resample"):
                train.resample()
            train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
            epoch_losses = _train_step(model, train_loader, optimizer, device, epoch, logger=logger, graph_soft_labels=graph_soft_labels)

            if print_lvl >= 3 and (epoch + 1) % print_step == 0:
                print(f'Epoch {epoch+1} with train loss {np.mean(epoch_losses)} (std: {np.mean(epoch_losses)})')

            if cross_validate and (epoch + 1) % params.validate_step == 0:
                if resample_each_epoch and hasattr(val, "resample"):
                    val.resample()
                val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
                preds, labs, loss = _validate_step(model, val_loader, device, epoch, logger=logger)
                val_loss.append((epoch+1, loss))
                if report_callback is not None:
                    val_auroc = roc_auc_score(labs, preds) if len(set(labs)) > 1 else 0.0
                    report_callback(epoch + 1, val_auroc, loss)
                if print_lvl >= 2:
                    print(f'CV (Epoch {epoch+1}) with cross-validation loss {loss} (AUROC: {roc_auc_score(labs, preds):.3f}, Avg. Prec.: {average_precision_score(labs, preds):.3f})')

            train_loss.append(epoch_losses)

        upd_cv = cross_validate and val_loss[-1][1] < best_loss
        upd_tr = not cross_validate and np.mean(train_loss[-1]) < best_loss
        #if np.mean(train_loss[-1]) < best_loss:
        if upd_cv or upd_tr:
            best_model, best_loss = model, np.mean(train_loss[-1])
            best_train_losses, best_val_losses = train_loss, val_loss

    model = best_model
    train_loss, val_loss = best_train_losses, best_val_losses

    if print_lvl >= 1 and cross_validate:
        if kwargs.get("resample_each_epoch", False) and hasattr(val, "resample"):
            val.resample()
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        preds, labs, loss = _validate_step(model, val_loader, device, epoch, logger=None)
        val_loss.append((epoch+1, loss))
        print(f'Final CV with cross-validation loss {loss} (AUROC: {roc_auc_score(labs, preds):.3f}, Avg. Prec.: {average_precision_score(labs, preds):.3f})')

    if kwargs.get("resample_each_epoch", False) and hasattr(test, "resample"):
        test.resample()
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    n_dropout_passes = kwargs.get("n_dropout_passes", 1)
    return_graph_level = kwargs.get("return_graph_level", False)
    preds, labs, test_aux = _test_step(model, test_loader, device, n_dropout_passes=n_dropout_passes, return_graph_level=return_graph_level)
    test_auroc = roc_auc_score(labs, preds) if len(set(labs)) > 1 else -1 # AUROC invalid where single class present.
    test_avg_prec = average_precision_score(labs, preds)
    if print_lvl >= 1:
        print(f'Model completed training. (AUROC: {test_auroc:.3f}, Avg. Prec.: {test_avg_prec:.3f})')

    if logger is not None:
        hparams_dct = {
                "learning_rate": params.learning_rate,
                "batch_size": batch_size,
                "epochs": params.epochs
                }

        results_dct = {
                "FINAL_train_loss": np.mean(train_loss[-1]),
                "FINAL_test_auroc": test_auroc,
                "FINAL_test_avg_prec": test_avg_prec,
                "FINAL_val_loss": val_loss[-1][1] if (cross_validate and val_loss) else -1,
                }

        logger.add_hparams(hparams_dct, results_dct)
    return model, (preds, labs, None, test_aux), (test_auroc, test_avg_prec), train_loss, val_loss

def _train_step(model, dataloader: DataLoader, optimizer: torch.optim,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"), epoch: int = -1, logger=None,
        graph_soft_labels: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Computes a single training epoch for the model
    A sub-routine used by train_model.

    Args:
        model: model currentlly being trained
        dataloader: a DataLoader object to iterate over
        optimizer: (initialized) optimizer
        device: device to train model on
        epoch: current epoch index
        logger: tensorboard logger to write values to, if necessary

    Returns:
        Array of losses for each batch within the epoch
    """
    losses = list()

    model.train()

    _preds, _labels = list(), list()
    for data in dataloader:
        data.to(device)
        out = model(data.x, data.edge_index, data.batch, data=data)
        logits = out[0] if isinstance(out, tuple) else out
        aux = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        labels = data.y.to(torch.float)

        loss = model.get_loss_function(logits, labels)
        graph_index = getattr(data, "graph_index", None)
        if getattr(model, "graph_loss_weight", 0.0) > 0 and graph_index is not None:
            preds_flat = logits.squeeze()
            if preds_flat.dim() == 0:
                preds_flat = preds_flat.unsqueeze(0)
            dim_size = int(graph_index.max().item()) + 1

            if aux is not None and "graph_logits" in aux:
                graph_preds = aux["graph_logits"].squeeze(1)
            elif getattr(model, "uncertainty_head", False) and aux is not None and "log_var" in aux:
                log_var = aux["log_var"].squeeze(1)
                w = 1.0 / (1.0 + torch.exp(log_var)).clamp(min=1e-8)
                graph_preds = torch.zeros(dim_size, device=logits.device, dtype=logits.dtype)
                for b in range(dim_size):
                    mask = graph_index == b
                    p = preds_flat[mask]
                    wb = w[mask]
                    graph_preds[b] = (p * wb).sum() / wb.sum()
            elif getattr(model, "aggregation_mode", "heuristic") == "dispersion_shrinkage":
                scale = getattr(model, "dispersion_scale", 1.0)
                graph_preds_list = []
                for b in range(dim_size):
                    mask = graph_index == b
                    p = preds_flat[mask]
                    mu = p.mean()
                    std = p.std().clamp(min=1e-8)
                    lam = torch.clamp(std / scale, 0.0, 1.0)
                    graph_preds_list.append((1.0 - lam) * mu)
                graph_preds = torch.stack(graph_preds_list, dim=0)
            elif getattr(model, "uncertainty_weighting", "none") == "heuristic":
                conf = 2 * torch.abs(torch.sigmoid(preds_flat) - 0.5)
                conf = torch.clamp(conf, min=1e-8)
                graph_preds_list = []
                for b in range(dim_size):
                    mask = graph_index == b
                    p = preds_flat[mask]
                    w = conf[mask]
                    graph_preds_list.append((p * w).sum() / w.sum())
                graph_preds = torch.stack(graph_preds_list, dim=0)
            else:
                graph_preds = global_mean_pool(preds_flat.unsqueeze(1), graph_index).squeeze(1)

            if graph_soft_labels is not None and getattr(data, "unique_graph_ids", None) is not None:
                graph_soft = torch.tensor(
                    [float(graph_soft_labels.get(str(gid), graph_soft_labels.get(gid, 0.5))) for gid in data.unique_graph_ids],
                    device=logits.device, dtype=logits.dtype
                )
            else:
                graph_soft = global_mean_pool(labels.unsqueeze(1), graph_index).squeeze(1)
            loss = loss + model.graph_loss_weight * F.binary_cross_entropy_with_logits(graph_preds, graph_soft)

            if getattr(model, "uncertainty_head", False) and aux is not None and "log_var" in aux:
                n_dropout_pass = 3
                logits_list = [logits]
                for _ in range(n_dropout_pass - 1):
                    out2 = model(data.x, data.edge_index, data.batch, data=data)
                    l2 = out2[0] if isinstance(out2, tuple) else out2
                    logits_list.append(l2)
                stack_logits = torch.stack([z.squeeze() for z in logits_list], dim=1)
                target_var = stack_logits.var(dim=1).clamp(min=1e-8)
                log_var = aux["log_var"].squeeze(1)
                loss = loss + 0.1 * F.mse_loss(torch.exp(log_var.clamp(-10, 10)), target_var + 1e-6)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        _preds.extend(torch.sigmoid(logits).cpu().detach().numpy().flatten())
        _labels.extend(data.y.cpu().detach().numpy().flatten())

        loss_val = loss.item()
        losses.append(loss_val)
        if logger is not None: logger.add_scalar("Loss/train", loss_val, epoch + 1)

    if logger is not None:
        _preds = np.round(np.array(_preds))
        _labels = np.array(_labels)
        logger.add_scalar("Accuracy/train", np.count_nonzero(_preds == _labels) / len(_labels), epoch+1)

    return np.array(losses)

def _test_step(model, dataloader: DataLoader,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        n_dropout_passes: int = 1, return_graph_level: bool = False) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    """Computes a single test evaluation for the model.

    Returns:
        predictions, labels, and optional aux dict with 'preds_var', 'graph_ids', 'graph_preds', 'graph_labels', 'preds_weights'.
    """
    predictions, labels = list(), list()
    aux_var, aux_graph_ids, aux_graph_preds, aux_graph_labels = list(), list(), list(), list()
    aux_weights = list()
    use_dropout_variance = n_dropout_passes > 1
    want_graph_level = return_graph_level and getattr(model, "subgraph_attention", False)
    want_weights = getattr(model, "uncertainty_head", False)

    if use_dropout_variance:
        model.train()
    else:
        model.eval()

    with torch.no_grad():
        for data in dataloader:
            data.to(device)
            if use_dropout_variance:
                logits_list = []
                for _ in range(n_dropout_passes):
                    out = model(data.x, data.edge_index, data.batch, data=data)
                    l = out[0] if isinstance(out, tuple) else out
                    logits_list.append(l.squeeze())
                stack_logits = torch.stack(logits_list, dim=1)
                preds_mean = stack_logits.mean(dim=1)
                preds_var = stack_logits.var(dim=1).clamp(min=1e-12)
                predictions.append(torch.sigmoid(preds_mean))
                labels.append(data.y)
                aux_var.append(preds_var.cpu().numpy())
            else:
                out = model(data.x, data.edge_index, data.batch, data=data)
                logits = out[0] if isinstance(out, tuple) else out
                preds = torch.sigmoid(logits)
                predictions.append(preds)
                labels.append(data.y)
                if want_graph_level and getattr(data, "graph_index", None) is not None and isinstance(out, tuple) and len(out) > 1 and "graph_logits" in out[1]:
                    gids = getattr(data, "unique_graph_ids", None)
                    if gids is not None:
                        g_logits = out[1]["graph_logits"].squeeze(1)
                        g_labels = torch.zeros(len(gids), device=logits.device, dtype=torch.long)
                        for i, g in enumerate(gids):
                            mask = data.graph_index == i
                            g_labels[i] = data.y[mask][0].long()
                        aux_graph_ids.extend(gids)
                        aux_graph_preds.append(torch.sigmoid(g_logits).cpu().numpy())
                        aux_graph_labels.append(g_labels.cpu().numpy())
                if want_weights and isinstance(out, tuple) and len(out) > 1 and "log_var" in out[1]:
                    w = 1.0 / (1.0 + torch.exp(out[1]["log_var"].squeeze(1)))
                    aux_weights.append(w.cpu().numpy())

    predictions = torch.squeeze(torch.cat(predictions)).cpu().numpy().flatten()
    labels = torch.cat(labels).cpu().numpy().flatten()
    aux_result = None
    if aux_var:
        aux_result = {"preds_var": np.concatenate(aux_var)}
    if aux_graph_ids:
        aux_result = aux_result or {}
        aux_result["graph_ids"] = aux_graph_ids
        aux_result["graph_preds"] = np.concatenate(aux_graph_preds)
        aux_result["graph_labels"] = np.concatenate(aux_graph_labels)
    if aux_weights:
        aux_result = aux_result or {}
        aux_result["preds_weights"] = np.concatenate(aux_weights)
    return predictions, labels, aux_result

def _validate_step(model, dataloader: DataLoader,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"), epoch: int = -1, logger=None) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes a single validation epoch for the model
    A sub-routine used by train_model.

    Args:
        model: model currentlly being trained
        dataloader: a DataLoader object to iterate over
        device: device to train model on
        epoch: current epoch index
        logger: tensorboard logger to write values to, if necessary

    Returns:
        A tuple with three values: two arrays comprising the predictions and labels and mean loss on the validation set
    """
    predictions, labels = list(), list()
    losses = list()

    with torch.no_grad():
        model.eval()

        for data in dataloader:
            data.to(device)
            out = model(data.x, data.edge_index, data.batch, data=data)
            logits = out[0] if isinstance(out, tuple) else out
            preds = model.predict(data.x, data.edge_index, data.batch, data=data)
            predictions.append(preds)
            labels.append(data.y)

            loss = model.get_loss_function(logits, data.y.to(torch.float))
            loss_val = loss.item()
            losses.append(loss_val)
            if logger is not None: logger.add_scalar("Loss/val", loss_val, epoch + 1)


    predictions = torch.squeeze(torch.cat(predictions)).cpu().numpy().flatten()
    labels = torch.cat(labels).cpu().numpy().flatten()

    if logger is not None:
        _preds = np.round(predictions)
        logger.add_scalar("Accuracy/val", np.count_nonzero(_preds == labels) / len(labels), epoch+1)

    return predictions, labels, np.mean(losses)
