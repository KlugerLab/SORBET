"""The interface of the graph models: what the training, prediction and reasoning code calls on a model.

The methods are marked abstract but not enforced (torch.nn.Module is not an ABC, so a subclass that leaves one out still
instantiates, and calling it raises NotImplementedError). The patch models (sorbet_sgc.PatchSorbet and subclasses)
implement all but get_subgraph_embedding (their instances are patches of a partition, not subgraphs); their forward /
predict also take the hierarchy keyword arguments of a HierarchicalGraphs batch (assign_1, patch_mass, pos, ...), and
get_loss_function is the graph loss only (PatchSorbet.loss adds the penalty).
"""
import torch
from abc import abstractmethod

from .model_specification import StructureSpecification

# This model structure is inspired by: https://github.com/AntixK/PyTorch-VAE

class BaseGraphModel(torch.nn.Module):
    """A graph classification model on torch_geometric batches (x, edge_index, batch); see module docstring
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """The training forward pass

        Args:
            x: cells x features (torch_geometric Data.x)
            edge_index: 2 x edges, both directions (Data.edge_index)
            batch: cell -> graph of the batch (Data.batch)

        Returns:
            The model output (the patch models: a dict of logits and intermediate tensors; see their forward_stats)
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Graph probabilities, without gradients (test data)

        Args:
            x, edge_index, batch: as forward

        Returns:
            Per graph of the batch, the probability of label 1
        """
        raise NotImplementedError

    @abstractmethod
    def get_loss_function(self, predictions: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
        """The training loss of a forward output

        Args:
            predictions: the output of forward
            labels: per graph labels
            **kwargs: model-specific arguments

        Returns:
            The loss (a scalar tensor)
        """
        raise NotImplementedError

    @abstractmethod
    def get_cell_embedding(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """The per-cell representation before pooling (cells x embedding; the same rows as x)

        Args:
            x, edge_index, batch: as forward
        """
        raise NotImplementedError

    @abstractmethod
    def get_subgraph_embedding(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """The representation after the last pooling step (the reasoning code passes the cell embedding as x)

        Args:
            x, edge_index, batch: as forward
        """
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_model_specification() -> StructureSpecification:
        """The model's hyperparameter specification (model_specification.py; the legacy hyperparameter search read it)
        """
        raise NotImplementedError
