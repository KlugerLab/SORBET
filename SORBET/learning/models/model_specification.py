"""Dataclass for hyperparameter specification, per model. 
"""
from typing import List, Dict, Union
from dataclasses import dataclass

@dataclass 
class StructureSpecification:
    """Dataclass used to specify what parameters are optimizable for a given model.
    Necessary for the hyperparameter optimization functions used in training.

    See specific models for examples of implementation.
    
    Serializable parameters are those which may come in series of parameters. These parameters
        all define layers in a network and, specifically, the depth and width of a specific part
        of the network. 

    Non-serializable parameters are single parameters, which may be set by a single sample. An 
        example would be a learning rate or a dropout value. Additional information must typically
        be passed to define the type of samples that might be drawn (e.g., float from a log-range).
    
    The legacy hyperparameter search (archive/sorbet_legacy/SORBET/learning/hyperparameter_optimization*.py) parsed
        them; the current models keep a specification for the interface only (sorbet_sgc.py).

    Attributes:
        model_serializable_parameters: a list of lists of serializable parameters.
        model_non_serializable_parameters: a list of lists of non serializable parameters
        model_input_specifier: string to specify which argument sets the input size
        random_seed_specifier: string to specify which model argument sets a random seed

    """
    model_serializable_parameters: List[List[Union[bool, str, int]]]
    model_non_serializable_parameters: List[List[Union[bool, str, int]]]
    model_input_specifier: str = "in_channel"
    random_seed_specifier: str = "random_seed" 
