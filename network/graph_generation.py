"""
Graph generation module. This module contains functions used to generate edges' weights in a graph under different conditions.
"""

from typing import Callable
from numpy.typing import NDArray

import numpy as np
from numpy.random import Generator

def constant_weight(weight: float) -> Callable[[int, int], NDArray[np.float32]]:
    """
    Generator function for constant weighted edges from a source to a target region of a graph.
        - weight : Floating value representing the weight.
    """
    weight = float(weight)
    if not 0.0 < weight < 1.0:
        raise ValueError(f"The weight should be between 0.0 and 1.0, not {weight}.")

    def graph_generation_fn(source_region_size: int, target_region_size: int) -> NDArray[np.float32]:
        return np.full((source_region_size, target_region_size), weight, dtype=np.float32)
    return graph_generation_fn

def self_referring_constant_weight(weight: float) -> Callable[[int, int], NDArray[np.float32]]:
    """
    Generator function for constant weight edges within the same region of a graph.
        - weight : Floating value representing the weight.
    """
    weight = float(weight)
    if not 0.0 < weight < 1.0:
        raise ValueError(f"The weight should be between 0.0 and 1.0, not {weight}.")

    def graph_generation_fn(source_region_size: int, target_region_size: int) -> NDArray[np.float32]:
        if source_region_size != target_region_size:
            raise ValueError("Since the region is referring to itself, both sizes should be equal.")
        
        conformation = np.full((source_region_size, target_region_size), weight, dtype=np.float32)
        np.fill_diagonal(conformation, 0.0)
        return conformation
    return graph_generation_fn

def fixed_average_weight(average_weight: float, generator: Generator) -> Callable[[int, int], NDArray[np.float32]]:
    """
    Generator function for fixed average weighted edges from a source to a target region of a graph.
        - average_weight : Floating value representing the average weight.
        - generator : Generator object used when generating random numbers.
    """
    if not isinstance(generator, Generator):
        raise TypeError(f"unsupported parameter type(s) for generator: '{type(generator).__name__}'")
    average_weight = float(average_weight)
    if not 0.0 < average_weight < 1.0:
        raise ValueError(f"The average weight should be between 0.0 and 1.0, not {average_weight}.")

    def graph_generation_fn(source_region_size: int, target_region_size: int) -> NDArray[np.float32]:
        conformation = generator.uniform(size=(source_region_size, target_region_size))
        current_average = conformation.mean(axis=1, keepdims=True)
        corrected_conformation = (average_weight/current_average) * conformation
        clipped_conformation = np.clip(corrected_conformation, 0.0, 1.0)
        return clipped_conformation.astype(np.float32)
    return graph_generation_fn

def self_referring_fixed_average_weight(average_weight: float, generator: Generator) -> Callable[[int, int], NDArray[np.float32]]:
    """
    Generator function for fixed average weight edges within the same region of a graph.
        - average_weight : Floating value representing the average weight.
        - generator : Generator object used when generating random numbers.
    """
    if not isinstance(generator, Generator):
        raise TypeError(f"unsupported parameter type(s) for generator: '{type(generator).__name__}'")
    average_weight = float(average_weight)
    if not 0.0 < average_weight < 1.0:
        raise ValueError(f"The average weight should be between 0.0 and 1.0, not {average_weight}.")
    
    def graph_generation_fn(source_region_size: int, target_region_size: int) -> NDArray[np.float32]:
        if source_region_size != target_region_size:
            raise ValueError("Since the region is referring to itself, both sizes should be equal.")
        
        conformation = generator.uniform(size=(source_region_size, target_region_size))
        np.fill_diagonal(conformation, np.nan)
        current_average = np.nanmean(conformation, axis=1, keepdims=True)
        corrected_conformation = (average_weight/current_average) * conformation
        clipped_conformation = np.clip(corrected_conformation, 0.0, 1.0)
        return clipped_conformation.astype(np.float32)
    return graph_generation_fn