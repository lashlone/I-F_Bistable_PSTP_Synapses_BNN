# MIT License
# Copyright (c) 2026 Vincent Lachapelle
# See LICENSE file for full license information.

"""
NeuronType class module.
"""

from __future__ import annotations

from math import exp, log

class NeuronType:
    """This class defines the constants for a specific type of neuron. It is used to create Region objects with specific dynamics."""
    MEMBRANE_NERST_POTENTIAL : float = -70.0                # mV
    MEMBRANE_RESISTANCE : float = 45.45                     # MOhms
    MEMBRANE_TIME_CONSTANT : float = 0.010                  # s
    SPIKE_THRESHOLD : float = -45.0                         # mV
    SPIKE_DURATION : float = 0.002                          # s
    MEMBRANE_VOLTAGE_RESET : float = -70.0                  # mV 
    SYNAPSE_REVERSE_POTENTIAL : float = 0.0                 # mV
    POSTSYNAPTIC_CURRENT_DECAY : float = 0.00276            # s
    POSTSYNAPTIC_CURRENT_RAISE : float = 0.00032            # s
    VESICLE_RECOVERY_TIME_CONSTANT : float = 0.671          # s
    VESICLE_RELEASE_PROBABILITY_INCREMENT : float = 0.5     # --
    VESICLE_FACILITATION_TIME_CONSTANT : float = 0.017      # s
    POTENTIATED_SYNAPSE_CONDUCTANCE: float = 0.48           # nS
    DEPRESSED_SYNAPSE_CONDUCTANCE: float = 0.005            # nS
    LTP_TIME_CONSTANT: float = 0.0168                       # s
    LTP_LEARNING_RATE: float = 0.0                          # --
    LTD_TIME_CONSTANT: float = 0.00826477                   # s
    LTD_LEARNING_RATE: float = 0.0337                       # --
    TRIPLET_LTP_TIME_CONSTANT: float = 0.05638234           # s
    TRIPLET_LTP_LEARNING_RATE: float = 0.0165746            # --
    MAX_NUMBER_SYNAPSES: float = 10.0                       # --
    SYNAPSE_POTENTIATION_TIME_CONSTANT: float = 0.5         # s

    def __init__(self, **kwargs) -> None:
        self.set_constants(**kwargs)

    def __repr__(self) -> str:
        """NeuronType object's representation."""
        filtered_attributes = {key: value for key, value in self._get_all_constants().items() if not key.startswith('_')}
        return f"{self.__class__.__name__}({', '.join(f'{key}={repr(value)}' for key, value in filtered_attributes.items())})"
    
    def __str__(self) -> str:
        """NeuronType object's string representation for testing purposes."""        
        return f"{self.__class__.__name__}({self._get_all_constants()})"

    def copy(self) -> NeuronType:
        """Returns a copy of the object as a new instance of the same class."""
        return self.__class__(**self._get_all_constants())
        
    def set_constants(self, **kwargs) -> None:
        for name, value in kwargs.items():
            constant_name = name.upper()

            if constant_name not in NeuronType.__annotations__:
                raise ValueError(f"Unknown constant: {constant_name}")

            if not isinstance(value, float):
                raise TypeError(f"unsupported parameter type(s) for {constant_name}: '{type(value).__name__}'")

            setattr(self, constant_name, value)

    def _get_all_constants(self) -> dict[str, float]:
        """Returns all effective constants of the neuron type."""
        return { name: getattr(self, name) for name in NeuronType.__annotations__ }

    def get_postsynaptic_current_normalization(self) -> float:
        """Returns the normalization factor for the postsynaptic current based on the neuron's constants."""
        if not 0 < self.POSTSYNAPTIC_CURRENT_RAISE < self.POSTSYNAPTIC_CURRENT_DECAY:
            raise ValueError(
                "The postsynaptic current raise time constant must be positive and less than the decay time constant."
            )

        t_peak = (
            self.POSTSYNAPTIC_CURRENT_RAISE * self.POSTSYNAPTIC_CURRENT_DECAY
            / (self.POSTSYNAPTIC_CURRENT_DECAY - self.POSTSYNAPTIC_CURRENT_RAISE)
            * log(self.POSTSYNAPTIC_CURRENT_DECAY / self.POSTSYNAPTIC_CURRENT_RAISE)
        )

        return 1.0 / (exp(-t_peak / self.POSTSYNAPTIC_CURRENT_DECAY) - exp(-t_peak / self.POSTSYNAPTIC_CURRENT_RAISE))