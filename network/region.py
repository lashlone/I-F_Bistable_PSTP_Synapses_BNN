# MIT License
# Copyright (c) 2026 Vincent Lachapelle
# See LICENSE file for full license information.

"""
Region class module.
"""

import numpy as np

from collections import deque

from network.neuron import NeuronType

class Region:
    """Base Class for all region objects. Used to represent a group of neurons with the same dynamics."""
    name : str
    size : int
    type : NeuronType

    potentials : np.ndarray
    spike_timers : np.ndarray
    _vesicle_release_probabilities : np.ndarray
    _available_vesicles_fractions : np.ndarray
    states : np.ndarray

    def __init__(self, name: str, size: int, neuron_type: NeuronType) -> None:
        if not isinstance(name, str):
            raise TypeError(f"unsupported parameter type(s) for name: '{type(name).__name__}'")
        if not isinstance(size, int):
            raise TypeError(f"unsupported parameter type(s) for size: '{type(size).__name__}'")
        if not isinstance(neuron_type, NeuronType):
            raise TypeError(f"unsupported parameter type(s) for neuron_type: '{type(neuron_type).__name__}'")

        self.name = name
        self.size = size
        self.type = neuron_type

        self.potentials = np.full(size, self.type.MEMBRANE_NERST_POTENTIAL, dtype=np.float64)
        self.spike_timers = np.full(size, np.inf, dtype=np.float64)
        self._vesicle_release_probabilities = np.zeros(size, dtype=np.float64)
        self._available_vesicles_fractions = np.ones(size, dtype=np.float64)
        self.states = np.zeros(size, dtype=bool)

    def update(self, post_synaptic_current: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray,np.ndarray]:
        if not isinstance(post_synaptic_current, np.ndarray):
            raise TypeError(f"unsupported parameter type(s) for post_synaptic_current: '{type(post_synaptic_current).__name__}'")
        if not np.issubdtype(post_synaptic_current.dtype, np.floating):
            raise TypeError(f"unsupported dtype for post_synaptic_current: '{post_synaptic_current.dtype}'; expected a floating-point dtype.")
        if post_synaptic_current.shape != (self.size,):
            raise ValueError(f"post_synaptic_current must have shape ({self.size},), got {post_synaptic_current.shape}")
        if not isinstance(dt, float):
            raise TypeError(f"unsupported parameter type(s) for dt: '{type(dt).__name__}'")
        
        self._update_vesicles(dt)

        ### I&F dynamics update
        # Identify neurons currently spiking
        spiking = self.states.copy()

        # Update spike timers
        self.spike_timers += dt

        # Identify neurons whose spikes have ended
        ending = spiking & (self.spike_timers >= self.type.SPIKE_DURATION)

        self.states[ending] = False

        # Update membrane potential of inactive neurons
        inactive = ~spiking

        self.potentials[inactive] += (self.type.MEMBRANE_NERST_POTENTIAL - self.potentials[inactive] + self.type.MEMBRANE_RESISTANCE * post_synaptic_current[inactive]) * dt / self.type.MEMBRANE_TIME_CONSTANT

        # Identify neurons that reach the threshold
        triggering = inactive & (self.potentials >= self.type.SPIKE_THRESHOLD)

        return self._trigger(triggering, dt)

    def stimulate(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(dt, float):
            raise TypeError(f"unsupported parameter type(s) for dt: '{type(dt).__name__}'")
        
        self._update_vesicles(dt)

        # Forces a potential action to trigger in every neuron of the region
        triggering = np.ones(self.size, dtype=bool)

        return self._trigger(triggering, dt)

    def _update_vesicles(self, dt: float) -> None:
        # Update vesicle dynamics for all neurons
        self._vesicle_release_probabilities += -self._vesicle_release_probabilities * dt / self.type.VESICLE_FACILITATION_TIME_CONSTANT
        self._available_vesicles_fractions += (1.0 - self._available_vesicles_fractions) * dt / self.type.VESICLE_RECOVERY_TIME_CONSTANT

    def _trigger(self, triggering: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Update the I&F state and spike timers for triggered neurons
        self.states[triggering] = True
        self.spike_timers[triggering] = 0.0
        self.potentials[triggering] = self.type.MEMBRANE_VOLTAGE_RESET

        # Update vesicle release probabilities and available vesicles fractions for triggered neurons
        self._vesicle_release_probabilities[triggering] += self.type.VESICLE_RELEASE_PROBABILITY_INCREMENT * (1.0 - self._vesicle_release_probabilities[triggering])

        released_vesicles = np.zeros(self.size, dtype=np.float64)
        released_vesicles[triggering] = self._available_vesicles_fractions[triggering] * self._vesicle_release_probabilities[triggering]
        self._available_vesicles_fractions -= released_vesicles

        return self.potentials, self.spike_timers, triggering, released_vesicles

class EfferentRegion(Region):
    """This class extends the Region class to include a moving average of the normalised spike count, representing the region's efferent signal."""
    spike_history_size : int

    _spike_history : deque
    _spike_total : float

    normalised_average_spikes : float

    def __init__(self, name : str, size : int, neuron_type : NeuronType, spike_history_size : int = 50) -> None:
        if not isinstance(spike_history_size, int):
            raise TypeError(f"unsupported parameter type(s) for spike_history_size: '{type(spike_history_size).__name__}'")
        if spike_history_size <= 0:
            raise ValueError('spike_history_size must be positive')
        super().__init__(name, size, neuron_type)

        self.spike_history_size = spike_history_size
        self._spike_history = deque([0.0] * spike_history_size, maxlen=spike_history_size)
        self._spike_total = 0.0
        self.normalised_average_spikes = 0.0

    def _trigger(self, triggering: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        potentials, spike_timers, triggering, released_vesicles = super()._trigger(triggering, dt)

        self._adjust_moving_average(triggering, dt)

        return potentials, spike_timers, triggering, released_vesicles

    def _adjust_moving_average(self, triggering : np.ndarray, dt : float):
        normalised_spike_count = np.sum(triggering) / self.size
    
        self._spike_total -= self._spike_history[0]
        self._spike_history.append(normalised_spike_count)
        self._spike_total += normalised_spike_count

        self.normalised_average_spikes = float(self._spike_total / len(self._spike_history))
