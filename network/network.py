# MIT License
# Copyright (c) 2026 Vincent Lachapelle
# See LICENSE file for full license information.

"""
Network class module.
"""

from typing import Callable
from numpy.random import Generator

import numpy as np

from math import exp

from network import region
from network.exceptions import NetworkCommunicationError
from network.region import EfferentRegion, Region

class Network:
    """This class is used to represent the network in the simulation."""
    regions : dict[str, Region]
    timestep: float
    
    size : int
    regions_indexes : dict[str, tuple[int, int]]

    synapse_reverse_potentials : np.ndarray
    synaptic_current_decay_constants : np.ndarray
    synaptic_current_raise_constants : np.ndarray
    synaptic_current_normalization_constants : np.ndarray

    synaptic_current_decays : np.ndarray
    synaptic_current_raises : np.ndarray
    synaptic_current_factors : np.ndarray
    synaptic_currents : np.ndarray

    synaptic_target_connectivities : np.ndarray
    synaptic_connectivities : np.ndarray
    synaptic_conductances : np.ndarray

    max_number_synapses: np.ndarray
    potentiated_synapse_conductance: np.ndarray
    depressed_synapse_conductance: np.ndarray

    r1 : np.ndarray
    o1 : np.ndarray
    o2 : np.ndarray

    r1_decay : np.ndarray
    o1_decay : np.ndarray
    o2_decay : np.ndarray

    ltp_learning_rate: np.ndarray
    ltd_learning_rate: np.ndarray
    triplet_ltp_learning_rate: np.ndarray

    synapse_potentiation_time_constant: np.ndarray

    def __init__(
            self,
            regions: list[Region],
            regions_connectome: dict[str, dict[str, Callable[[int, int], np.ndarray]]],
            timestep: float
        ):
        
        if not isinstance(regions, list):
            raise TypeError(f"unsupported parameter type(s) for regions: '{type(regions).__name__}'")
        if regions == []:
            raise ValueError("regions can not be empty.")
        
        self.regions = {}
        self.timestep = float(timestep)

        self.size = 0
        self.regions_indexes = {}

        synapse_reverse_potentials_builder = []
        synaptic_current_decay_constants_builder = []
        synaptic_current_raise_constants_builder = []
        synptic_current_normalization_constants_builder = []

        max_number_synapses_builder = []
        potentiated_synapse_conductance_builder = []
        depressed_synapse_conductance_builder = []

        r1_decay_builder = []
        o1_decay_builder = []
        o2_decay_builder = []

        ltp_learning_rate_builder = []
        ltd_learning_rate_builder = []
        triplet_ltp_learning_rate_builder = []

        synapse_potentiation_time_constant_builder = []

        known_regions = set()
        for region in regions:
            if not isinstance(region, Region):
                raise TypeError(f"unsupported element type(s) for regions: '{type(region).__name__}'")
            if region.name in known_regions:
                raise ValueError(f"Duplicate region name: {region.name}")
            self.regions[region.name] = region
            known_regions.add(region.name)

            start_index = self.size
            end_index = start_index + region.size
            self.regions_indexes[region.name] = (start_index, end_index)

            synapse_reverse_potentials_builder.extend([region.type.SYNAPSE_REVERSE_POTENTIAL] * region.size)
            synaptic_current_decay_constants_builder.extend([exp(-self.timestep / region.type.POSTSYNAPTIC_CURRENT_DECAY)] * region.size)
            synaptic_current_raise_constants_builder.extend([exp(-self.timestep / region.type.POSTSYNAPTIC_CURRENT_RAISE)] * region.size)
            synptic_current_normalization_constants_builder.extend([region.type.get_postsynaptic_current_normalization()] * region.size)

            max_number_synapses_builder.extend([region.type.MAX_NUMBER_SYNAPSES] * region.size)
            potentiated_synapse_conductance_builder.extend([region.type.POTENTIATED_SYNAPSE_CONDUCTANCE] * region.size)
            depressed_synapse_conductance_builder.extend([region.type.DEPRESSED_SYNAPSE_CONDUCTANCE] * region.size)

            r1_decay_builder.extend([exp(-self.timestep / region.type.LTP_TIME_CONSTANT)] * region.size)
            o1_decay_builder.extend([exp(-self.timestep / region.type.LTD_TIME_CONSTANT)] * region.size)
            o2_decay_builder.extend([exp(-self.timestep / region.type.TRIPLET_LTP_TIME_CONSTANT)] * region.size)

            ltp_learning_rate_builder.extend([region.type.LTP_LEARNING_RATE] * region.size)
            ltd_learning_rate_builder.extend([region.type.LTD_LEARNING_RATE] * region.size)
            triplet_ltp_learning_rate_builder.extend([region.type.TRIPLET_LTP_LEARNING_RATE] * region.size)

            synapse_potentiation_time_constant_builder.extend([region.type.SYNAPSE_POTENTIATION_TIME_CONSTANT] * region.size)

            self.size += region.size

        self.synapse_reverse_potentials = np.array(synapse_reverse_potentials_builder)[None, :]
        self.synaptic_current_decay_constants = np.array(synaptic_current_decay_constants_builder)[:, None]
        self.synaptic_current_raise_constants = np.array(synaptic_current_raise_constants_builder)[:, None]
        self.synaptic_current_normalization_constants = np.array(synptic_current_normalization_constants_builder)[:, None]

        self.max_number_synapses = np.array(max_number_synapses_builder)[:, None]
        self.potentiated_synapse_conductance = np.array(potentiated_synapse_conductance_builder)[:, None]
        self.depressed_synapse_conductance = np.array(depressed_synapse_conductance_builder)[:, None]

        self.r1_decay = np.array(r1_decay_builder)
        self.o1_decay = np.array(o1_decay_builder)
        self.o2_decay = np.array(o2_decay_builder)

        self.ltp_learning_rate = np.array(ltp_learning_rate_builder)
        self.ltd_learning_rate = np.array(ltd_learning_rate_builder)
        self.triplet_ltp_learning_rate = np.array(triplet_ltp_learning_rate_builder)

        self.synapse_potentiation_time_constant = np.array(synapse_potentiation_time_constant_builder)[None, :]

        if not isinstance(regions_connectome, dict):
            raise TypeError(f"unsupported parameter type(s) for region_connectome: '{type(regions_connectome).__name__}'")
        referenced_regions = set([str(region) for region in regions_connectome.keys()])
        referenced_regions.union(set([str(region) for region_list in regions_connectome.values() for region in region_list.keys()]))
        unknown_regions = referenced_regions - known_regions
        if not unknown_regions == set():
            raise ValueError(f"unknown regions where used in the network's connectome's definition: {unknown_regions}")
        
        connectivity_builder = []
        for source_region in regions:
            source_region_connectivity_builder = []
            for target_region in regions:
                if source_region.name in regions_connectome.keys() and target_region.name in regions_connectome[source_region.name].keys():
                    source_region_connectivity_builder.append(regions_connectome[source_region.name][target_region.name](source_region.size, target_region.size))
                else:
                    source_region_connectivity_builder.append(np.full((source_region.size, target_region.size), np.nan))
            connectivity_builder.append(np.concatenate(source_region_connectivity_builder, axis=1))
        self.synaptic_target_connectivities = np.concatenate(connectivity_builder, axis=0)
        self.synaptic_connectivities = self.synaptic_target_connectivities.copy()

        self._update_conductances()
        
        self.synaptic_current_decays = np.zeros((self.size, self.size), dtype=np.float64)
        self.synaptic_current_raises = np.zeros((self.size, self.size), dtype=np.float64)
        self.synaptic_current_factors = np.zeros((self.size, self.size), dtype=np.float64)
        self.synaptic_currents = np.zeros((self.size, self.size), dtype=np.float64)

        self.r1 = np.zeros(self.size, dtype=np.float64)
        self.o1 = np.zeros(self.size, dtype=np.float64)
        self.o2 = np.zeros(self.size, dtype=np.float64)

    def update(self, stimulated_regions: list[str] = [], injected_currents: dict[str, float] = {}) -> None:
        # Update each region individually and build the triggering neurons and released vesicles vector for the whole network
        neurons_potential_builder = []
        spike_timers_builder = []
        triggering_neurons_builder = []
        released_vesicles_builder = []

        for region in self.regions.values():
            if region.name in stimulated_regions:
                neuron_potential, spike_timers, triggering, released_vesicles = region.stimulate(self.timestep)
            else:
                injected_current = injected_currents.get(region.name, 0.0)
                start_index, end_index = self.regions_indexes[region.name]
                neuron_potential, spike_timers, triggering, released_vesicles = region.update(np.sum(self.synaptic_currents[:, start_index:end_index], axis=0) + injected_current, self.timestep)
            neurons_potential_builder.extend(neuron_potential)
            spike_timers_builder.extend(spike_timers)
            triggering_neurons_builder.extend(triggering)
            released_vesicles_builder.extend(released_vesicles)

        neurons_potential = np.array(neurons_potential_builder)[None, :]
        spike_timers = np.array(spike_timers_builder)
        triggering_neurons = np.flatnonzero(np.array(triggering_neurons_builder, dtype=int))
        released_vesicles = np.array(released_vesicles_builder)[:, None]

        self._update_synaptic_currents(neurons_potential, released_vesicles)
        self._update_stdp(triggering_neurons)
        self._relax_connectivities()
        self._update_conductances()

    def get_motor_signal(self, accessed_regions: tuple[str]) -> list[float]:
        """Returns the average potential of action triggered during the last `self.state_history` iterations in an accessed region, normalized by its number of neurons."""
        motor_signal = []
        for region_name in accessed_regions:
            if not isinstance(region_name, str):
                raise TypeError(f"unsupported parameter type(s) for accessed_regions' element: '{type(region_name).__name__}'")
            if not region_name in self.regions.keys():
                raise NetworkCommunicationError(f"unknown region '{region_name}'", faulty_regions=(region_name,))
            
            accessed_region = self.regions[region_name]
            if not isinstance(accessed_region, EfferentRegion):
                raise NetworkCommunicationError(f"region '{region_name}' is not an efferent region", faulty_regions=(region_name,))
            
            motor_signal.append(self.regions[region_name].normalised_average_spikes)
        
        return motor_signal

    def reward(self, generator: Generator) -> None:
        pass

    def punish(self, generator: Generator) -> None:
        pass

    def _update_synaptic_currents(self, neurons_potential: np.ndarray, released_vesicles: np.ndarray) -> None:
        # Update the synaptic currents in the network
        self.synaptic_current_decays *= self.synaptic_current_decay_constants
        self.synaptic_current_raises *= self.synaptic_current_raise_constants
        
        released_vesicles_generated_effets = self.synaptic_current_normalization_constants * released_vesicles
        self.synaptic_current_decays += released_vesicles_generated_effets
        self.synaptic_current_raises += released_vesicles_generated_effets

        self.synaptic_current_factors = self.synaptic_current_decays - self.synaptic_current_raises
        self.synaptic_currents = self.synaptic_conductances * (self.synaptic_current_factors * (self.synapse_reverse_potentials - neurons_potential) / 1000.0)

    def _update_stdp(self, triggering_neurons: np.ndarray) -> None:
        # Update the decay of the spike traces
        self.r1 *= self.r1_decay
        self.o1 *= self.o1_decay
        self.o2 *= self.o2_decay

        if triggering_neurons.size == 0:
            return

        # Save the previous target connectivities
        previous_connectivities_rows = self.synaptic_target_connectivities[triggering_neurons, :].copy()
        previous_connectivities_columns = self.synaptic_target_connectivities[:, triggering_neurons].copy()

        # Compute the pair-based depression factor
        depression_factor = self.ltd_learning_rate[None, :] * self.o1[None, :]

        # Compute the triplet-based potentiation factor
        triplet_factor = self.triplet_ltp_learning_rate[triggering_neurons] * self.o2[triggering_neurons]
        potentiation_factor = self.r1[:, None] * (self.ltp_learning_rate[:, None] + triplet_factor[None, :])

        # Clip the depression and potentiation factors to ensure they are within the range [0, 1]
        depression_factor = np.clip(depression_factor, 0.0, 1.0)
        potentiation_factor = np.clip(potentiation_factor, 0.0, 1.0)

        # Update the synaptic target connectivities based on the computed factors
        self.synaptic_target_connectivities[triggering_neurons, :] -= previous_connectivities_rows * depression_factor
        self.synaptic_target_connectivities[:, triggering_neurons] += (1.0 - previous_connectivities_columns) * potentiation_factor

        # Register the newly generated action potentials
        self.r1[triggering_neurons] += 1.0
        self.o1[triggering_neurons] += 1.0
        self.o2[triggering_neurons] += 1.0

    def _relax_connectivities(self) -> None:
        # Update the synaptic connectivities with a time delay
        self.synaptic_connectivities -= (self.synaptic_connectivities - self.synaptic_target_connectivities) * self.timestep / self.synapse_potentiation_time_constant

    def _update_conductances(self) -> None:
        # Update the synaptic conductances based on the updated synaptic connectivities
        self.synaptic_conductances = self.max_number_synapses * (self.synaptic_connectivities * (self.potentiated_synapse_conductance - self.depressed_synapse_conductance) + self.depressed_synapse_conductance)
        self.synaptic_conductances[np.isnan(self.synaptic_conductances)] = 0.0
