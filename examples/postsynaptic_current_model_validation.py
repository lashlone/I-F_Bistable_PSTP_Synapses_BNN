"""
This module is used to validate the implementation of the postsynaptic current model.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from network.network import Network
from network.neuron import NeuronType
from network.region import Region
from network.graph_generation import constant_weight
from utils import save_figure

# Simulation parameters
TIMESTEP = 0.0001
DURATION = 2.0

STIMULATION_TIMES = [0.1, 0.5, 0.55, 0.6, 0.65, 1.5]

def main():
    # Create two regions containing one neuron each
    region_a = Region("A", 1, NeuronType())
    region_b = Region("B", 1, NeuronType())

    # Define the initial connectivity between the regions
    regions_connectome = {"A": {"B": constant_weight(0.5)}}

    # Create the network
    network = Network(
        regions=[region_a, region_b],
        regions_connectome=regions_connectome,
        timestep=TIMESTEP,
    )

    # Initialize simulation history
    nb_steps = round(DURATION / TIMESTEP)
    time = np.arange(nb_steps + 1) * TIMESTEP

    potentials = np.zeros((nb_steps + 1, 2))
    currents = np.zeros((nb_steps + 1, 2))
    spikes = np.zeros((nb_steps + 1, 2), dtype=bool)

    release_probabilities = np.zeros(nb_steps + 1)
    available_vesicles = np.zeros(nb_steps + 1)
    conductances = np.zeros(nb_steps + 1)

    def record_state(i: int) -> None:
        """Record the current state of the network."""
        potentials[i] = [
            region_a.potentials[0],
            region_b.potentials[0],
        ]

        currents[i] = np.sum(network.synaptic_currents, axis=0)

        spikes[i] = [
            region_a.states[0],
            region_b.states[0],
        ]

        release_probabilities[i] = (
            region_a._vesicle_release_probabilities[0]
        )

        available_vesicles[i] = (
            region_a._available_vesicles_fractions[0]
        )

        conductances[i] = network.synaptic_conductances[0, 1]


    # Convert stimulation times into simulation steps
    stimulation_steps = {
        round(t / TIMESTEP) for t in STIMULATION_TIMES
    }


    # Run the simulation
    record_state(0)

    for i in range(1, nb_steps + 1):

        stimulated_regions = (
            ["A"] if i in stimulation_steps else []
        )

        network.update(stimulated_regions)

        record_state(i)

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 12),
        sharex=True,
        constrained_layout=True,
    )

    # Vesicle release probability
    axes[0].plot(time, release_probabilities)
    axes[0].set_ylabel("Probability")
    axes[0].set_title("Presynaptic vesicle release probability")


    # Available vesicles
    axes[1].plot(time, available_vesicles)
    axes[1].set_ylabel("Available fraction")
    axes[1].set_title("Presynaptic vesicle availability")


    # Postsynaptic currents
    axes[2].plot(time, currents[:, 1])
    axes[2].set_ylabel("Current (nA)")
    axes[2].set_title("Postsynaptic currents")

    
    # Membrane potentials
    axes[3].plot(time, potentials[:, 1])
    axes[3].set_ylabel("Potential (mV)")
    axes[3].set_title("Postsynaptic membrane potential")


    # Display stimulation times on every subplot
    for ax in axes:
        for t in STIMULATION_TIMES:
            ax.axvline(
                t,
                color="gray",
                linestyle=":",
                alpha=0.4,
            )

        ax.grid(alpha=0.2)
        ax.set_xlim(0, DURATION)

    save_figure(fig, "postsynaptic_current_model_validation")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the generated current and the effect of short-term facilitation and depression."
    )

    arguments = parser.parse_args()

    main()