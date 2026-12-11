"""
This module is used to validate the implementation of the leaky integrate-and-fire model.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from network.network import Network
from network.neuron import NeuronType
from network.region import Region
from utils import save_figure

# Simulation parameters
TIMESTEP = 0.0001
DURATION = 0.8

def main():
    # Create a single neuron
    neuron_type = NeuronType()
    region = Region("A", 1, neuron_type)

    # Extract membrane constants
    V_REST = neuron_type.MEMBRANE_NERST_POTENTIAL
    V_RESET = neuron_type.MEMBRANE_VOLTAGE_RESET
    V_THRESHOLD = neuron_type.SPIKE_THRESHOLD

    R_M = neuron_type.MEMBRANE_RESISTANCE
    TAU_M = neuron_type.MEMBRANE_TIME_CONSTANT
    T_SPIKE = neuron_type.SPIKE_DURATION

    RHEOBASE = (V_THRESHOLD - V_REST) / R_M

    # Create a network without synaptic connections
    network = Network(
        regions=[region],
        regions_connectome={},
        timestep=TIMESTEP,
    )

    assert np.allclose(network.synaptic_conductances, 0.0)

    # Define the stimulation protocol
    def get_injected_current(t: float) -> float:
        """Returns the injected current in nA."""

        if 0.1 <= t < 0.2:
            return 0.4 * RHEOBASE

        if 0.3 <= t < 0.4:
            return -0.4 * RHEOBASE

        if 0.5 <= t < 0.6:
            return 1.2 * RHEOBASE

        if 0.6 <= t < 0.7:
            return 1.6 * RHEOBASE

        return 0.0


    # Initialize simulation history
    nb_steps = round(DURATION / TIMESTEP)
    time = np.arange(nb_steps + 1) * TIMESTEP

    potentials = np.zeros(nb_steps + 1)
    injected_currents = np.zeros(nb_steps + 1)
    synaptic_currents = np.zeros(nb_steps + 1)
    states = np.zeros(nb_steps + 1, dtype=bool)

    spike_times = []

    # Record initial state
    potentials[0] = region.potentials[0]

    # Run the simulation
    for i in range(1, nb_steps + 1):

        injected_current = get_injected_current(time[i - 1])

        network.update(
            injected_currents={"A": injected_current}
        )

        # Record the state of the neuron
        potentials[i] = region.potentials[0]
        injected_currents[i - 1] = injected_current
        synaptic_currents[i] = network.synaptic_currents[0, 0]
        states[i] = region.states[0]

        # Detect the beginning of an action potential
        if states[i] and not states[i - 1]:
            spike_times.append(time[i])

    injected_currents[-1] = get_injected_current(time[-1])
    spike_times = np.array(spike_times)

    # Verify the absence of synaptic transmission
    assert np.allclose(synaptic_currents, 0.0)

    print(f"Rheobase current: {RHEOBASE:.3f} nA")
    print(f"Number of spikes: {len(spike_times)}")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(13, 8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 2, 1]},
    )

    # Membrane potential
    axes[0].plot(
        time * 1000,
        potentials,
        label="Membrane potential",
    )

    axes[0].axhline(
        V_THRESHOLD,
        color="red",
        linestyle="--",
        label="Spike threshold",
    )

    axes[0].axhline(
        V_REST,
        color="gray",
        linestyle="--",
        label="Resting potential",
    )

    axes[0].set_ylabel("Potential (mV)")
    axes[0].set_title("Leaky integrate-and-fire model")
    axes[0].legend(loc="lower right")

    # Injected current
    axes[1].step(
        time * 1000,
        injected_currents,
        where="post",
        label="Injected current",
    )

    axes[1].plot(
        time * 1000,
        synaptic_currents,
        linestyle="--",
        label="Synaptic current",
    )

    axes[1].axhline(
        RHEOBASE,
        color="red",
        linestyle=":",
        label="Rheobase",
    )

    axes[1].set_ylabel("Current (nA)")
    axes[1].set_title("Input current")
    axes[1].legend()

    # Spike raster
    axes[2].eventplot(
        spike_times * 1000,
        colors="black",
        lineoffsets=0.5,
        linelengths=0.8,
    )

    axes[2].set_yticks([])
    axes[2].set_title("Spiking activity")
    axes[2].set_xlabel("Time (ms)")


    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xlim(0, DURATION * 1000)

    save_figure(fig, "I&F_model_validation", show=True)


    def analytical_potential(t: np.ndarray, initial_potential: float, injected_current: float) -> np.ndarray:
        """Returns the analytical subthreshold membrane potential."""
        equilibrium = V_REST + R_M * injected_current
        return (equilibrium + (initial_potential - equilibrium) * np.exp(-t / TAU_M))

    # Validate subthreshold responses
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        constrained_layout=True,
    )

    for ax, start, end in zip(axes, [0.1, 0.3], [0.2, 0.4]):
        start_index = round(start / TIMESTEP)
        end_index = round(end / TIMESTEP)

        interval = slice(start_index, end_index + 1)

        local_time = time[interval] - time[start_index]
        current = injected_currents[start_index]

        expected = analytical_potential(
            local_time,
            potentials[start_index],
            current,
        )

        observed = potentials[interval]
        error = observed - expected

        rmse = np.sqrt(np.mean(error**2))
        max_error = np.max(np.abs(error))

        print(f"\nInjected current: {current:.3f} nA")
        print(f"Maximum error: {max_error:.6f} mV")
        print(f"RMSE: {rmse:.6f} mV")

        ax.plot(
            local_time * 1000,
            observed,
            label="Numerical",
        )

        ax.plot(
            local_time * 1000,
            expected,
            linestyle="--",
            label="Analytical",
        )

        ax.set_title(f"Injected current: {current:.2f} nA")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Potential (mV)")
        ax.legend()
        ax.grid(alpha=0.2)

    save_figure(fig, "I&F_model_analytic_membrane_potentials", show=True)


    def theoretical_firing_frequency(injected_current: float) -> float:
        """Returns the theoretical steady-state firing rate in Hz."""

        equilibrium = V_REST + R_M * injected_current

        if equilibrium <= V_THRESHOLD:
            return 0.0

        integration_time = TAU_M * np.log((equilibrium - V_RESET) / (equilibrium - V_THRESHOLD))

        return 1.0 / (T_SPIKE + integration_time)


    # Compare theoretical and numerical firing frequencies
    for start, end in [(0.5, 0.6), (0.6, 0.7)]:

        current = get_injected_current(start)

        selected_spikes = spike_times[(spike_times > start) & (spike_times < end)]

        if len(selected_spikes) < 2:
            continue

        measured = 1.0 / np.mean(np.diff(selected_spikes))
        expected = theoretical_firing_frequency(current)

        relative_error = abs(measured - expected) / expected

        print(f"\nInjected current: {current:.3f} nA")
        print(f"Theoretical frequency: {expected:.2f} Hz")
        print(f"Measured frequency: {measured:.2f} Hz")
        print(f"Relative error: {100 * relative_error:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the potential variation of a leaky I&F neuron."
    )

    arguments = parser.parse_args()

    main()