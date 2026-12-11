"""
This module is used to validate the implementation of the spike-timing-dependent plasticity model.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

from network.network import Network
from network.neuron import NeuronType
from network.region import Region
from network.graph_generation import constant_weight
from utils import save_data, save_figure

TIMESTEP = 0.0001

NB_PAIRS = 60
NB_JITTER_TRIALS = 100

PAIR_DELAY = 0.010
JITTER_AMPLITUDE = 0.015

INITIAL_CONNECTIVITY = 0.5

FREQUENCIES = np.concatenate(([0.1, 0.5, 1.0], np.arange(2.0, 51.0, 1.0)))

RNG = np.random.default_rng(2206192)

def create_network() -> Network:
    """Creates a network containing a single plastic synapse."""
    neuron_type = NeuronType(
        MAX_NUMBER_SYNAPSES=1.0,
        POTENTIATED_SYNAPSE_CONDUCTANCE=2.0,
        DEPRESSED_SYNAPSE_CONDUCTANCE=0.0,
    )

    regions = [Region("A", 1, neuron_type), Region("B", 1, neuron_type)]

    regions_connectome = {"A": {"B": constant_weight(INITIAL_CONNECTIVITY)}}

    return Network(
        regions=regions,
        regions_connectome=regions_connectome,
        timestep=TIMESTEP,
    )

def generate_spike_trains(frequency: float, protocol: str, rng: np.random.Generator = RNG) -> tuple[np.ndarray, np.ndarray]:
    """Generates presynaptic and postsynaptic spike times."""
    pair_times = np.arange(NB_PAIRS) / frequency

    if protocol == "pre-post":
        pre_spikes = pair_times
        post_spikes = pair_times + PAIR_DELAY

    elif protocol == "post-pre":
        pre_spikes = pair_times + PAIR_DELAY
        post_spikes = pair_times

    elif protocol == "jittered":
        pre_jitter = rng.uniform(-JITTER_AMPLITUDE, JITTER_AMPLITUDE, size=NB_PAIRS)
        relative_jitter = rng.uniform(-JITTER_AMPLITUDE, JITTER_AMPLITUDE, size=NB_PAIRS)

        pre_spikes = pair_times + pre_jitter
        post_spikes = pre_spikes + relative_jitter

    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    # Shift both spike trains to avoid negative times
    first_spike = min(np.min(pre_spikes), np.min(post_spikes))

    pre_spikes = np.sort(pre_spikes - first_spike)
    post_spikes = np.sort(post_spikes - first_spike)

    return pre_spikes, post_spikes

def advance_stdp(network: Network, nb_steps: int) -> None:
    """Advances the spike traces without generating spikes."""
    network.r1 *= network.r1_decay ** nb_steps
    network.o1 *= network.o1_decay ** nb_steps
    network.o2 *= network.o2_decay ** nb_steps

def simulate_stdp(frequency: float, protocol: str) -> float:
    """Returns the normalized synaptic strength after stimulation."""
    network = create_network()

    initial_conductance = (network.synaptic_conductances[0, 1])

    pre_spikes, post_spikes = generate_spike_trains(frequency, protocol)

    # Convert spike times to discrete simulation steps
    pre_steps = np.rint(pre_spikes / TIMESTEP).astype(int)
    post_steps = np.rint(post_spikes / TIMESTEP).astype(int)

    # Associate each spike with its neuron index
    spike_steps = np.concatenate((pre_steps, post_steps))
    spike_neurons = np.concatenate((np.zeros(NB_PAIRS, dtype=int), np.ones(NB_PAIRS, dtype=int)))

    # Sort all spikes chronologically
    order = np.argsort(spike_steps)

    spike_steps = spike_steps[order]
    spike_neurons = spike_neurons[order]

    previous_step = -1
    i = 0

    while i < len(spike_steps):
        current_step = spike_steps[i]

        # Advance the traces between successive spike events.
        # _update_stdp() already accounts for one timestep.
        elapsed_steps = current_step - previous_step

        advance_stdp(network, elapsed_steps - 1)

        # Group neurons firing during the same timestep
        j = i + 1

        while j < len(spike_steps) and spike_steps[j] == current_step:
            j += 1

        triggering_neurons = np.unique(spike_neurons[i:j])

        # Use the actual STDP implementation
        network._update_stdp(triggering_neurons)

        previous_step = current_step
        i = j

    # Assume complete convergence towards target connectivity
    network.synaptic_connectivities[:] = (network.synaptic_target_connectivities)

    network._update_conductances()

    final_conductance = (network.synaptic_conductances[0, 1])

    return final_conductance / initial_conductance

def run_experiment() -> dict:
    """Evaluates synaptic plasticity at different frequencies."""
    pre_post_results = np.zeros(len(FREQUENCIES))
    post_pre_results = np.zeros(len(FREQUENCIES))
    jittered_results = np.zeros((len(FREQUENCIES), NB_JITTER_TRIALS))

    for i, frequency in enumerate(tqdm(FREQUENCIES, desc="Testing frequencies", unit="freq")):
        pre_post_results[i] = simulate_stdp(frequency, "pre-post")
        post_pre_results[i] = simulate_stdp(frequency, "post-pre")

        for j in range(NB_JITTER_TRIALS):
            jittered_results[i, j] = simulate_stdp(frequency, "jittered")

    return {
        "frequencies": FREQUENCIES,
        "pre-post": pre_post_results,
        "post-pre": post_pre_results,
        "jittered_mean": np.mean(jittered_results, axis=1),
        "jittered_std": np.std(jittered_results, axis=1, ddof=1),
    }

def plot_results(results: dict) -> None:
    """Reproduces the presentation of Figure 1B."""
    frequencies = results["frequencies"]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(7, 8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    # Regular spike-pair stimulation
    axes[0].plot(
        frequencies,
        results["pre-post"],
        color="red",
        linewidth=2,
        label=r"$\Delta t = +10$ ms",
    )

    axes[0].plot(
        frequencies,
        results["post-pre"],
        color="blue",
        linewidth=2,
        label=r"$\Delta t = -10$ ms",
    )

    axes[0].set_title("Regular spike pairs")

    # Jittered spike-pair stimulation
    axes[1].plot(
        frequencies,
        results["jittered_mean"],
        color="green",
        linewidth=2,
        label="Jittered spike pairs",
    )

    axes[1].set_title("Jittered spike pairs")

    # Common formatting
    for ax in axes:

        ax.axhline(
            1.0,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.6,
        )

        ax.set_ylabel("Relative synaptic strength")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 2.05)

        ax.legend(frameon=False)
        ax.grid(alpha=0.15)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].set_xlabel("Spike-pair frequency (Hz)")

    save_figure(fig, "triplet_stdp_model_validation", show=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the frequency dependence of triplet STDP."
    )

    parser.add_argument(
        "-p", "--plot",
        type=Path,
        metavar="FILE",
        help="Plot previously saved results without rerunning the experiment.",
    )

    arguments = parser.parse_args()

    if arguments.plot is not None:
        if not arguments.plot.is_file():
            parser.error(f"Unknown results file: {arguments.plot}")

        with np.load(arguments.plot) as data:
            results = dict(data)

    else:
        results = run_experiment()
        save_data(results, "triplet_stdp_frequency")

    plot_results(results)