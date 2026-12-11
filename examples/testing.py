"""
This module is used for testing purposes during the building of the project.
"""

import argparse
import numpy as np

from datetime import datetime
from tqdm import tqdm

from examples.initialization import init_catch_simulation
from network.neuron import NeuronType
from simulation.visualization import generate_gif, generate_success_rate_graph

REGION_SIZES = {'afferent': 64, 'efferent': 128, 'internal': 512}

DURATION = 10 # s

DEFAULT_CONTROLLER_THRESHOLD = 0.20

def batch_testing(
        region_sizes: dict,
        coefficient_name: str,
        coefficient_range: list[float],
        ball_speed_orientation: float,
        controller_threshold: float,
        duration: int,
        gif_enabled: bool = False,
        success_rate_graph_enabled: bool = False,
        save_data_files_enabled: bool = False
    ) -> None:

    for value in coefficient_range:
        coefficient_testing(region_sizes, coefficient_name, value, ball_speed_orientation, controller_threshold, duration, gif_enabled, success_rate_graph_enabled, save_data_files_enabled)

def coefficient_testing(
        region_sizes: dict,
        coefficient_name: str,
        coefficient_value: float,
        ball_speed_orientation: float,
        controller_threshold: float,
        duration: int,
        gif_enabled: bool = False,
        success_rate_graph_enabled: bool = False,
        save_data_files_enabled: bool = False
    ) -> None:

    simulation_name = f"Catch_{coefficient_name}_{coefficient_value:.04f}_{controller_threshold:.02f}_{datetime.now().strftime('%d-%m-%Y_%Hh%M')}"
    
    neuron_type = NeuronType(**{coefficient_name: coefficient_value})

    run_simulation(simulation_name, region_sizes, neuron_type, ball_speed_orientation, controller_threshold, duration, gif_enabled, success_rate_graph_enabled, save_data_files_enabled)

def default_testing(
        region_sizes: dict,
        ball_speed_orientation: float,
        controller_threshold: float,
        duration: int,
        gif_enabled: bool = True,
        success_rate_graph_enabled: bool = True,
        save_data_files_enabled: bool = True
    ) -> None:

    simulation_name = f"Catch_default_{controller_threshold:.02f}_{datetime.now().strftime('%d-%m-%Y_%Hh%M')}"

    neuron_type = NeuronType()

    run_simulation(simulation_name, region_sizes, neuron_type, ball_speed_orientation, controller_threshold, duration, gif_enabled, success_rate_graph_enabled, save_data_files_enabled)

def run_simulation(
        simulation_name: str,
        region_sizes: dict,
        neuron_type: NeuronType,
        ball_speed_orientation: float,
        controller_threshold: float,
        duration: int,
        gif_enabled: bool = False,
        success_rate_graph_enabled: bool = False,
        save_data_files_enabled: bool = False
    ) -> None:

    simulation = init_catch_simulation(simulation_name, region_sizes, neuron_type, ball_speed_orientation, controller_threshold)

    for _ in tqdm(range(int(duration / simulation.timestep)), desc="processing simulation"):
        simulation.step()

    for i in tqdm(range(1000), desc="processing network"):
        simulation.network.update()
        if i % 500 == 0:
            print(simulation.network.get_motor_signal(['e0', 'e1']))
    print(f"Mean connectivities: {np.mean(np.nan_to_num(simulation.network.synaptic_connectivities))}") 
    print(f"Connectivities variances: {np.var(np.nan_to_num(simulation.network.synaptic_connectivities))}")

    print(simulation.get_average_success_rate())

    if gif_enabled:
        print("generating gif...")
        generate_gif(simulation, frame_duration=25)

    if success_rate_graph_enabled:
        print("generating success_rate_graph...")
        generate_success_rate_graph(simulation)

    if save_data_files_enabled:
        print("saving data files...")
        simulation.save_env_history()
        simulation.save_success_history()
        
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the biological neural network using the Catch simulation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Execution mode
    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "-d", "--default",
        action="store_true",
        help="Test the network using default neuronal parameters."
    )
    
    mode.add_argument(
        "-c", "--coef",
        type=float,
        metavar="VALUE",
        help="Test a single coefficient value."
    )

    mode.add_argument(
        "-b", "--batch",
        type=float,
        nargs="+",
        metavar="VALUE",
        help="Test multiple values of the same coefficient."
    )

    # Neuronal parameters
    neuron_group = parser.add_argument_group("Neuronal parameters")

    neuron_group.add_argument(
        "--coefficient-name",
        type=str.upper,
        choices=list(NeuronType.__annotations__),
        help="Name of the neuronal coefficient to test."
    )

    # Network parameters
    network_group = parser.add_argument_group("Network parameters")

    for region_name, default_size in REGION_SIZES.items():
        network_group.add_argument(
            f"--{region_name}-size",
            type=int,
            default=default_size,
            help=f"Number of neurons in the {region_name} region."
        )

    # Simulation parameters
    simulation_group = parser.add_argument_group("Simulation parameters")

    simulation_group.add_argument(
        "--duration",
        type=int,
        default=DURATION,
        help="Duration of the simulation in seconds."
    )

    simulation_group.add_argument(
        "-o", "--ball-speed-orientation",
        type=float,
        required=True,
        help="Orientation of the ball's initial velocity."
    )

    simulation_group.add_argument(
        "--controller-threshold",
        type=float,
        default=DEFAULT_CONTROLLER_THRESHOLD,
        help="Activation threshold of the controller."
    )

    # Output parameters
    output_group = parser.add_argument_group("Output parameters")

    output_group.add_argument(
        "--gif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate a GIF of the simulation."
    )

    output_group.add_argument(
        "--success-rate-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate a graph of the success rate."
    )

    output_group.add_argument(
        "--save-data-files",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save the simulation's data files."
    )

    # Parse and validate arguments
    args = parser.parse_args()

    if not args.default and args.coefficient_name is None:
        parser.error("--coefficient-name is required in coefficient and batch modes.")

    if args.default and args.coefficient_name is not None:
        parser.error("--coefficient-name cannot be used in default mode.")

    if args.duration <= 0:
        parser.error("--duration must be strictly positive.")

    for region_name in REGION_SIZES:
        if getattr(args, f"{region_name}_size") <= 0:
            parser.error(f"--{region_name}-size must be strictly positive.")

    return args

if __name__ == "__main__":
    args = parse_arguments()

    region_sizes = {
        region_name: getattr(args, f"{region_name}_size")
        for region_name in REGION_SIZES
    }

    common_parameters = {
        "region_sizes": region_sizes,
        "ball_speed_orientation": args.ball_speed_orientation,
        "controller_threshold": args.controller_threshold,
        "duration": args.duration,
        "gif_enabled": args.gif,
        "success_rate_graph_enabled": args.success_rate_graph,
        "save_data_files_enabled": args.save_data_files
    }

    if args.default:
        default_testing(**common_parameters)

    elif args.coef is not None:
        coefficient_testing(
            coefficient_name=args.coefficient_name,
            coefficient_value=args.coef,
            **common_parameters
        )

    elif args.batch is not None:
        batch_testing(
            coefficient_name=args.coefficient_name,
            coefficient_range=args.batch,
            **common_parameters
        )