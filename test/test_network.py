import unittest

from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from network.network import Network
from network.neuron import NeuronType
from network.region import Region

TEST_MEMBRANE_NERST_POTENTIAL : float = -70.0               # mV
TEST_MEMBRANE_VOLTAGE_RESET : float = -70.0                 # mV
TEST_MEMBRANE_RESISTANCE : float = 40.0                     # MOhms
TEST_MEMBRANE_TIME_CONSTANT : float = 0.010                 # s
TEST_VESICLE_RECOVERY_TIME_CONSTANT : float = 0.5           # s
TEST_VESICLE_RELEASE_PROBABILITY_INCREMENT : float = 0.1    # --
TEST_VESICLE_FACILITATION_TIME_CONSTANT : float = 0.02      # s
TEST_POTENTIATED_SYNAPSE_CONDUCTANCE: float = 0.020         # nS
TEST_DEPRESSED_SYNAPSE_CONDUCTANCE: float = 0.004           # nS
TEST_MAX_NUMBER_SYNAPSES: float = 40.0                      # --

TEST_NEURON_TYPE = NeuronType(
    MEMBRANE_NERST_POTENTIAL=TEST_MEMBRANE_NERST_POTENTIAL,
    MEMBRANE_VOLTAGE_RESET=TEST_MEMBRANE_VOLTAGE_RESET,
    MEMBRANE_RESISTANCE=TEST_MEMBRANE_RESISTANCE,
    MEMBRANE_TIME_CONSTANT=TEST_MEMBRANE_TIME_CONSTANT,
    VESICLE_RECOVERY_TIME_CONSTANT=TEST_VESICLE_RECOVERY_TIME_CONSTANT,
    VESICLE_RELEASE_PROBABILITY_INCREMENT=TEST_VESICLE_RELEASE_PROBABILITY_INCREMENT,
    VESICLE_FACILITATION_TIME_CONSTANT=TEST_VESICLE_FACILITATION_TIME_CONSTANT,
    POTENTIATED_SYNAPSE_CONDUCTANCE=TEST_POTENTIATED_SYNAPSE_CONDUCTANCE,
    DEPRESSED_SYNAPSE_CONDUCTANCE=TEST_DEPRESSED_SYNAPSE_CONDUCTANCE,
    MAX_NUMBER_SYNAPSES=TEST_MAX_NUMBER_SYNAPSES
)

class TestNetwork(unittest.TestCase):
    def setUp(self):
        self.a = Region('A', 2, TEST_NEURON_TYPE)
        self.b = Region('B', 1, TEST_NEURON_TYPE)
        self.connectome = {'A': {'B': lambda n, m: np.array([[0.25], [0.75]])}}
        self.net = Network([self.a, self.b], self.connectome, 0.001)

    def test_initialization(self):
        n = self.net
        self.assertEqual(n.size, 3)
        self.assertEqual(n.regions_indexes, {'A': (0, 2), 'B':(2, 3)})
        assert_allclose(n.synaptic_target_connectivities, [[np.nan, np.nan, 0.25], [np.nan, np.nan, 0.75], [np.nan, np.nan, np.nan]])
        assert_allclose(n.synaptic_conductances, [[0, 0, 0.32], [0, 0, 0.64], [0, 0, 0]])
        assert_allclose(n.synaptic_currents, np.zeros((3, 3)))
        self.assertFalse(np.shares_memory(n.synaptic_connectivities, n.synaptic_target_connectivities))
            
    def test_release_scales_rows(self):
        n = self.net

        # Define controlled synaptic parameters
        n.synaptic_current_normalization_constants = np.array([[2.0], [3.0], [4.0]])

        n.synaptic_conductances = np.array([
            [0.0, 0.0, 16.0],
            [0.0, 0.0, 32.0],
            [0.0, 0.0, 0.0]
        ])

        n.synapse_reverse_potentials = np.array([
            [0.0],
            [-80.0],
            [0.0]
        ])

        n.synaptic_current_decay_constants = np.full((3, 1), np.exp(-0.001 / 0.1))
        n.synaptic_current_raise_constants = np.full((3, 1), np.exp(-0.001 / 0.02))

        neurons_potential = np.array([-70.0, -65.0, -60.0])
        released_vesicles = np.array([[0.1], [0.2], [0.0]])

        # First timestep: vesicle release
        n._update_synaptic_currents(neurons_potential, released_vesicles)

        expected = np.array([
            [0.2, 0.2, 0.2],
            [0.6, 0.6, 0.6],
            [0.0, 0.0, 0.0]
        ])

        assert_allclose(n.synaptic_current_decays, expected)
        assert_allclose(n.synaptic_current_raises, expected)
        assert_allclose(n.synaptic_current_factors, 0.0)
        assert_allclose(n.synaptic_currents, 0.0)

        # Second timestep: evolution without additional vesicle release
        n._update_synaptic_currents(neurons_potential, np.zeros((3, 1)))

        decay = np.exp(-0.001 / 0.1)
        raise_ = np.exp(-0.001 / 0.02)
        factor = decay - raise_

        expected_currents = np.array([
            [0.0, 0.0, 192.0],
            [0.0, 0.0, -384.0],
            [0.0, 0.0, 0.0]
        ]) * factor / 1000.0

        assert_allclose(n.synaptic_current_decays, expected * decay)
        assert_allclose(n.synaptic_current_raises, expected * raise_)
        assert_allclose(n.synaptic_current_factors, expected * factor)
        assert_allclose(n.synaptic_currents, expected_currents)

    def test_stdp_trace_dynamics(self):
        n = self.net

        # Register a spike
        n._update_stdp(np.array([0]))

        assert_allclose(n.r1, [1.0, 0.0, 0.0])
        assert_allclose(n.o1, [1.0, 0.0, 0.0])
        assert_allclose(n.o2, [1.0, 0.0, 0.0])

        # Let the traces decay for 10 ms
        for _ in range(10):
            n._update_stdp(np.array([], dtype=int))

        expected_r1 = np.exp(-0.010 / 0.0168)
        expected_o1 = np.exp(-0.010 / 0.00826477)
        expected_o2 = np.exp(-0.010 / 0.05638234)

        assert_allclose(n.r1, [expected_r1, 0.0, 0.0])
        assert_allclose(n.o1, [expected_o1, 0.0, 0.0])
        assert_allclose(n.o2, [expected_o2, 0.0, 0.0])

        # Register another spike and verify accumulation
        n._update_stdp(np.array([0]))

        self.assertAlmostEqual(n.r1[0], 1.0 + np.exp(-0.011 / 0.0168))
        self.assertAlmostEqual(n.o1[0], 1.0 + np.exp(-0.011 / 0.00826477))
        self.assertAlmostEqual(n.o2[0], 1.0 + np.exp(-0.011 / 0.05638234))
        
    def test_stdp_depression(self):
        n = self.net

        # Trigger the postsynaptic neuron
        n._update_stdp(np.array([2]))

        # Wait 49 ms without any spikes
        for _ in range(49):
            n._update_stdp(np.array([], dtype=int))

        # Trigger the presynaptic neuron at t = 50 ms
        n._update_stdp(np.array([0]))

        expected = 0.25 - 0.0337 * 0.25 * np.exp(-0.05 / 0.00826477)

        self.assertAlmostEqual(n.synaptic_target_connectivities[0, 2], expected)
        self.assertAlmostEqual(n.synaptic_target_connectivities[1, 2], 0.75)

    def test_stdp_potentiation(self):
        n = self.net

        # Temporarily enable pair-based potentiation
        n.ltp_learning_rate[:] = 0.01

        # Trigger the first presynaptic neuron at t = 0 ms
        n._update_stdp(np.array([0]))

        # Wait until t = 30 ms
        for _ in range(29):
            n._update_stdp(np.array([], dtype=int))

        n._update_stdp(np.array([1]))

        # Wait until t = 50 ms
        for _ in range(19):
            n._update_stdp(np.array([], dtype=int))

        # Trigger the postsynaptic neuron
        n._update_stdp(np.array([2]))

        expected = [
            0.25 + 0.01 * 0.75 * np.exp(-0.05 / 0.0168),
            0.75 + 0.01 * 0.25 * np.exp(-0.02 / 0.0168)
        ]

        assert_allclose(n.synaptic_target_connectivities[:2, 2], expected)

    def test_stdp_pair_potentiation_disabled(self):
        n = self.net

        # Trigger a presynaptic neuron
        n._update_stdp(np.array([0]))

        # Trigger the postsynaptic neuron
        n._update_stdp(np.array([2]))

        # No potentiation should occur
        assert_allclose(n.synaptic_target_connectivities[:2, 2], [0.25, 0.75])

    def test_stdp_triplet_potentiation(self):
        n = self.net

        # First postsynaptic spike at t = 0 ms
        n._update_stdp(np.array([2]))

        # Wait 9 ms
        for _ in range(9):
            n._update_stdp(np.array([], dtype=int))

        # Presynaptic spike at t = 10 ms
        n._update_stdp(np.array([0]))

        # Expected connectivity after depression
        expected_depressed = 0.25 - 0.0337 * 0.25 * np.exp(-0.010 / 0.00826477)

        self.assertAlmostEqual(n.synaptic_target_connectivities[0, 2], expected_depressed)

        # Wait another 9 ms
        for _ in range(9):
            n._update_stdp(np.array([], dtype=int))

        # Second postsynaptic spike at t = 20 ms
        n._update_stdp(np.array([2]))

        # Expected traces before registering the final spike
        expected_r1 = np.exp(-0.010 / 0.0168)
        expected_o2 = np.exp(-0.020 / 0.05638234)

        # Expected connectivity after triplet potentiation
        expected_potentiated = (
            expected_depressed
            + (1.0 - expected_depressed)
            * 0.0165746
            * expected_r1
            * expected_o2
        )

        assert_allclose(n.synaptic_target_connectivities[:2, 2], [expected_potentiated, 0.75])

    def test_relaxation_and_conductance(self):
        n = self.net
        neuron_type = self.a.type

        n.synaptic_target_connectivities[0, 2] = 0.75
        expected_connectivity = (0.25 + (0.75 - 0.25) * n.timestep / self.b.type.SYNAPSE_POTENTIATION_TIME_CONSTANT)
        n._relax_connectivities()
        self.assertAlmostEqual(n.synaptic_connectivities[0, 2],  expected_connectivity)

        expected_conductance = neuron_type.MAX_NUMBER_SYNAPSES * (
            neuron_type.DEPRESSED_SYNAPSE_CONDUCTANCE
            + expected_connectivity * (
                neuron_type.POTENTIATED_SYNAPSE_CONDUCTANCE
                - neuron_type.DEPRESSED_SYNAPSE_CONDUCTANCE
            )
        )

        n._update_conductances()
        self.assertAlmostEqual(n.synaptic_conductances[0, 2], expected_conductance)
        self.assertEqual(n.synaptic_conductances[2, 0], 0.0)

    def test_update_no_spikes(self):
        self.net.update()
        assert_allclose(self.net.synaptic_current_decays, 0.0)
        assert_allclose(self.net.synaptic_current_raises, 0.0)
        assert_allclose(self.net.synaptic_current_factors, 0.0)
        assert_allclose(self.net.synaptic_currents, 0.0)
        assert_allclose(self.net.synaptic_target_connectivities, self.net.synaptic_connectivities)

    def test_update_routes_column_sums(self):
        self.net.synaptic_currents[:] = np.arange(9).reshape(3, 3)
        with patch.object(self.b,'update',wraps=self.b.update) as update:
            self.net.update(['A'])
            current, dt = update.call_args.args
            assert_allclose(current, [15.0])
            self.assertEqual(dt, 0.001)
        assert_array_equal(self.a.states, [True, True])

    def test_partial_spike_integration(self):
        n = self.net

        # Force only the first neuron of region A to reach threshold
        self.a.potentials[0] = (self.a.type.SPIKE_THRESHOLD + 5.0)

        expected_release = np.array([[self.a.type.VESICLE_RELEASE_PROBABILITY_INCREMENT], [0.0], [0.0]])

        expected_effects = np.broadcast_to(
            n.synaptic_current_normalization_constants
            * expected_release,
            (n.size, n.size)
        ).copy()

        # First timestep: spike triggering and vesicle release
        n.update()

        assert_array_equal(self.a.states, [True, False])
        assert_array_equal(self.b.states, [False])

        assert_allclose(n.synaptic_current_decays, expected_effects)
        assert_allclose(n.synaptic_current_raises, expected_effects)

        assert_allclose(n.synaptic_current_factors, 0.0)
        assert_allclose(n.synaptic_currents, 0.0)

        # Store conductances before the next STDP update
        conductances = n.synaptic_conductances.copy()

        # Second timestep: synaptic current generation
        n.update()

        expected_factors = expected_effects * (
            n.synaptic_current_decay_constants
            - n.synaptic_current_raise_constants
        )

        neurons_potential = np.concatenate([self.a.potentials, self.b.potentials])

        expected_currents = (
            conductances
            * expected_factors
            * (n.synapse_reverse_potentials - neurons_potential)
            / 1000.0
        )

        assert_allclose(n.synaptic_current_factors, expected_factors)
        assert_allclose(n.synaptic_currents, expected_currents)

        # Neurons that did not trigger generate no current
        assert_allclose(n.synaptic_currents[1:, :], 0.0)

    def test_update_injected_currents(self):
        self.net.synaptic_currents[:] = np.arange(9).reshape(3, 3)

        with (
            patch.object(self.a, "update", wraps=self.a.update) as update_a,
            patch.object(self.b, "update", wraps=self.b.update) as update_b
        ):
            self.net.update(injected_currents={"A": 2.0})

            current_a, dt_a = update_a.call_args.args
            current_b, dt_b = update_b.call_args.args

            assert_allclose(current_a, [11.0, 14.0])
            assert_allclose(current_b, [15.0])

            self.assertEqual(dt_a, self.net.timestep)
            self.assertEqual(dt_b, self.net.timestep)

if __name__ == "__main__":
    unittest.main()