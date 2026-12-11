import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from network.neuron import NeuronType
from network.region import Region, EfferentRegion

TEST_MEMBRANE_NERST_POTENTIAL : float = -70.0               # mV
TEST_MEMBRANE_VOLTAGE_RESET : float = -70.0                 # mV
TEST_MEMBRANE_RESISTANCE : float = 40.0                     # MOhms
TEST_MEMBRANE_TIME_CONSTANT : float = 0.010                 # s
TEST_VESICLE_RECOVERY_TIME_CONSTANT : float = 0.5           # s
TEST_VESICLE_RELEASE_PROBABILITY_INCREMENT : float = 0.1    # --
TEST_VESICLE_FACILITATION_TIME_CONSTANT : float = 0.02      # s

TEST_NEURON_TYPE = NeuronType(
    MEMBRANE_NERST_POTENTIAL=TEST_MEMBRANE_NERST_POTENTIAL,
    MEMBRANE_VOLTAGE_RESET=TEST_MEMBRANE_VOLTAGE_RESET,
    MEMBRANE_RESISTANCE=TEST_MEMBRANE_RESISTANCE,
    MEMBRANE_TIME_CONSTANT=TEST_MEMBRANE_TIME_CONSTANT,
    VESICLE_RECOVERY_TIME_CONSTANT=TEST_VESICLE_RECOVERY_TIME_CONSTANT,
    VESICLE_RELEASE_PROBABILITY_INCREMENT=TEST_VESICLE_RELEASE_PROBABILITY_INCREMENT,
    VESICLE_FACILITATION_TIME_CONSTANT=TEST_VESICLE_FACILITATION_TIME_CONSTANT
)

class TestRegion(unittest.TestCase):
    def setUp(self):
        self.region = Region('A', 3, TEST_NEURON_TYPE)
        self.dt = 0.001

    def test_initial_state(self):
        r = self.region
        assert_allclose(r.potentials, [TEST_MEMBRANE_NERST_POTENTIAL]*3)
        assert_allclose(r.spike_timers, [np.inf]*3)
        assert_allclose(r._vesicle_release_probabilities, 0.0)
        assert_allclose(r._available_vesicles_fractions, 1.0)
        assert_array_equal(r.states, [False]*3)

    def test_membrane_euler_step(self):
        synaptic_current = np.array([2.0, -2.0, 0.0])
        self.region.update(synaptic_current, self.dt)
        expected_potentials = TEST_MEMBRANE_NERST_POTENTIAL + (synaptic_current * TEST_MEMBRANE_RESISTANCE) * self.dt / TEST_MEMBRANE_TIME_CONSTANT
        assert_allclose(self.region.potentials, expected_potentials)

    def test_stimulation(self):
        _, timers, triggering, released = self.region.stimulate(self.dt)
        assert_array_equal(triggering, [True]*3)
        assert_allclose(timers, 0)
        assert_allclose(released, 0.1)
        assert_array_equal(self.region.states, [True]*3)

    def test_no_spike_returns_full_vectors(self):
        potential, timers, triggering, released = self.region.update(np.zeros(3), self.dt)
        assert_allclose(potential, TEST_MEMBRANE_NERST_POTENTIAL)
        assert_allclose(timers, np.inf)
        assert_array_equal(triggering, [False]*3)
        assert_array_equal(released, [0.0]*3)

    def test_partial_spike(self):
        _, timers, triggering, released = self.region.update(np.array([50.0, 0.0, 50.0]), self.dt)
        assert_array_equal(triggering, [True, False, True])
        assert_allclose(timers, [0.0, np.inf, 0.0])
        assert_allclose(released, [0.1, 0.0, 0.1])
        assert_allclose(self.region._available_vesicles_fractions, [0.9, 1.0, 0.9])

    def test_spike_duration_and_reset(self):
        self.region.stimulate(self.dt)
        _, _, triggering, _ = self.region.update(np.full(3, 1000.0), self.dt)
        assert_array_equal(triggering, [False]*3)
        assert_array_equal(self.region.states, [True]*3)
        self.region.update(np.full(3, 1000.0), self.dt)
        assert_array_equal(self.region.states, [False]*3)
        assert_allclose(self.region.potentials, TEST_MEMBRANE_VOLTAGE_RESET)

    def test_vesicle_recovery_and_facilitation_decay(self):
        self.region.stimulate(self.dt)
        self.region.update(np.zeros(3), self.dt)
        assert_allclose(self.region._vesicle_release_probabilities, 0.095)
        assert_allclose(self.region._available_vesicles_fractions, 0.9002)

class TestEfferentRegion(unittest.TestCase):
    def setUp(self):
            self.region = EfferentRegion('E', 2, TEST_NEURON_TYPE, 2)
            self.dt = 0.001

    def test_update_records_spikes(self):
        self.region.update(np.array([50.0, 0.0]), 0.001)
        self.assertAlmostEqual(self.region.normalised_average_spikes, 0.25)

    def test_moving_average_and_eviction(self):
        for mask, expected in [([True, False], 0.25),([True, True], 0.75),([False, False], 0.5)]:
            self.region._adjust_moving_average(np.array(mask), self.dt)
            self.assertAlmostEqual(self.region.normalised_average_spikes, expected)
        self.assertEqual(len(self.region._spike_history), 2)

if __name__ == "__main__":
    unittest.main()