import unittest
from network.neuron import NeuronType

class TestNeuronType(unittest.TestCase):
    def test_overrides_are_instance_specific(self):
        neuron = NeuronType(spike_threshold=-35.0)
        self.assertEqual(neuron.SPIKE_THRESHOLD, -35.0)
        self.assertEqual(NeuronType().SPIKE_THRESHOLD, -45.0)
        neuron.set_constants(SPIKE_THRESHOLD=-40.0)
        self.assertEqual(neuron.SPIKE_THRESHOLD, -40.0)

    def test_unknown_constant(self):
        with self.assertRaises(ValueError):
            NeuronType(unknown=1.0)

    def test_invalid_constant_type(self):
        with self.assertRaises(TypeError):
            NeuronType(spike_threshold=1)

if __name__ == "__main__":
    unittest.main()