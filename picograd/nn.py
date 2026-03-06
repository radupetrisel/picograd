import random

from picograd.value import Value

class Neuron:
    def __init__(self, n_inputs: int, use_relu: bool = True):
        self._n_inputs = n_inputs
        self._use_relu = use_relu

        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0)

    def __call__(self, x):
        activation = sum([wi * xi for wi, xi in zip(self.w, x)], self.b)
        return activation.relu() if self._use_relu else activation

    def params(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_inputs: int, n_outputs: int, use_relu: bool = True):
        self.neurons = [Neuron(n_inputs, use_relu) for _ in range(n_outputs)]

    def __call__(self, x):
        out = [neuron(x) for neuron in self.neurons]
        return out if len(out) > 1 else out[0]

    def params(self):
        return [param for neuron in self.neurons for param in neuron.params()]


class MLP:
    def __init__(self, n_inputs: int, n_outputs):
        layer_in = [n_inputs] + n_outputs[1:]
        layer_out = n_outputs

        self.layers = [Layer(n_in, n_out) for n_in, n_out in zip(layer_in, layer_out)]

        for neuron in self.layers[-1].neurons:
            neuron._use_relu = False

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)

        return x

    def params(self):
        return [param for layer in self.layers for param in layer.params()]