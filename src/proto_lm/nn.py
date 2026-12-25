import random
from .engine import Value

class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> list[Value]:
        return []

class Neuron(Module):

    def __init__(self, nin: int) -> None:
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x: list[Value | float]) -> Value:
        assert len(x) == len(self.w), f"Expected {len(self.w)} inputs, but got {len(x)}"
        act = sum((wi * xi for (wi, xi) in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self) -> list[Value]:
        return self.w + [self.b]

class Layer(Module):

    def __init__(self, nin: int, nouts: int) -> None:
        self.neurons = [Neuron(nin) for _ in range(nouts)]

    def __call__(self, x) -> list[Value]:
        outs = [n(x) for n in self.neurons]
        return outs

    def parameters(self) -> list[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MultiLayerPerceptron(Module):

    def __init__(self, nin: int, nouts: list[int]) -> None:
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(sz) - 1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]