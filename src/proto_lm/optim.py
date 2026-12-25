from .engine import Value

class SGD:

    def __init__(self, params: list[Value], lr: float = 0.05):
        self.params = params
        self.lr = lr

    def step(self):
        for param in self.params:
            param.data -= self.lr * param.grad

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0