import math

class Value:
    def __init__(self, value: float, _prev = None, op: str = '', label: str = ''):
        self.value = value
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = _prev
        self._op = op
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other, label='S')
        out = Value(self.value + other.value, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Only int or float allowed"
        out = Value(self.value ** other, (self, None), '**')

        def _backward():
            self.grad += other * (self.value ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        out = self + (-other)
        out._op = '-'
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other, label='S')
        out = Value(self.value * other.value, (self, other), '*')

        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad
        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return other * self

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        return self * (other ** -1)

    def tanh(self):
        tanh = math.tanh(self.value)
        out = Value(tanh, (self, None), 'tanh')

        def _backward():
            self.grad += (1 - tanh ** 2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.value if self.value > 0 else 0, (self, None), 'relu')

        def _backward():
            self.grad += (out.value > 0) * out.grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"Value({self.value})"

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v is not None and v not in visited:
                visited.add(v)
                if v._prev is not None:
                    build_topo(v._prev[0])
                    build_topo(v._prev[1])
                topo.append(v)

        build_topo(self)

        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        self.grad = 0.0