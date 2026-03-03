class Value:
    def __init__(self, value: float, _prev = None, op: str = '', label: str = ''):
        self.value = value
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = _prev
        self._op = op
        self.label = label

    def __add__(self, other):
        out = Value(self.value + other.value, (self, other), '+')
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        out = Value(self.value * other.value, (self, other), '*')

        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad
        out._backward = _backward

        return out

    def __repr__(self):
        return f"Value({self.value})"

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                if v._prev is not None:
                    build_topo(v._prev[0])
                    build_topo(v._prev[1])
                topo.append(v)

        build_topo(self)

        for v in topo:
            v.zero_grad()

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        self.grad = 0.0