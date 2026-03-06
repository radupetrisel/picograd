from graphviz import Digraph
from picograd.value import Value

def trace(root):
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            if v._prev is not None:
                if v._prev[0] is not None:
                    edges.add((v._prev[0], v))
                    build(v._prev[0])

                if v._prev[1] is not None:
                    edges.add((v._prev[1], v))
                    build(v._prev[1])

    build(root)
    return nodes, edges


def draw_dot(root: Value, format='svg', rankdir='LR'):
    """
    format: png | svg | ...
    rankdir: TB (top to bottom graph) | LR (left to right)
    """
    assert rankdir in ['LR', 'TB']
    nodes, edges = trace(root)
    dot = Digraph(format=format, graph_attr={'rankdir': rankdir})  # , node_attr={'rankdir': 'TB'})

    for n in nodes:
        dot.node(name=str(id(n)), label=f"{{{n.label}|value {n.value:.4f}|grad{n.grad:.4f}}}", shape='record')
        if n._op:
            dot.node(name=str(id(n)) + n._op, label=n._op)
            dot.edge(str(id(n)) + n._op, str(id(n)))

    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot