"""Prove append-only dependencies for rank-two prefix execution."""
from dataclasses import dataclass
from struct import unpack_from


@dataclass(frozen=True)
class Prefix:
    axes: list[str]
    history: set[str]
    fallback: str | None


def causal_bias(graph, weight):
    """Require exact negative infinity above the diagonal, finite elsewhere."""
    rows, cols = graph.shapes[weight]
    if rows != cols:
        return False
    start = graph.constants[weight]["offset"]
    for i in range(rows):
        for j in range(cols):
            bits, = unpack_from("<H", graph.weights, start + 2*(i*cols+j))
            if not (bits == 0xff80 if j > i else bits & 0x7f80 != 0x7f80):
                return False
    return True


def analyze(graph, force_replay=False):
    # Axes describe a prefix of length L in a capacity T allocation.
    # rows: [L,D], keys: [D,L], scores/bias/probability: [L,L].
    kinds = {w: "weight" for w in graph.constants}
    axes, history = [], set()
    reason = "forced replay" if force_replay else None
    for i, node in enumerate(graph.nodes):
        name = f"n{i}"
        args = node["args"]
        signature = (node["op"], *(kinds[arg] for arg in args))
        match signature:
            case ("input",) | ("relu", "rows") | ("softmax", "rows"):
                kind = "rows"
            case ("matmul", "rows", "weight"):
                kind = "rows"
            case ("add" | "mul", "rows", "rows" | "weight") | ("add" | "mul", "weight", "rows"):
                kind = "rows"
            case ("transpose", "rows"):
                kind = "keys"
                history.add(name)
            case ("matmul", "rows", "keys"):
                kind = "scores"
            case ("add", "scores", "weight") | ("add", "weight", "scores"):
                kind = "bias"
                mask = next(arg for arg in args if arg in graph.constants)
                if not causal_bias(graph, mask):
                    reason = reason or f"{name}: bias does not exclude every future key"
            case ("softmax", "scores" | "bias"):
                kind = "probability"
                if kinds[args[0]] == "scores":
                    reason = reason or f"{name}: unmasked cross-row reduction"
            case ("matmul", "probability", "rows"):
                kind = "rows"
                history.add(args[1])
            case _:
                raise ValueError(f"{name}: no prefix rule for {signature}, use full forward")
        axes.append(kind)
        kinds[name] = kind

    if axes[-1] != "rows":
        raise ValueError("prefix output must have a fixed feature width")
    # Every query-local temporary is disposable. Only materialize state at
    # history consumers and the final output which returns the entire prefix.
    history.add(name)
    return Prefix(axes, history if reason is None else set(), reason)
