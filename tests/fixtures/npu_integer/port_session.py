"""Pause between two NPU graphs with either a port handle or independent state."""

import hashlib
from array import array


class State:
    def __init__(self, data):
        self.seed = data["seed"]
        self.save = data["save"]
        self.result = None

    def append(self, chunk):
        if not chunk["end"]:
            raise ValueError("expected final input")


class Model:
    def __init__(self, context):
        self.graphs = context["provider"]["graphs"]

    def open(self, task, data):
        return State(data)

    def step(self, state):
        if state.result is None:
            values = array("i", [state.seed]) * (256 * 1024)
            port = self.graphs["permute"]({"x": values}, borrow_outputs=["y"])["y"]
            state.result = port.copy() if state.save else port
            return {"phase": "produce", "input_boundary": {"update": "produced"}}
        output = self.graphs["consumer"]({"x": state.result})["y"]
        return {"phase": "consume", "output": hashlib.sha256(output).hexdigest()}


load_model = Model
