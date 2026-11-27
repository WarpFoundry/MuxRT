"""Bridge an installed model package to the existing cooperative worker protocol."""

import os
import sys
from pathlib import Path

from task_worker import serve

from runtime.extension import load_module


class Invocation:
    def __init__(self, task, data):
        self.task = task
        self.data = data

    def close(self):
        self.data = None


class SingleForward:
    def __init__(self, predict):
        self.predict = predict

    def open(self, task, data):
        return Invocation(task, data)

    def step(self, invocation):
        output = self.predict(invocation.task, invocation.data)
        if output is None:
            raise ValueError("predict must return a JSON result")
        return {
            "phase": "forward",
            "work": {"unit": "calls", "count": 1},
            "output": output,
        }


def load(plan):
    entry = Path(plan["options"]["entry"])
    context = {
        "root": entry.parent,
        "device": plan["compute"][0],
        "revision": plan["options"]["revision"],
        "plan": plan,
    }
    model = load_module(entry).load_model(context)
    if callable(getattr(model, "open", None)) and callable(
        getattr(model, "step", None)
    ):
        return model
    if callable(model):
        return SingleForward(model)
    raise TypeError(
        "load_model must return predict(task, input) or an object with open and step"
    )


if __name__ == "__main__":
    # Keep fd 1 available for arbitrary Python/native model diagnostics.
    # Only this private descriptor carries worker protocol replies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(load, output=protocol)
