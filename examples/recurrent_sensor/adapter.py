"""An external scalar recurrent model. The caller chooses when to supply or end observations."""
import json
import math
from pathlib import Path


def describe(folder, options, devices, features, root):
    weights = folder / "weights.json"
    if not weights.exists() or json.loads(weights.read_text()).get("architecture") != "scalar-recurrent":
        return None
    plugin = {"program": options.python, "args": [str(root / "plugins/runtime/task_worker.py"), str(Path(__file__).resolve())]}
    plan = dict(id=f"{folder.name}@cpu", model=folder.name, plugin="sensor", tasks=["filter"],
                compute=["cpu:0"], resident_mib={"cpu:0":32}, session_mib={"cpu:0":1}, work_mib={"cpu:0":1},
                options=dict(weights=str(weights)))
    return {"sensor":plugin}, [plan]


class Session:
    def __init__(self, weights, initial):
        self.weights = weights
        self.state = initial
        self.count = 0
        self.sequence = 0
        self.pending = None

    def append(self, chunk):
        if chunk["sequence"] != self.sequence or self.pending is not None:
            raise ValueError("unexpected observation sequence")
        self.sequence += 1
        self.pending = chunk

    def close(self):
        self.pending = None


class Filter:
    def __init__(self, weights):
        self.weights = weights

    def open(self, task, data):
        if task != "filter":
            raise ValueError("unsupported task")
        return Session(self.weights, data.get("initial", 0.0))

    def step(self, session):
        chunk, session.pending = session.pending, None
        xs = chunk["data"]["observations"] if chunk else []
        w = session.weights
        for x in xs:
            session.state = math.tanh(w["input_weight"]*x + w["state_weight"]*session.state + w["bias"])
        session.count += len(xs)
        state = dict(estimate=session.state, observations=session.count)
        result = dict(phase="filter_update", work=dict(unit="observations", count=len(xs)))
        if chunk and chunk["end"]:
            result["output"] = state
        else:
            result["input_boundary"] = dict(update=state)
        return result


def load(plan):
    return Filter(json.loads(Path(plan["options"]["weights"]).read_text()))
