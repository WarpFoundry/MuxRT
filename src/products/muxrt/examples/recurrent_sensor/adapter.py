"""An external scalar recurrent model. The caller chooses when to supply or end observations."""
import json
import math
from pathlib import Path


def describe(folder, options, devices, features, root):
    weights = folder / "weights.json"
    if not weights.exists() or json.loads(weights.read_text()).get("architecture") != "scalar-recurrent":
        return None
    plugin = {"program": options.python, "args": [str(root / "src/platform/python/runtime/task_worker.py"), str(Path(__file__).resolve())]}
    plan = dict(id=f"{folder.name}@cpu", model=folder.name, plugin="sensor", tasks=["filter","filter-series"], step_batch={"filter-series":4},
                compute=["cpu:0"], resident_mib={"cpu:0":32}, session_mib={"cpu:0":1}, work_mib={"cpu:0":1},
                options=dict(weights=str(weights)))
    return {"sensor":plugin}, [plan]


class Session:
    def __init__(self, weights, initial):
        self.weights = weights
        self.state = initial
        self.count = 0
        self.pending = None
        self.series = None

    def append(self, chunk):
        self.pending = chunk

    def close(self):
        self.pending = None


class Filter:
    def __init__(self, weights):
        self.weights = weights

    def open(self, task, data):
        session = Session(self.weights, data.get("initial", 0.0))
        if task == "filter-series":
            session.series = data["observations"]
        elif task != "filter":
            raise ValueError("unsupported task")
        return session

    def step(self, session):
        chunk, session.pending = session.pending, None
        if session.series is not None:
            xs = session.series[session.count:session.count+1]
        else:
            xs = chunk["data"]["observations"] if chunk else []
        w = session.weights
        for x in xs:
            session.state = math.tanh(w["input_weight"]*x + w["state_weight"]*session.state + w["bias"])
        session.count += len(xs)
        state = dict(estimate=session.state, observations=session.count)
        result = dict(phase="filter_update", work=dict(unit="observations", count=len(xs)))
        if session.series is not None:
            if session.count == len(session.series):
                result["output"] = state
            else:
                result["batch_key"] = "scalar-update"
        elif chunk and chunk["end"]:
            result["output"] = state
        else:
            result["input_boundary"] = dict(update=state)
        return result

    def step_batch(self, states):
        rows = []
        for state in states:
            result = self.step(state)
            result["telemetry"] = {"batch_requests": len(states)}
            rows.append({"ok":result})
        return rows


def load(plan):
    return Filter(json.loads(Path(plan["options"]["weights"]).read_text()))
