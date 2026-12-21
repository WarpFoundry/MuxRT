"""Mixed-length matrix requests for deployment comparison."""
from functools import partial
import json
import math
import subprocess

from builders.graph.batch import digest
from . import graph_bursts

inspect = partial(graph_bursts.inspect, matrix=True)


def validate(panels, graph):
    low, high = graph["row_range"]
    columns = graph["nodes"][0]["shape"][1]
    seen, profiles = set(), {}
    for key, panel in panels.items():
        profiles[key] = []
        covered = set()
        for case in panel:
            if set(case) != {"matrices"} or not isinstance(case["matrices"], list):
                raise ValueError("expected a simultaneous matrix group")
            lengths = []
            for values in case["matrices"]:
                if (not isinstance(values, list) or len(values) % columns
                        or not low <= len(values)//columns <= high
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
                        or tuple(values) in seen):
                    raise ValueError("invalid or repeated matrix")
                seen.add(tuple(values))
                lengths.append(len(values)//columns)
            if len(set(lengths)) < 2:
                raise ValueError("expected mixed matrix lengths")
            profiles[key].append(dict(lengths=lengths))
            covered.update(lengths)
        if not {low, high} <= covered or len(covered) < min(3, high-low+1):
            raise ValueError("missing row coverage")
    if profiles["screen"] != profiles["holdout"] or len({digest(x) for x in profiles["screen"]}) < 2:
        raise ValueError("expected matching panels with distinct matrix profiles")
    return profiles["screen"]


def wire(case, trace=False):
    return b"".join((json.dumps(dict(id=str(i), model="graph", task="forward", trace=trace,
                                    input=dict(values=values)), allow_nan=False)+"\n").encode()
                    for i, values in enumerate(case["matrices"]))


def outputs(rows, size):
    ids = {row["id"]: row["ok"] for row in rows}
    if len(rows) != size or set(ids) != {str(i) for i in range(size)}:
        raise ValueError("missing or repeated matrix response")
    for answer in ids.values():
        shape, values = answer["shape"], answer["values"]
        if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                or not isinstance(values, list) or len(values) != math.prod(shape)
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
            raise ValueError("invalid matrix response")
    return digest(ids)


def exchange(proc, packet, case):
    size = len(case["matrices"])
    rows, elapsed, times = graph_bursts.collect(proc, packet, size)
    return outputs(rows, size), elapsed, times


def bindings(command, env, case, expected):
    data = subprocess.check_output(command, input=wire(case, True), timeout=90,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings"))
    rows = list(map(json.loads, data.splitlines()))
    if outputs(rows, len(case["matrices"])) != expected:
        raise ValueError("instrumented replay changed matrix output")
    peak = 0
    for row in rows:
        step, = row["trace"]
        if step["phase"] != "forward":
            raise ValueError("unexpected matrix phase")
        for op in step["resources"]["operators"]:
            if op["rows"] != row["ok"]["shape"][0]:
                raise ValueError("operator extent differs from request")
            peak = max(peak, op.get("projection_requests", 0), op.get("token_requests", 0))
    return dict(forward=peak)
