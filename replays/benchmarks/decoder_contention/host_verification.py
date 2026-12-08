"""Compare CPU verification time for two decoder implementations on identical token IDs."""

import argparse
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases():
    for width in (4, 15):
        proposed = list(range(width))
        for count in (0, 2, width):
            predicted = proposed + [101]
            predicted[count] = 101
            yield "greedy_commit", width, f"accept-{count}", (proposed, predicted, width + 1, {1002})

    for width in (5, 11):
        parents = [-1, *range(width), *range(width)]
        children = [[] for _ in parents]
        for child, parent in enumerate(parents[1:], 1):
            children[parent].append(child)
        tokens = list(range(len(parents)))
        for scenario in ("root-miss", "spine", "sibling", "stop", "cap"):
            predicted = [node + 1 for node in tokens]
            if scenario == "root-miss":
                predicted[0] = 1000
            elif scenario == "sibling":
                predicted[2] = width + 3
            limit = 2 if scenario == "cap" else width + 1
            stops = {2} if scenario == "stop" else {1001}
            yield "greedy_tree_commit", width, scenario, (tokens, predicted, children, limit, stops)


def replay(control, candidate, trace, loops):
    with gzip.open(trace, "rt") as stream:
        capture = json.load(stream)
    timed = {}
    for name, source in (("control", control), ("candidate", candidate)):
        module = load(source)
        calls = []
        for operation, args, expected in capture["calls"]:
            args = (*args[:-1], set(args[-1]))
            fn = getattr(module, operation)
            assert list(fn(*args)) == expected
            calls.append((fn, args))
        timed[name] = calls
    samples = {name: [] for name in timed}
    for name in ("control", "candidate", "candidate", "control") * 3:
        calls = timed[name]
        begin = perf_counter_ns()
        for _ in range(loops):
            for fn, args in calls:
                fn(*args)
        samples[name].append((perf_counter_ns() - begin) / (loops * len(calls)))
    return dict(plan=capture["plan"], calls=len(capture["calls"]), loops=loops,
                trace_sha256=sha256(trace.read_bytes()).hexdigest(),
                control_sha256=sha256(control.read_bytes()).hexdigest(),
                candidate_sha256=sha256(candidate.read_bytes()).hexdigest(),
                ns_per_call=samples, median_ns={name: median(v) for name, v in samples.items()})


def benchmark(control, candidate, loops):
    modules = dict(control=load(control), candidate=load(candidate))
    rows = []
    for operation, width, case, args in cases():
        functions = {name: getattr(module, operation) for name, module in modules.items()}
        expected = functions["control"](*args)
        assert functions["candidate"](*args) == expected
        times = {arm: [] for arm in modules}
        for arm in ("control", "candidate", "candidate", "control") * 3:
            fn = functions[arm]
            for _ in range(100):
                fn(*args)
            begin = perf_counter_ns()
            for _ in range(loops):
                fn(*args)
            times[arm].append((perf_counter_ns() - begin) / loops)
        rows.append(dict(operation=operation, width=width, case=case, result=expected,
                         ns_per_call=times, median_ns={arm: median(v) for arm, v in times.items()}))
    return dict(control_sha256=sha256(control.read_bytes()).hexdigest(),
                candidate_sha256=sha256(candidate.read_bytes()).hexdigest(), loops=loops, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "candidate", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--loops", type=int, default=20000)
    parser.add_argument("--recorded-inputs", type=Path, help="replay the exact calls from a diagnostic service run")
    args = parser.parse_args()
    if args.loops < 1:
        parser.error("loops must be positive")
    result = (replay(args.control, args.candidate, args.recorded_inputs, args.loops)
              if args.recorded_inputs else benchmark(args.control, args.candidate, args.loops))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
