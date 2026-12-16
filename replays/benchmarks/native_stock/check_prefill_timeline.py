"""Account for overlapped CPU and GPU activity in one-token service batches."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from check_activity_trace import union, window


def records(path):
    for line in path.read_text().splitlines():
        a, b, *args, name = line.split("\t")
        if int(a) <= 0 or int(b) < int(a):
            raise ValueError("invalid activity clock")
        yield int(a), int(b), name, int(args[0])


def account(trial, gpu, api):
    lo, hi = trial["start"], trial["end"]
    names, events, spans = {}, [], []
    for a, b, name, size in gpu:
        if b > lo and a < hi:
            events.append((a, b-a, names.setdefault(name, len(names)), size, 0))
            spans.append((max(a, lo), min(b, hi)))
    stats, times = window(events, list(names), lo, hi)
    submit, sync = [], []
    for a, b, name, _ in api:
        if b > lo and a < hi:
            interval = max(a, lo), min(b, hi)
            if name.startswith(("cudaLaunch", "cuLaunch", "cudaGraphLaunch", "cuGraphLaunch")):
                submit.append(interval)
            elif "Synchronize" in name:
                sync.append(interval)
    if not submit:
        raise ValueError("missing host launches")
    stats.update(dict(launch_api=union(submit), sync_api=union(sync),
                      exposed_launch=union(spans+submit)-union(spans),
                      gemm=sum(t for k, t in times.items() if k.startswith("_ZN7cutlass")
                               and ("gemm" in k or "Gemm" in k))))
    return dict(stats)


def compare(control, trace):
    base, run = [json.loads((d/"client.json").read_text()) for d in (control, trace)]
    if base.pop("traced") or not run.pop("traced"):
        raise ValueError("expected one control and one trace")
    controls, trials = base.pop("trials"), run.pop("trials")
    if base != run or not trials:
        raise ValueError("service identities differ or no trials")
    path, = trace.glob("*.tsv")
    gpu, api = list(records(path)), list(records(path.with_suffix(".api")))
    groups = {}
    for ref, trial in zip(controls, trials, strict=True):
        if any(ref[k] != trial[k] for k in ("width", "length", "tokens")):
            raise ValueError("batch shape or output changed")
        stats = account(trial, gpu, api)
        stats.update(control=ref["end"]-ref["start"], dispatch=max(ref["dispatch_ms"])*1e6)
        key = f'{trial["width"]}x{trial["length"]}'
        groups.setdefault(key, []).append(dict(tokens=trial["tokens"], **stats))
    for key, rows in groups.items():
        values = [median(t[field] for t in rows)/1e6 for field in
                  ("control", "dispatch", "wall", "kernel", "gemm", "memory", "launch_api",
                   "exposed_launch", "gap")]
        print(key, *("%.4f" % v for v in values))
    return dict(base, nanoseconds=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "trace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.control, args.trace))+"\n")
