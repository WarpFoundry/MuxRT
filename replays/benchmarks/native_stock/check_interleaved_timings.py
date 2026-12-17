"""Audit matched inputs, timing publications and native service results."""
from hashlib import sha256
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
import sys

from interleaved_timings import BUDGETS, LENGTHS, TABLES, WARM, requests


def audit(report):
    runs = report["runs"]
    workers = report["workers"]
    options = report["options"]
    budget = BUDGETS[options["muxrt_resident_layout"]]
    depth = int(options["muxrt_resident_layout"].split("-")[-1])
    key, variants, reuse = ("panel", 6, 51) if depth == 23 else ("direct", 3, 61)
    if (options["bf16_reduction"] != "full" or len(workers) != 2 or workers[0] == workers[1]
            or [r["arm"] for r in runs] != [0, 1, 1, 0]):
        raise ValueError("inconsistent comparison")
    panel = requests(report["model"], report["seed"])
    if sha256(b"".join(x for _,x in panel)).hexdigest() != report["packets"]:
        raise ValueError("input mismatch")
    expected = [n for n,_ in panel]
    tokens = [v[1] for v in runs[0]["rows"]]
    end = 0
    for run in runs:
        arm = run["arm"]
        mem = run["gpu_memory"]
        if (not end < run["start"] < run["end"] or mem["budget_mib"] != budget
                or mem["interval_ms"] != 20 or mem["active_samples"] < 2
                or not 0 < mem["peak_bytes"] <= budget*2**20
                or not 0 < run["used"] == runs[0]["used"] or run["restored"].get("panel_short") is not False
                or run["restored"].get("direct") is not False or any(run["restored"].values())):
            raise ValueError("invalid service run")
        end = run["end"]
        rows = run["rows"]
        if ([v[0] for v in rows] != expected or [v[1] for v in rows] != tokens
                or any(type(t)!=int or t<0 or not 0<ms<=ns/1e6 for _,t,ns,ms in rows)):
            raise ValueError("changed output or invalid clock")
        table = run[key]
        layout = next(((prefix, count) for prefix, (kind, count, size) in TABLES.items()
                       if kind == key and size == variants and table["tag"].startswith(prefix)), None)
        if (table["worker"] != workers[arm] or table["device"] != run["device"]
                or run["device"] != runs[0]["device"]
                or table["gpu_hash"] != runs[0][key]["gpu_hash"]
                or table["shape"] != [options["bf16_projection_bytes"], depth, 0]
                or layout is None or len(table["timings"]) != 4*layout[1]
                or table["tag"] != runs[arm][key]["tag"]
                or table["tag"][len(layout[0]):] != runs[0][key]["tag"].split("/", 5)[-1]):
            raise ValueError("wrong timing table")
        for n in LENGTHS:
            row = table["timings"][4*((n-1)//8)]
            active = 4 if key=="panel" else 3
            if not arm:
                if row != [-1]*variants+[0,0]:
                    raise ValueError("unexpected baseline publication")
            elif (len(row)!=variants+2 or any(not isfinite(t) or t<=0 for t in row[:active])
                  or row[active:] != [-1]*(variants-active)+[reuse,1]):
                raise ValueError("incomplete calibration")
    for arm in (0,1):
        group = [r for r in runs if r["arm"]==arm]
        times = sorted(v[2]/1e6 for r in group for v in r["rows"][WARM*len(LENGTHS):])
        print(key, report["seed"], arm, len(times), "mean/P95 ms", round(mean(times),4),
              round(times[ceil(.95*len(times))-1],4), "peak MiB",
              max(r["gpu_memory"]["peak_bytes"] for r in group)/2**20)
    return report["packets"], tokens


if __name__ == "__main__":
    if len(sys.argv)<2:
        raise SystemExit("provide one or more reports")
    seen = {}
    for path in map(Path, sys.argv[1:]):
        with (gzip.open if path.suffix==".gz" else open)(path) as f:
            data = json.load(f)
        result = audit(data)
        if seen.setdefault(data["seed"], result) != result:
            raise ValueError("changed workload or answers across layouts")
