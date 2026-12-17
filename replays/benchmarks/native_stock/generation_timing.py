"""Audit one native execution interval per scheduler turn in a decode_load trace."""
import argparse
from collections import defaultdict
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median

from decode_load import tails, verify


def intervals(sample, slice_ms):
    turns, measurements = defaultdict(list), {}
    for key, row in sample["rows"].items():
        if [i for i, phase in enumerate(row["phases"]) if phase == "cache_wait"] != row.get("waits", []):
            raise ValueError("inconsistent cache wait")
        if not set(row["timings"]).issubset(map(str, row["turns"])):
            raise ValueError("orphan execution timing")
        previous = -1
        for turn, phase, ms, (tokens, _) in zip(row["turns"], row["phases"], row["turn_ms"],
                                               row["commits"], strict=True):
            if turn <= previous:
                raise ValueError("non-monotonic scheduler turn")
            previous = turn
            if phase == "cache_wait":
                if str(turn) in row["timings"] or tokens:
                    raise ValueError("blocked row reported execution")
                continue
            turns[turn].append((key, phase, ms, tokens))
            if str(turn) in row["timings"]:
                if turn in measurements:
                    raise ValueError("duplicate batch timing")
                measurements[turn] = row["timings"][str(turn)]
    if set(turns) != set(measurements):
        raise ValueError("missing execution timing")
    for turn, rows in sorted(turns.items()):
        timing = measurements[turn]
        steps = timing["steps"]
        grant = timing["grant_ms"]
        if (timing["width"] != len(rows) or not 0 <= grant <= slice_ms
                or not 1 <= len(steps) <= 8):
            raise ValueError("invalid batch width, grant or step count")
        key, phase, ms, _ = rows[0]
        for request, stage, elapsed, count in rows:
            if (elapsed != ms or request[0] != key[0] or stage not in
                    ("prefill", "prefill_layers", "decode", "decode_layers")
                    or count + int(stage.endswith("_layers")) != len(steps)):
                raise ValueError("mismatched batch or suspended forward")
        previous = 0
        totals = [0, 0, 0]
        for index, step in enumerate(steps, 1):
            values = [step[k] for k in ("forward_ns", "commit_ns", "sample_ns")]
            if (any(type(v) is not int or v < 0 for v in values + [step["end_ns"]])
                    or previous + sum(values) > step["end_ns"]):
                raise ValueError("invalid or overlapping worker intervals")
            # The fit check runs after end_ns. Its slowest step cannot be
            # shorter than the mean of all steps so far. This lower bound
            # holds even though the fit check itself has no timestamp.
            if index < len(steps) and step["end_ns"] * (index + 1) >= grant * 1e6 * index:
                raise ValueError("continued with insufficient budget")
            previous = step["end_ns"]
            totals = [a + b for a, b in zip(totals, values)]
        run = timing["run_ns"]
        if type(run) is not int or not isfinite(ms) or not previous <= run <= round(ms * 1e6):
            raise ValueError("worker interval outside host turn")
        yield dict(turn=turn, background=key.startswith("0-"), phase=phase, attempts=len(steps),
                   grant=grant, host=ms, run=run / 1e6, forward=totals[0] / 1e6,
                   forwards_ms=[step["forward_ns"] / 1e6 for step in steps],
                   ends_ms=[step["end_ns"] / 1e6 for step in steps],
                   commit=totals[1] / 1e6, sample=totals[2] / 1e6,
                   other=(run - sum(totals)) / 1e6, outside=ms - run / 1e6)


def report(data, control):
    if not data["trace"] or not data.get("slice_ms"):
        raise ValueError("expected timed trace")
    tokens = verify(data)
    if control:
        for field in ("duration", "slice_ms", "models"):
            if data[field] != control[field]:
                raise ValueError("different replay")
        for source, target in zip(data["releases"], control["releases"], strict=True):
            if {k: v for k, v in source.items() if k != "worker"} != {
                    k: v for k, v in target.items() if k != "worker"}:
                raise ValueError("different model artifacts")
        if (data["runs"][0]["gpu_memory"]["budget_mib"] != control["runs"][0]["gpu_memory"]["budget_mib"]
                or tokens != verify(control)):
            raise ValueError("different budget or outputs")
    groups = defaultdict(list)
    print("background cap turns attempts host_p95/p99_ms median_forward/commit/sample/other/outside_us "
          "host_over_slice worker_over_slice worker_over_grant")
    for sample in data["runs"]:
        turns = list(intervals(sample, data["slice_ms"]))
        steady = [r for r in turns if r["background"] and r["phase"].startswith("decode")]
        groups[data["models"][sample["direction"]], sample["cap"]].extend(steady)
        over = [r for r in steady if r["host"] > data["slice_ms"]]
        print(data["models"][sample["direction"]], sample["cap"], len(steady),
              sum(r["attempts"] for r in steady), tails([r["host"] for r in steady]),
              "/".join(f"{median(r[k] for r in steady)*1000:.3f}"
                       for k in ("forward", "commit", "sample", "other", "outside")),
              len(over), sum(r["run"] > data["slice_ms"] for r in over),
              sum(r["run"] > r["grant"] for r in steady))
        for r in over:
            print("overrun", r)
    print("pooled background cap turns attempts mean_forward/commit/sample/other/outside_us "
          "host_p95/p99_ms max_host_ms max_worker_ms forward_pct")
    for (model, cap), rows in groups.items():
        host = [r["host"] for r in rows]
        costs = [sum(r[k] for r in rows) for k in ("forward", "commit", "sample", "other", "outside")]
        print(model, cap, len(rows), sum(r["attempts"] for r in rows),
              "/".join(f"{cost*1000/len(rows):.2f}" for cost in costs), tails(host),
              round(max(host), 3), round(max(r["run"] for r in rows), 3),
              round(100 * costs[0] / sum(host), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    report(json.loads(gzip.decompress(args.archive.read_bytes())),
           json.loads(gzip.decompress(args.control.read_bytes())) if args.control else None)
