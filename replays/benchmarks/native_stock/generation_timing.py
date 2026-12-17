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
    pending = {}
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
        # A partial forward already spent device time on a pending token.
        # Use only measured forward intervals as a conservative lower bound.
        resumed = False
        for request, stage, _, count in rows:
            old, width = pending.pop(request, (0, len(rows)))
            if old:
                resumed = True
                if width != len(rows):
                    width = 0
                if len(steps) > 1:
                    if not width or sample.get("cap") != "auto" or not request.startswith("0-"):
                        raise ValueError("ineligible multi-step resume")
                    cost = old + steps[0]["forward_ns"]
                    if any(step["end_ns"] + cost >= grant * 1e6 for step in steps[:-1]):
                        raise ValueError("continued without full token allowance")
            if stage == "decode_layers":
                pending[request] = ((0 if count else old) + steps[-1]["forward_ns"],
                                    len(rows) if count else width)
        run = timing["run_ns"]
        if type(run) is not int or not isfinite(ms) or not previous <= run <= round(ms * 1e6):
            raise ValueError("worker interval outside host turn")
        guarded = timing.get("guarded", False)
        if type(guarded) is not bool or (guarded and (
                not key.startswith("0-") or phase != "decode" or sample.get("cap") != "auto"
                or sample.get("variant") == "previous" or not 4 <= len(steps) < 8)):
            raise ValueError("invalid early return")
        yield dict(turn=turn, resumed=resumed, background=key.startswith("0-"), phase=phase, attempts=len(steps),
                   guarded=guarded,
                   grant=grant, host=ms, run=run / 1e6, forward=totals[0] / 1e6,
                   forwards_ms=[step["forward_ns"] / 1e6 for step in steps],
                   ends_ms=[step["end_ns"] / 1e6 for step in steps],
                   commit=totals[1] / 1e6, sample=totals[2] / 1e6,
                   other=(run - sum(totals)) / 1e6, outside=ms - run / 1e6)


def projected_stop(turn):
    """First earlier return from recorded prefixes, excluding the actual final step.

    The trace samples each end just before the decision. This simulation
    cannot recover the small intervening delay or later scheduling effects.
    """
    costs = []
    previous = 0
    for end in turn["ends_ms"][:-1]:
        cost = end - previous
        if (len(costs) >= 3 and cost - max(costs) > max(costs) - min(costs)
                and end + cost < turn["grant"] <= end + 2 * cost):
            return len(costs) + 1
        previous = end
        costs.append(cost)
    return None


def report(data, control):
    if not data["trace"] or not data.get("slice_ms"):
        raise ValueError("expected timed trace")
    tokens = verify(data)
    if control:
        if data.get("previous_worker") != control.get("previous_worker"):
            raise ValueError("different comparison modes or previous workers")
        if "previous_worker" in data and (data["worker"], data["host"]) != (control["worker"], control["host"]):
            raise ValueError("changed candidate or host in paired worker comparison")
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
    if control and data.get("graph_segments") != control.get("graph_segments"):
        raise ValueError("different graph checkpoint policies")
    groups = defaultdict(list)
    print("background cap turns attempts host_p95/p99_ms median_forward/commit/sample/other/outside_us "
          "host_over_slice worker_over_slice worker_over_grant guarded")
    for sample in data["runs"]:
        turns = list(intervals(sample, data["slice_ms"]))
        steady = [r for r in turns if r["background"] and r["phase"].startswith("decode")]
        variant = sample.get("variant", sample["cap"])
        groups[data["models"][sample["direction"]], variant].extend(steady)
        over = [r for r in steady if r["host"] > data["slice_ms"]]
        print(data["models"][sample["direction"]], variant, len(steady),
              sum(r["attempts"] for r in steady), tails([r["host"] for r in steady]),
              "/".join(f"{median(r[k] for r in steady)*1000:.3f}"
                       for k in ("forward", "commit", "sample", "other", "outside")),
              len(over), sum(r["run"] > data["slice_ms"] for r in over),
              sum(r["run"] > r["grant"] for r in steady), sum(r["guarded"] for r in steady))
        resumed = [r for r in steady if r["resumed"]]
        if resumed:
            print("resumed", len(resumed), "continued", sum(r["attempts"] > 1 for r in resumed),
                  "continued over grant", sum(r["attempts"] > 1 and r["run"] > r["grant"] for r in resumed))
        if variant in ("auto", "previous"):
            affected = [(r, n) for r in steady if (n := projected_stop(r)) is not None]
            print("projected earlier turns", len(affected),
                  "deferred attempts", sum(r["attempts"] - n for r, n in affected),
                  "originally over grant", sum(r["run"] > r["grant"] for r, _ in affected))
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
