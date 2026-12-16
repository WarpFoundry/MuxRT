"""Check warm interruptions, output continuity and latency from raw client receipts."""
from pathlib import Path
from statistics import mean
import sys

from check_shared_placement import read


def prefill(trial, enabled):
    delay, rows = trial["delay"], trial["rows"]
    if delay <= 0 or [len(r["tokens"]) for r in rows] != [8, 1, 1, 1, 1]:
        raise ValueError("invalid prefill workload")
    long = rows[0]["trace"]
    short = [r["trace"] for r in rows[1:]]
    if (any(len(t) != 1 or t[0][:2] != short[0][0][:2] for t in short)
            or any(r["ns"] <= delay for r in rows)):
        raise ValueError("missing short batch")
    opening, = short[0]
    if not (long[0][4] <= opening[3] < opening[4] <= long[1][3]
            and long[0][0] < opening[0] < long[1][0]):
        raise ValueError("short batch did not run between long turns")
    turn, phase, count, start, end, hint = long[0]
    if enabled:
        if phase != "prefill_layers" or count or hint is None or not start <= hint <= end:
            raise ValueError("missing partial turn or handoff publication")
    elif hint is not None:
        raise ValueError("unexpected publication")
    if ([t[1] for t in long[enabled:]] != ["prefill"] + ["decode"]*7
            or any(t[2] != 1 for t in long[enabled:])):
        raise ValueError("incomplete long request")
    return rows, max(r["ns"] for r in rows[1:])-delay, rows[0]["ns"]


def decode(rows, submit, after):
    for row, n in zip(rows, [64]*4 + [1]*4, strict=True):
        times = row["ns"]
        if (len(times) != n or len(row["tokens"]) != n or times[0] <= 0
                or any(x >= y for x, y in zip(times, times[1:]))):
            raise ValueError("invalid stream")
    end = max(r["ns"][0] for r in rows[4:])
    if (any(r["ns"][0] <= submit for r in rows[4:])
            or any(not r["ns"][after-1] < submit < r["ns"][after] < end < r["ns"][after+1]
                   for r in rows[:4])):
        raise ValueError("expected one intervening delivery per long stream")
    return rows, end-submit, max(r["ns"][-1] for r in rows[:4])


def check(root):
    a, b = read(root, "prefill"), read(root, "decode")
    plans, hinted = b["plans"]
    if (a["binary"] != b["binary"] or a["plans"] != [plans, plans]
            or a["slack"] != {"generate": 2983}
            or hinted != [dict(plans[0], opening_slack_us={}),
                           dict(plans[1], opening_slack_us=a["slack"])]):
        raise ValueError("release or placement mismatch")
    end = 0
    for data in (a, b):
        metrics = [[], []]
        reference = None
        for run, idx in zip(data["runs"], (0, 1, 1, 0), strict=True):
            mem = run["gpu_memory"]
            if (run["placement"] != idx or not end < run["start"] < run["end"]
                    or mem["budget_mib"] != 7100 or not 0 < mem["peak_bytes"] <= 7100*2**20
                    or mem["active_samples"] <= 0 or len(run["trials"]) != 8
                    or run.get("short_priority", 0)):
                raise ValueError("invalid service run")
            end = run["end"]
            tokens = []
            for i, trial in enumerate(run["trials"]):
                rows, short, long = (prefill(trial, idx) if data is a
                                     else decode(trial, run["submit_ns"][i], 14 + 6*i))
                tokens.extend(r["tokens"] for r in rows)
                metrics[idx].append((short/1e6, long/1e6, mem["peak_bytes"]/2**20))
            if reference is not None and tokens != reference:
                raise ValueError("generated token IDs changed")
            reference = tokens
        for idx, group in enumerate(metrics):
            short, long, peak = zip(*group, strict=True)
            print("prefill" if data is a else "decode", idx, "mean short/long ms",
                  round(mean(short), 3), round(mean(long), 3), "over 24 ms",
                  sum(t > 24 for t in short), "peak MiB", max(peak))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
