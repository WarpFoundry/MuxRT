"""Verify staggered foreground delivery against every background token and turn."""
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from sustained_openings import (BACKGROUND_TOKENS, BUDGET, CASES, FIRST_MS,
                                FOREGROUND_GROUPS, PERIODS_MS)


def streams(t, groups, length):
    rows, sent = t["rows"], t["sent"]
    if len(rows) != 4*(groups+1) or len(sent) != groups+1 or any(a >= b for a, b in zip(sent, sent[1:])):
        raise ValueError("invalid burst schedule")
    for i, r in enumerate(rows):
        n = length if i < 4 else 1
        times = r["ns"]
        if (len(times) != n or len(r["tokens"]) != n or times[0] <= sent[i//4]
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError("truncated stream or invalid clock")
        if any(type(v) is not int or v < 0 for v in r["tokens"]):
            raise ValueError("invalid token")
        stages = []
        previous = previous_end = -1
        paused = False
        for turn, start, end, hint, phase, count in r["turns"]:
            if (turn <= previous or start < previous_end or end < start
                    or (hint is not None and not start <= hint <= end)):
                raise ValueError("inconsistent service clocks")
            previous, previous_end = turn, end
            if paused and phase != "decode":
                raise ValueError("missing resumed decode")
            paused = phase == "decode_layers"
            if phase == "decode_layers":
                if hint is None or count or not stages:
                    raise ValueError("invalid decode pause")
            elif count == 1:
                stages.append(phase)
            else:
                raise ValueError("unexpected progress")
        if paused or stages != ["prefill"] + ["decode"]*(n-1):
            raise ValueError("lost token or phase")
    turns = rows[0]["turns"]
    if any([x[:2]+x[3:] for x in r["turns"]] != [x[:2]+x[3:] for x in turns] for r in rows[1:4]):
        raise ValueError("background batch split")
    return rows, sent, turns


def trial(t, schedule):
    rows, sent, turns = streams(t, len(schedule), 64)
    delays, pauses = [], 0
    for i, after in enumerate(schedule, 1):
        fg = rows[i*4:i*4+4]
        end = max(r["ns"][-1] for r in fg)
        if any(not r["ns"][after-1] < sent[i] < r["ns"][after] for r in rows[:4]):
            raise ValueError("foreground submitted outside decode interval")
        front = fg[0]["turns"][0]
        if any(len(r["turns"]) != 1 or r["turns"][0][:2] != front[:2] for r in fg):
            raise ValueError("foreground batch split")
        pos = after + pauses
        prior, following = turns[pos:pos+2]
        if not prior[0] < front[0] < following[0] or not prior[2] <= front[1] < following[1]:
            raise ValueError("foreground missed its next boundary")
        if prior[4] == "decode_layers":
            if following[4] != "decode" or any(end >= r["ns"][after] for r in rows[:4]):
                raise ValueError("missing continuation")
            pauses += 1
        delays.append((end-sent[i])/1e6)
    if len(turns) != 64+pauses:
        raise ValueError("unaccounted pause")
    return delays, pauses, max(r["ns"][-1] for r in rows[:4])/1e6


def fixed_trial(t, period):
    rows, sent, turns = streams(t, FOREGROUND_GROUPS, BACKGROUND_TOKENS)
    if t["period_ms"] != period or not 0 <= sent[0] < FIRST_MS*1_000_000:
        raise ValueError("wrong submission schedule")
    deadlines = [(FIRST_MS + i*period)*1_000_000 for i in range(FOREGROUND_GROUPS)]
    jitter = [actual-target for actual, target in zip(sent[1:], deadlines, strict=True)]
    if min(jitter) < 0 or max(jitter) >= period*1_000_000:
        raise ValueError("missed a submission interval")
    ends, delays, outstanding, service = [], [], [], []
    for i, scheduled in enumerate(deadlines, 1):
        group = rows[4*i:4*i+4]
        if len({r["turns"][0][0] for r in group}) != 1:
            raise ValueError("foreground batch split")
        # A shared turn covers all four rows. Count it once, up to the
        # final receipt, independently of the client's scheduling clock.
        if len({r["turns"][0][1] for r in group}) != 1:
            raise ValueError("inconsistent foreground dispatch")
        start = group[0]["turns"][0][1]
        service.append((max(r["turns"][0][2] for r in group) - start)/1000)
        # Include the writer's scheduling delay in response time. Outstanding
        # groups include the one in service and exclude the new arrival.
        outstanding.append(sum(end > scheduled for end in ends))
        ends.append(max(r["ns"][-1] for r in group))
        delays.append((ends[-1]-scheduled)/1e6)
    if any(x >= y for x, y in zip(ends, ends[1:])):
        raise ValueError("foreground group overtook its predecessor")
    if any(not r["ns"][0] < sent[1] < sent[-1] < r["ns"][-1] for r in rows[:4]):
        raise ValueError("background did not span arrivals")
    horizon = deadlines[-1] + period*1_000_000
    delivered = sum(deadlines[0] <= ns < horizon for row in rows[:4] for ns in row["ns"])
    gap = max(b-a for row in rows[:4] for a,b in zip(row["ns"], row["ns"][1:]))
    wall = max(row["ns"][-1] for row in rows[:4])
    # Check the shared turn sequence before using a gap as evidence of
    # intervening foreground service. Count each batch only once.
    clock = sorted(turn[0] for row in rows[::4] for turn in row["turns"])
    if any(b != a + 1 for a, b in zip(clock, clock[1:])):
        raise ValueError("missing or duplicate service turn")
    aged = [current for previous, current in zip(turns, turns[1:])
            if current[0] - previous[0] > 2]
    return dict(aged=len(aged), aged_hints=sum(x[3] is not None for x in aged),
                aged_pauses=sum(x[4] == "decode_layers" for x in aged),
                period=period, delays=delays, prior=max(outstanding), late=max(jitter)/1e6,
                service=mean(service), progress=delivered, gap=gap/1e6, wall=wall/1e6,
                pauses=sum(x[4]=="decode_layers" for x in turns))


def summarize_fixed(samples):
    for index in (0, 1):
        for period in sorted(set(PERIODS_MS), reverse=True):
            batch = [t for arm, t in samples if arm == index and t["period"] == period]
            ms = sorted(v for t in batch for v in t["delays"])
            def avg(key):
                return mean(t[key] for t in batch)

            def peak(key):
                return max(t[key] for t in batch)

            print(index, period, "ms, within 24", sum(v<=24 for v in ms), "mean/p95",
                  round(mean(ms), 3), round(ms[ceil(.95*len(ms))-1], 3), "prior", peak("prior"),
                  "mean foreground turn ms", round(avg("service"), 3),
                  "tokens during arrivals", avg("progress"), "max gap ms", round(peak("gap"), 2),
                  "background tok/s", round(4000*BACKGROUND_TOKENS/avg("wall"), 2),
                  "max jitter ms", round(peak("late"), 3), "pauses", sum(t["pauses"] for t in batch))


def audit(data, reference=None):
    fixed = "periods_ms" in data
    samples_fixed = []
    if fixed and (data["periods_ms"] != list(PERIODS_MS) or "after" in data):
        raise ValueError("wrong periods")
    if not fixed and data["after"] != list(CASES[data["seed"]]):
        raise ValueError("wrong workload")
    if [r["index"] for r in data["runs"]] != [0, 1, 1, 0]:
        raise ValueError("wrong order")
    if len(data["plans"]) != 2 or len(data["slack"]) != 2 or len(data["binaries"]) != 2:
        raise ValueError("missing paired configuration")
    for base, candidate, slack in zip(*data["plans"], data["slack"], strict=True):
        if dict(base, files=None) != dict(candidate, files=None):
            raise ValueError("placement mismatch")
        if dict(base["files"], worker=None) != dict(candidate["files"], worker=None):
            raise ValueError("checkpoint mismatch")
        batch, = base["timing"]["batches"]
        if (batch["first_output_target_us"] != 24000 or batch["batch_width"] != 4
                or slack != max(0, 24000 - batch["first_output_us"])):
            raise ValueError("unexpected first output objective")
    if data["plans"][0] == data["plans"][1] and data["binaries"][0] == data["binaries"][1]:
        raise ValueError("identical releases")
    end = 0
    for run in data["runs"]:
        mem = run["gpu_memory"]
        if (not end < run["start"] < run["end"] or len(run["trials"]) != 8
                or mem["interval_ms"] != 20 or mem["active_samples"] < 2
                or mem["budget_mib"] != BUDGET or not 0 < mem["peak_bytes"] <= BUDGET*2**20):
            raise ValueError("invalid process measurements")
        end = run["end"]
        tokens = [[row["tokens"] for row in t["rows"]] for t in run["trials"]]
        if reference is None:
            reference = tokens
        if tokens != reference:
            raise ValueError("changed output")
        if fixed:
            samples_fixed.extend((run["index"], fixed_trial(t, period))
                                 for t, period in zip(run["trials"], PERIODS_MS, strict=True))
            continue
        samples, pauses, wall = zip(*(trial(t, data["after"]) for t in run["trials"]))
        ms = sorted(v for group in samples for v in group)
        print(run["index"], "pauses", sum(pauses), "within 24 ms", sum(v<=24 for v in ms),
              "mean/p95 ms", round(mean(ms), 3), round(ms[ceil(.95*len(ms))-1], 3),
              "background tok/s", round(256000/mean(wall), 2), "MiB", mem["peak_bytes"]/2**20)
    if fixed:
        summarize_fixed(samples_fixed)
    return reference


if __name__ == "__main__":
    references = {}
    if len(sys.argv) < 2:
        raise SystemExit("supply at least one report path")
    for arg in sys.argv[1:]:
        path = Path(arg)
        read = gzip.open if path.suffix == ".gz" else open
        with read(path) as f:
            data = json.load(f)
        print(path.name)
        key = (data["seed"], "periods_ms" in data)
        digest, reference = references.get(key, (data["packets"], None))
        if digest != data["packets"]:
            raise ValueError("changed input packets")
        references[key] = digest, audit(data, reference)
