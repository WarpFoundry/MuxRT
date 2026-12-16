"""Verify staggered foreground delivery against every background token and turn."""
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from sustained_openings import BUDGET, CASES


def trial(t, schedule):
    rows, sent = t["rows"], t["sent"]
    if len(rows) != 36 or len(sent) != 9 or any(a >= b for a, b in zip(sent, sent[1:])):
        raise ValueError("invalid burst schedule")
    for i, r in enumerate(rows):
        n = 64 if i < 4 else 1
        times = r["ns"]
        if (len(times) != n or len(r["tokens"]) != n or times[0] <= sent[i//4]
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError("truncated stream or invalid clock")
        stages = []
        for turn, start, end, hint, phase, count in r["turns"]:
            if end < start or (hint is not None and not start <= hint <= end):
                raise ValueError("inconsistent service clocks")
            if phase == "decode_layers":
                if hint is None or count or not stages:
                    raise ValueError("invalid decode pause")
            elif count == 1:
                stages.append(phase)
            else:
                raise ValueError("unexpected progress")
        if stages != ["prefill"] + ["decode"]*(n-1):
            raise ValueError("lost token or phase")
    turns = rows[0]["turns"]
    if any([x[:2]+x[3:] for x in r["turns"]] != [x[:2]+x[3:] for x in turns] for r in rows[1:4]):
        raise ValueError("background batch split")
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


def audit(data, reference=None):
    if data["after"] != list(CASES[data["seed"]]):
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
        samples, pauses, wall = zip(*(trial(t, data["after"]) for t in run["trials"]))
        ms = sorted(v for group in samples for v in group)
        print(run["index"], "pauses", sum(pauses), "within 24 ms", sum(v<=24 for v in ms),
              "mean/p95 ms", round(mean(ms), 3), round(ms[ceil(.95*len(ms))-1], 3),
              "background tok/s", round(256000/mean(wall), 2), "MiB", mem["peak_bytes"]/2**20)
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
        key = data["seed"]
        digest, reference = references.get(key, (data["packets"], None))
        if digest != data["packets"]:
            raise ValueError("changed input packets")
        references[key] = digest, audit(data, reference)
