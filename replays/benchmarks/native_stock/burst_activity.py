"""Attribute isolated BF16 first deliveries and streamed decode to CUPTI activity."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

from check_activity_trace import window
from check_client_burst import measure_stream, verify
from staggered_panel import burst_panel, identity, schedule_digest, sequence_groups
from vllm_runtime import bf16_kv_bytes


def intervals(run, panel):
    _, costs, _, _ = measure_stream(panel, run["trials"], len(panel[0]), run["single"])
    spans = []
    for field in ("single", "trials"):
        starts = run["starts"][field]
        for start, (first, remaining, end, tokens) in zip(starts, costs, strict=True):
            if field == "single":
                spans.append((start, start+first, "first", 1))
            else:
                spans.append((start+end-remaining, start+end, "decode", tokens))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("overlapping client intervals")
    return spans


def attribute(spans, records):
    starts = [s[0] for s in spans]
    events = [[] for _ in spans]
    names = {}
    for a, b, x, block, name in records:
        if b <= a:
            raise ValueError("invalid activity duration")
        # A kernel may straddle the last first delivery. Keep only the
        # intersection with the observed interval in window().
        i = max(0, bisect_right(starts, a)-1)
        while i < len(spans) and starts[i] < b:
            if a < spans[i][1]:
                events[i].append((a, b-a, names.setdefault(name, len(names)), x, block))
            i += 1
    totals = {}
    symbols = list(names)
    for (lo, hi, phase, units), batch in zip(spans, events, strict=True):
        counts, times = window(batch, symbols, lo, hi)
        summary, kernels = totals.setdefault(phase, (Counter(), Counter()))
        summary.update(counts)
        summary["units"] += units
        kernels.update(times)
    return totals


def records(directory):
    for path in directory.glob("*.tsv"):
        with path.open() as stream:
            for line in stream:
                a, b, x, block, name = line.rstrip().split("\t")
                yield int(a), int(b), int(x), int(block), name


def report(directory, model, profile, width):
    run = json.loads((directory/"client.json").read_text())
    panel = burst_panel(sequence_groups(model, profile, run["seed"])[0], width)
    expected = dict(identity(model), schedule=schedule_digest(panel))
    kv = bf16_kv_bytes(json.loads((model/"config.json").read_text()), 4)
    verify(run, expected, run["engine"], "bf16", kv)
    totals = attribute(intervals(run, panel), records(directory))
    print(run["engine"], run.get("profile"), run.get("layout"))
    for phase, (counts, times) in totals.items():
        divisor = 1e6*counts["units"]/(width if phase == "decode" else 1)
        print(phase, "ms per burst" if phase == "first" else "ms per width outputs",
              {k: round(counts[k]/divisor, 4) for k in ("wall", "kernel", "memory", "gap")})
        for name, ns in times.most_common():
            print(f"  {ns/divisor:.5f} {name}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("directory", "model", "profile"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--width", type=int, choices=range(1, 5), default=4)
    report(**vars(parser.parse_args()))
