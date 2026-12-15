"""Validate grouped continuation, token parity and timing from grouped_handoff.py."""
import gzip
import json
import sys
from pathlib import Path

from grouped_handoff import SHAPES


def check(path):
    control = {}
    groups = [[], []]
    reader = gzip.open if str(path).endswith(".gz") else open
    with reader(Path(path), "rt") as source:
        records = [json.loads(line) for line in source]
    assert len(records) == 216
    for ordinal, record in enumerate(records):
        block, index = divmod(ordinal, 54)
        index -= 4
        enabled = int(block in (1, 2))
        shape = index % len(SHAPES)
        assert (record["block"], record["index"], record["enabled"], record["shape"]) == (
            block, index, enabled, shape)
        rows = record["rows"]
        tokens = [r[1] for r in rows]
        assert len(rows) == 4 and all(len(t) == 8 for t in tokens)
        assert control.setdefault(shape, tokens) == tokens, (block, index)
        for i, (accepted, _, trace) in enumerate(rows):
            paused = enabled and index >= 0 and i < 2
            phases = ["prefill_layers"] if paused else []
            assert [s[0] for s in trace] == phases + ["prefill"] + ["decode"]*7
            assert trace[-8][5] == (*SHAPES[shape], 33, 49)[i]
            assert all(s[3] == 2 and accepted <= s[1] <= s[2] for s in trace)
            assert all(a[2] <= b[1] for a, b in zip(trace, trace[1:]))
            if paused:
                phase, start, end, width, hint, layers = trace[0]
                assert start <= hint <= end and layers in range(4, 36, 4)
                assert max(r[2][-1][2] for r in rows[2:]) <= trace[1][1]
        if index < 0:
            continue
        background, foreground = rows[:2], rows[2:]
        for _, _, trace in background:
            assert all(trace[0][1] < r[0] < trace[0][2] <= r[2][0][1] for r in foreground)
        groups[enabled].append(dict(
            wait=max(t[0][1]-a for a, _, t in foreground),
            first=max(t[0][2]-a for a, _, t in foreground),
            finish=max(t[-1][2]-a for a, _, t in foreground),
            background=max(t[-1][2]-a for a, _, t in background),
            wall=record["wall_us"]))
    for enabled, runs in enumerate(groups):
        print("enabled", enabled, "tokens/s", round(32e6*len(runs)/sum(r["wall"] for r in runs), 3))
        for name in runs[0]:
            values = sorted(r[name] for r in runs)
            print(name, *(values[p-1]/1000 for p in (50, 95, 99)))


if __name__ == "__main__":
    check(sys.argv[1])
