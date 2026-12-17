"""Verify the actual decode boundaries exercised in two vs four graph replay."""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path

from decode_load import compare


def boundaries(row, depth, parts):
    # A multi-step turn may emit earlier tokens before pausing the next one.
    # At the same committed length, only the layer number may advance.
    valid = {depth * i // parts for i in range(1, parts)}
    counts = Counter()
    last = -1
    prior = None
    commits = row["commits"]
    for pos, layer in row.get("decode_layers", []):
        if (type(pos) is not int or not last < pos < len(commits) - 1
                or type(layer) is not int or layer not in valid):
            raise ValueError("invalid checkpoint")
        _, cached = commits[pos]
        if (not cached or cached < 64 or cached >= 63 + len(row["tokens"])
                or (prior is not None and (cached, layer) <= prior)):
            raise ValueError("invalid pending decode")
        prior = cached, layer
        last = pos
        counts[layer] += 1
    return counts


def verify(service, trace):
    compare(service, trace)
    depths = trace["checkpoint_depths"]
    if ("previous_worker" not in trace or set(depths) != set(trace["models"])
            or any(type(d) is not int or d < 4 for d in depths.values())):
        raise ValueError("missing comparison or layer counts")
    mode = trace.get("graph_segments", "4")  # Initial fixed-four archive predates the field.
    if mode not in ("auto", "4"):
        raise ValueError("unknown checkpoint mode")
    totals = {}
    for s in trace["runs"]:
        model = trace["models"][s["direction"]]
        parts = 2 if s["variant"] == "previous" else 4
        for key, row in s["rows"].items():
            name = row["plan"].split("@")[0]
            counts = boundaries(row, depths[name], parts)
            if key.startswith("0-"):
                totals.setdefault((model, parts), Counter()).update(counts)
    for (model, parts), counts in totals.items():
        # Automatic polling can legitimately stay at the midpoint on a cheap shape.
        expected = 2 if mode == "auto" else parts
        if not {depths[model] * i // expected for i in range(1, expected)} <= set(counts):
            raise ValueError("missing background checkpoints")
        print(model, 2 if parts == 2 else mode, "segments, session receipts by layer",
              dict(sorted(counts.items())))
    if mode == "auto" and all(len(c) == 1 for c in totals.values()):
        raise ValueError("no quarter boundaries observed in automatic replay")
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("service", type=Path)
    cli.add_argument("trace", type=Path)
    args = cli.parse_args()
    with gzip.open(args.service) as service, gzip.open(args.trace) as trace:
        verify(json.load(service), json.load(trace))
