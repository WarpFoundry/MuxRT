"""Locate the first BF16 cache mismatch at each shared prediction step."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from check_serial_scores import ROOT, read, serial_panel


def turns(path, panel):
    with path.open("rb") as src:
        for i, ((ids, count),) in enumerate([panel[0]]+panel, -1):
            for j in range(count):
                n = 1 if j else len(ids)
                x = np.fromfile(src, dtype=np.float32, count=2560)
                kv = np.fromfile(src, dtype=np.uint16, count=36*2*n*1024).reshape(36, 2, n, 1024)
                if i >= 0:
                    yield i, j, x, kv
        if src.read(1):
            raise ValueError("extra cache records")


def capture(folder):
    ref = read(ROOT, "bf16-scores")
    panel = serial_panel(ref["native"]["tokenizer"])
    result = {}
    for label in ("native", "stock"):
        run = json.loads((folder/(label+".json")).read_text())
        run["trials"] = [r["tokens"] for r, in run["trials"]]
        result[label] = run
    rows = [[] for _ in panel]
    native = turns(folder/"native.bin", panel)
    stock = turns(folder/"stock.bin", panel)
    for (i, j, x, kv), (_, _, y, other) in zip(native, stock, strict=True):
        if j >= len(ref["rows"][i]):
            continue
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("nonfinite hidden state")
        diff = (kv != other).sum(axis=3)
        starts = np.where(diff.any(axis=1), np.arange(36)[:, None], 36).min(axis=0)
        rows[i].append(dict(hidden=int((x != y).sum()), max_abs=float(abs(x-y).max()),
                            layers=diff.sum(axis=2).tolist(), first=starts.tolist(),
                            digests=[sha256(a).hexdigest() for a in (x, y, kv, other)]))
    result["rows"] = rows
    return result


def check(result):
    ref = read(ROOT, "bf16-scores")
    ref["native"]["worker"] = result["native"]["worker"]
    for label in ("native", "stock"):
        if result[label] != ref[label]:
            raise ValueError("changed replay "+label)
    panel = serial_panel(ref["native"]["tokenizer"])
    if result["rows"] != result["rows"][::-1]:
        raise ValueError("cache or hidden state changed on reverse pass")
    first = [Counter(), Counter()]
    totals = np.zeros((2, 36, 2), dtype=np.int64)
    for case, rows, shared in zip(panel, result["rows"], ref["rows"], strict=True):
        width = len(case[0][0])
        if len(rows) != len(shared):
            raise ValueError("changed shared prefix")
        for j, row in enumerate(rows):
            stage = int(j != 0)
            n = 1 if stage else width
            diff = np.asarray(row["layers"])
            starts = row["first"]
            x, y, kv, other = row["digests"]
            if (len(starts) != n or not 0 <= min(starts) <= max(starts) <= 36
                    or diff.shape != (36, 2) or diff.min() < 0 or diff.max() > n*1024
                    or min(starts) != next((k for k, r in enumerate(diff) if r.any()), 36)
                    or (kv == other) != (min(starts) == 36)
                    or (x == y) != (row["hidden"] == 0)
                    or not 0 <= row["hidden"] <= 2560
                    or (row["hidden"] == 0) != (row["max_abs"] == 0)):
                raise ValueError("inconsistent cache comparison")
            first[stage].update(starts)
            totals[stage] += diff
        if len(rows) < 64:
            print("split", width, len(rows), rows[-1]["hidden"], rows[-1]["first"], rows[-1]["max_abs"])
    for phase, counts, diff in zip(("prefill", "decode"), first, totals):
        print(phase, sum(counts.values()), counts, "first four layers", diff[:4].tolist())
    return first, totals


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        result = capture(args.capture)
        check(result)
        (args.capture/"summary.json").write_text(json.dumps(result)+"\n")
    else:
        check(read(ROOT, "bf16-cache"))
