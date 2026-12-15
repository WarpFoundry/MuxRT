"""Audit scale coverage, live pack counters and full NVFP4 retention."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_pack_midpoints import DATA as MIDPOINTS, check as check_midpoints
from check_wide_rms import DATA, RESULT, check, identity, read

ROOT = DATA/"direct"
WORKER = "7b51c50d14af5d582ab3d7fa8259af68944e29f14208ca612095fb17c115e4d9"


def scales():
    return read(MIDPOINTS/"midpoints", "run")["scales"]


def verify(rows, expected):
    if [r[0] for r in rows] != sorted(set(expected.values())):
        raise ValueError("different global scales")
    for _, total, old, direct in rows:
        if not (0 < total <= 126*0x7f80 and 0 <= old <= total and direct == 0):
            raise ValueError("invalid count or direct division error")
    print("magnitudes", sum(r[1] for r in rows), "reciprocal differences",
          [(g, n) for g, _, n, _ in rows if n])


def coverage(g):
    import numpy as np
    peaks = (np.arange(0x7f80, dtype=np.uint32) << 16).view(np.float32)
    code = np.arange(127)
    e4m3 = np.where(code < 8, code/512., (8+code%8)*np.exp2(code//8-10))
    boundary = (e4m3[1:]+e4m3[:-1])/2
    with np.errstate(over="ignore"):
        scaled = (peaks/np.float32(6))*np.float32(g)
    # At the upper edge of an even bin, include the midpoint itself.
    left = np.searchsorted(scaled, boundary, side="left")
    right = np.searchsorted(scaled, boundary, side="right")
    end = np.append(np.where(code[:-1]%2 == 0, right, left), len(peaks))
    return int(end[1:][np.diff(end)>0].sum())


def report(model):
    source = read(MIDPOINTS/"midpoints", "run")
    check_midpoints(source)
    files = identity(model)["files"]
    if files != source["files"] or files != read(RESULT, "nvfp4-quality-final")["files"]:
        raise ValueError("different checkpoint")
    rows = [json.loads(line) for line in (ROOT/"cases.jsonl").read_text().splitlines()]
    verify(rows, source["scales"])
    if any(coverage(g) != total for g, total, _, _ in rows):
        raise ValueError("different reachable scale coverage")
    if [(g, n) for g, _, n, _ in rows if n] != [(64, 42), (224, 88)]:
        raise ValueError("different reciprocal errors")
    errors = []
    for held in (False, True):
        counts = json.loads((ROOT/("holdout" if held else "")/"counts.json").read_text())
        if counts != ([136854, 120142, 0] if held else [161254, 138098, 0]):
            raise ValueError("different live code counts")
        print("live changes at scales 64, 224 and other", counts)
        _, failed = check(model, held, candidate="direct", worker_hash=WORKER)
        errors.append(failed)
    if any(errors):
        raise SystemExit("Direct packing failed retention")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?")
    args = parser.parse_args()
    if args.model:
        report(args.model)
    else:
        print(*sorted(set(scales().values())))
