"""Verify both layout policies, matched service clocks and every forced output token."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

from check_client_burst import intervals, measure_stream, read, verify
from check_four import DIGEST, ROOT, SEED
from staggered_panel import four_panel, identity, schedule_digest

WORKERS = dict(base="031c2aa7b70c42db249d5d4b693f6a89c7823e206ed42ec3e17f8714a5274c1d",
               new="e56565b2d9d4ca5444ea1baa755eb2b874ec72d21a7c10c37eb3d3d3e8a72001")
CASES = [(128,), (1024,), (15, 124), (123, 257), (512, 512), (512, 513), (960, 960),
         (1, 16, 129), (128,)*4, (45, 489, 63, 666), (512,)*4, (960,)*4, (1024,)*4]


def kernels(rows):
    changes = []
    for case, row in zip(CASES, rows, strict=True):
        if tuple(row["lengths"]) != case:
            raise ValueError("different split workload")
        times = []
        for arm in ("baseline", "candidate"):
            values = row["samples_ms"][arm]
            if len(values) != 12 or any(not isfinite(t) or t <= 0 for t in values):
                raise ValueError("invalid graph samples")
            if row["median_ms"][arm] != median(values):
                raise ValueError("invalid median")
            times.append(median(values))
        changes.append(100*(1-times[1]/times[0]))
    return changes


def service(root, model, mode):
    panel = four_panel(model, SEED)
    if schedule_digest(panel) != DIGEST:
        raise ValueError("different panel")
    expected = dict(identity(model), seed=SEED, schedule=DIGEST)
    control = read(ROOT/"refresh/shared-client", mode+"-muxrt")
    _, _, output, _ = measure_stream(panel, control.pop("trials"))
    verify(control, expected, "muxrt", mode)
    for suffix in ("", "-reverse"):
        results = []
        for key, worker in WORKERS.items():
            report = read(root, mode+"-"+key+suffix)
            trials = report.pop("trials")
            if report != dict(control, worker=worker):
                raise ValueError("changed configuration")
            rates, costs, tokens, _ = measure_stream(panel, trials)
            if tokens != output:
                raise ValueError("generation changed including forced continuations")
            results.append((rates, costs))
            print(mode+suffix, key, [round(r, 3) for r in rates])
        (old, x), (new, y) = results
        print("gain %", [round(100*(b/a-1), 3) for a, b in zip(old, new, strict=True)],
              "paired 95% intervals", [(round(a, 3), round(b, 3)) for a, b in intervals(x, y)])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    for policy in ("fixed", "width"):
        sweep = read(args.root, policy+"-sweep")
        if sweep != dict(lengths_per_slot=1024, slots=4, output_elements=1024*4*32*128):
            raise ValueError("missing four-way KV sweep")
        print(policy, "time reduction %", [round(x, 2) for x in kernels(read(args.root, policy+"-result"))])
    service(args.root, args.bf16, "bf16")
    service(args.root, args.nvfp4, "nvfp4")
