"""ABBA replay of BF16 prefill across partial and full token tiles."""
from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from activity_trace import panel
from client_burst import service, streamed
from staggered_panel import identity, schedule_digest


LENGTHS = (256, 257, 263, 288, 289, 320, 352, 384, 416, 480, 512)


def run(binary, model, cases, budget):
    report = dict(identity(model), schedule=schedule_digest(cases), trials=[])
    with TemporaryDirectory() as tmp:
        os.environ["MUXRT_CACHE"] = str(Path(tmp) / "cache")
        with service(model, binary, Path(tmp), report, fixed_tokens=1, budget=budget) as proc:
            for i, case in enumerate(cases * 5):
                rows = streamed(proc, model, case, i)
                if len(rows) != 1 or len(rows[0]["tokens"]) != 1:
                    raise ValueError("expected one completed request")
                if i >= len(cases):
                    report["trials"].append([len(case[0][0]), rows[0]["tokens"][0], rows[0]["ns"][0]])
    return report


def check(directory):
    reports = [json.loads(gzip.decompress((directory / f"{i}.json.gz").read_bytes())) for i in range(4)]
    for key in ("schedule", "files", "sessions", "context", "profile", "layout", "bf16_reduction",
                "native_limit_mib", "plugin", "gpu", "version"):
        if any(r[key] != reports[0][key] for r in reports):
            raise ValueError(f"{key} changed")
    if reports[0]["worker"] == reports[1]["worker"]:
        raise ValueError("identical worker binaries")
    if reports[0]["bf16_reduction"] != "full":
        raise ValueError("expected full BF16 reductions")
    for report in reports:
        mem = report["gpu_memory"]
        if not mem["active_samples"] or not 0 < mem["peak_bytes"] <= report["native_limit_mib"] * 2**20:
            raise ValueError("missing or excessive device memory")
    for i in (0, 1):
        if reports[i]["worker"] != reports[3-i]["worker"]:
            raise ValueError("worker changed between repeats")
    trials = [r["trials"] for r in reports]
    expected = [n for n in LENGTHS for _ in range(3)] * 4
    if [row[0] for row in trials[0]] != expected:
        raise ValueError("incomplete sweep")
    for rows in zip(*trials, strict=True):
        if any(row[:2] != rows[0][:2] or row[2] <= 0 for row in rows):
            raise ValueError("token or length mismatch")
    print(directory.name, reports[0]["layout"], [r["gpu_memory"]["peak_bytes"] // 2**20 for r in reports])
    for partial in (True, False):
        times = [sum(t for n, _, t in rows if (n > 256 and (n - 1) % 64 < 32) == partial)
                 for rows in trials]
        print("partial" if partial else "control", "time reduction %",
              round(100 * (1 - (times[1] + times[2]) / (times[0] + times[3])), 2))
    for length in LENGTHS:
        old, new = [mean(t for i in pair for n, _, t in trials[i] if n == length) / 1e6
                    for pair in [(0, 3), (1, 2)]]
        print(length, round(old, 3), round(new, 3), round(100 * (1 - new / old), 2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("before", "after", "model", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    directory = args.out / args.model.name
    directory.mkdir(parents=True)
    groups = panel(args.model, 1)
    cases = [[(ids[:n], 1)] for n in LENGTHS
             for group in groups if len(group) == 1
             for ids, _ in group if len(ids) == 512]
    if len(cases) != 3 * len(LENGTHS):
        raise ValueError("missing input cases")
    for i, binary in enumerate((args.before, args.after, args.after, args.before)):
        report = run(binary, args.model, cases, args.budget)
        (directory / f"{i}.json.gz").write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))
    check(directory)
