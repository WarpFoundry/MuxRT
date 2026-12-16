"""Summarize CUPTI kernel durations within matched client windows (not wall time)."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


def compact(directory, dest):
    run = json.loads((directory / "client.json").read_text())
    names = {}
    for t in run["trials"]:
        t["kernels"] = []
    for path in directory.glob("*.tsv"):
        with path.open() as f:
            for line in f:
                a, b, gx, bx, name = line.rstrip().split("\t")
                start, end = int(a), int(b)
                for t in run["trials"]:
                    if t["start"] <= start < t["end"]:
                        if not start < end <= t["end"]:
                            raise ValueError("kernel crosses request boundary")
                        t["kernels"].append([start-t["start"], end-start,
                                             names.setdefault(name, len(names)), int(gx), int(bx)])
                        break
    run["names"] = list(names)
    with gzip.open(dest, "xt") as f:
        json.dump(run, f, separators=(",", ":"))


def read(path):
    with gzip.open(path, "rt") as f:
        run = json.load(f)
    expected = [(w, s, n) for w in (1, 4) for s in (128, 512) for n in (17, 1, 17, 17, 1)]
    trials = run["trials"]
    if [(t["width"], t["size"], t["n"]) for t in trials] != expected:
        raise ValueError("unexpected schedule")
    for t in trials:
        if [len(row) for row in t["tokens"]] != [t["n"]] * t["width"]:
            raise ValueError("incomplete replies")
        times = Counter()
        for offset, duration, index, gx, bx in t["kernels"]:
            if not (0 <= offset < offset + duration <= t["end"] - t["start"] and duration > 0):
                raise ValueError("invalid kernel timing")
            times[run["names"][index]] += duration
        if not times:
            raise ValueError("missing trace")
        t["times"] = times
    return run


def compare(a, b):
    rt = b["runtime"]
    if (a["engine"] != "muxrt" or b["engine"] != "vllm"
            or any(a[key] != b[key] for key in ("files", "gpu"))
            or a["bf16_reduction"] != "full" or rt["reduction"]["bf16_reduced"]
            or rt["quantization"] is not None or rt["speculative"] or rt["prefix"]
            or rt["temperature"] != 0 or rt["dtype"] != "torch.bfloat16"
            or rt["kv_dtype"] != "torch.bfloat16" or a["sessions"] != rt["sequences"]
            or a["context"] != rt["max_len"]):
        raise ValueError("incompatible runs")
    for i in range(0, 20, 5):
        left, right = [r["trials"][i+1:i+5] for r in (a, b)]
        diff = sum(x != y for t, u in zip(left, right)
                   for row, ref in zip(t["tokens"], u["tokens"]) for x, y in zip(row, ref))
        print(left[0]["width"], left[0]["size"], "token differences", diff)
        for label, rows in (("muxrt", left), ("vllm", right)):
            first = rows[0]["times"] + rows[3]["times"]
            delta = rows[1]["times"] + rows[2]["times"]
            delta.subtract(first)
            for phase, totals, divisor in (("first", first, 2e6), ("step", delta, 32e6)):
                name, ns = totals.most_common(1)[0]
                print(label, phase, round(sum(totals.values())/divisor, 3),
                      round(ns/divisor, 3), name[:75])
            print("kernel counts", [len(t["kernels"]) for t in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    paths = []
    for engine in ("mux", "vllm"):
        dest = args.directory / (engine + ".json.gz")
        if args.compact:
            compact(args.directory / engine, dest)
        paths.append(dest)
    compare(*map(read, paths))
