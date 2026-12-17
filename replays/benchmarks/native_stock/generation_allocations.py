"""Compare native generation headers against a previous checkout, without a GPU."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).with_suffix(".cpp")
ROOT = SOURCE.parents[3]
HEADERS = ("src/platform/native/include", "src/plugins/llm/execution/native/include")
ORDER = ("previous", "current", "current", "previous")


def collect(previous, cpu):
    env = os.environ.copy()
    env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
    results = dict(cpu=cpu, receipts={}, allocations={}, times=[])
    with TemporaryDirectory() as folder:
        for name, tree in (("previous", previous), ("current", ROOT)):
            includes = [f"-I{tree / header}" for header in HEADERS]
            binary = Path(folder) / name
            flags = ["c++", "-std=c++17", "-O3", *includes, str(SOURCE)]
            subprocess.run([*flags, "-o", binary], check=True)
            out = subprocess.check_output([binary, "--dump"], env=env)
            results["receipts"][name] = sha256(out).hexdigest()
            counted = binary.with_suffix(".count")
            subprocess.run([*flags, "-DCOUNT_ALLOCATIONS", "-o", counted], check=True)
            results["allocations"][name] = subprocess.check_output([counted], env=env, text=True)
        for name in ORDER * 6:
            out = subprocess.check_output(["taskset", "-c", str(cpu), Path(folder) / name],
                                          env=env, text=True)
            results["times"].append([name, out])
    return results


def parse(text, fields):
    rows = {}
    for line in text.splitlines():
        width, cap, *values = map(int, line.split())
        if len(values) != fields or min(values) <= 0 or (width, cap) in rows:
            raise ValueError("bad measurement")
        rows[width, cap] = values
    if set(rows) != {(w, c) for w in (1, 4) for c in (1, 4, 8)}:
        raise ValueError("missing case")
    return rows


def verify(data):
    if (data["receipts"]["previous"] != data["receipts"]["current"]
            or tuple(name for name, _ in data["times"]) != ORDER * 6):
        raise ValueError("different output or run order")
    times = defaultdict(list)
    for name, text in data["times"]:
        for key, (ns,) in parse(text, 1).items():
            times[name, key].append(ns)
    old, new = (parse(data["allocations"][k], 2) for k in ORDER[:2])
    print("width cap calls_old/new bytes_old/new median_us_old/new latency_change_pct")
    for key in sorted(old):
        if any(a >= b for a, b in zip(new[key], old[key])):
            raise ValueError(f"no allocation reduction at {key}")
        a, b = [median(times[k, key]) / 1000 for k in ORDER[:2]]
        print(*key, old[key][0], new[key][0], old[key][1], new[key][1],
              round(a, 2), round(b, 2), round((b/a - 1)*100, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if args.previous:
        args.output.write_text(json.dumps(collect(args.previous, args.cpu), indent=2) + "\n")
    verify(json.loads(args.output.read_text()))
