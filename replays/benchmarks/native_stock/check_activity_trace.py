"""Partition client time into kernel, copy/set only and uncovered intervals."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from activity_trace import panel
from check_client_burst import read, verify
from check_kernel_trace import compact
from staggered_panel import identity, schedule_digest
from vllm_runtime import bf16_kv_bytes


def union(intervals):
    total = last = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return total


def window(events, names, lo, hi):
    kernels, memory, times = [], [], Counter()
    copied = 0
    for start, duration, index, x, _ in events:
        a, b = max(start, lo), min(start + duration, hi)
        if b <= a:
            continue
        name = names[index]
        if name in ("@copy", "@set"):
            memory.append((a, b))
            if name == "@copy" and a == start:
                copied += x
        else:
            kernels.append((a, b))
            times[name] += b - a
    if not kernels:
        raise ValueError("missing GPU kernel activity")
    busy = union(kernels)
    # The intervals have already been clipped, including any kernel
    # crossing the first-token boundary. Count edge gaps only once.
    activity = kernels + memory
    covered = union(activity)
    before = min(a for a, _ in activity) - lo
    after = hi - max(b for _, b in activity)
    gap = hi - lo - covered
    return Counter(wall=hi-lo, kernel=busy, memory=covered-busy, gap=gap,
                   before=before, between=gap-before-after, after=after,
                   launches=len(kernels), copied=copied), times


def boundaries(trial, case):
    rows = trial["rows"]
    end = trial["end"] - trial["start"]
    if ((trial["width"], trial["size"]) != (len(case), len(case[0][0]))
            or len(rows) != len(case) or max(r["ns"][-1] for r in rows) != end):
        raise ValueError("invalid trial shape or clock")
    for row, (_, count) in zip(rows, case, strict=True):
        ns = row["ns"]
        if (len(row["tokens"]) != count or len(ns) != count or ns[0] <= 0
                or any(a >= b for a, b in zip(ns, ns[1:]))):
            raise ValueError("invalid token stream")
    ready = max(r["ns"][0] for r in rows)
    if all(count == 1 for _, count in case):
        return ready, end, 0
    if any(r["ns"][-1] <= ready for r in rows):
        raise ValueError("no common decode window")
    return ready, end, sum(t > ready for r in rows for t in r["ns"])


def split(trial, names, case):
    ready, end, tokens = boundaries(trial, case)
    for start, duration, index, _, _ in trial["kernels"]:
        if not (0 <= start < start + duration <= end and 0 <= index < len(names)):
            raise ValueError("invalid activity interval")
    first = window(trial["kernels"], names, 0, ready)
    if ready == end:
        return (first,)
    decode = window(trial["kernels"], names, ready, end)
    decode[0]["tokens"] = tokens
    return first, decode


def compare(root, model, first_only=False):
    tokens = 1 if first_only else 17
    cases = panel(model, tokens)
    expected = dict(identity(model), schedule=schedule_digest(cases))
    kv = bf16_kv_bytes(json.loads((model/"config.json").read_text()), 4)
    outputs = {"plain": [], "traced": []}
    print("engine width size phase plain_ms traced_ms kernel_ms memory_only_ms gap_ms before_ms between_ms after_ms",
          "kernel_intervals copy_bytes plain_decode_tokens traced_decode_tokens top_ms symbol")
    for engine in ("muxrt", "vllm"):
        run = read(root, engine)
        verify(run, expected, engine, "bf16", kv, max_tokens=tokens)
        control = read(root/"plain", engine)
        verify(control, expected, engine, "bf16", kv, max_tokens=tokens)
        for key in ("version", "worker", "layout", "runtime"):
            if run.get(key) != control.get(key):
                raise ValueError("control configuration mismatch")
        clocks = [boundaries(t, case) for t, case in zip(control["trials"], cases, strict=True)]
        trials = run["trials"]
        parts = [split(t, run["names"], c) for t, c in zip(trials, cases, strict=True)]
        for label, data in (("plain", control), ("traced", run)):
            outputs[label].append([r["tokens"] for i, t in enumerate(data["trials"])
                                   if i % 3 for r in t["rows"]])
        if "@copy" not in run["names"]:
            raise ValueError("missing copy activity")
        for j in range(0, len(parts), 3):
            sample = clocks[j+1:j+3]
            plain = [sum(a for a, _, _ in sample)/2]
            if not first_only:
                plain.append(sum(b-a for a, b, _ in sample)*trials[j]["width"]/sum(n for _, _, n in sample))
            for phase, latency in enumerate(plain):
                (one, t1), (two, t2) = [p[phase] for p in parts[j+1:j+3]]
                values = one + two
                width = trials[j]["width"]
                divisor = values["tokens"]/width if phase else 2
                name, ns = (t1+t2).most_common(1)[0]
                print(engine, trials[j]["width"], trials[j]["size"], ("first", "step")[phase],
                      round(latency/1e6, 4), *(round(values[k]/divisor/1e6, 4) for k in ("wall", "kernel", "memory", "gap", "before", "between", "after")),
                      round(values["launches"]/divisor, 2), round(values["copied"]/divisor, 2),
                      sum(n for _, _, n in sample) if phase else 0, values["tokens"],
                      round(ns/divisor/1e6, 3), name[:85])
    for label, (left, right) in outputs.items():
        print(label, "changed sequences", sum(a != b for a, b in zip(left, right, strict=True)), len(left))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--first-only", action="store_true", help="require one output token per request")
    args = parser.parse_args()
    if args.compact:
        for source, dest in (("mux", "muxrt"), ("vllm", "vllm")):
            compact(args.directory/source, args.directory/(dest+".json.gz"))
    compare(args.directory, args.model, args.first_only)
