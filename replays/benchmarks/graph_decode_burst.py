"""Time the complete frozen 15-token GPU continuation with a private probe."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from builders.graph.wire import channel
from .graph_baseline import LENGTHS, NEW, check_package, digest, panel, request
from .graph_kv_replay import histories


def measure(host, folder, cases, captured, *, branches=False):
    with TemporaryDirectory() as work:
        log = Path(work)/"events"
        env = dict(os.environ, MUXRT_CACHE=work, MUXRT_PROBE_LOG=str(log))
        for key in ("MUXRT_PROBE_CAPTURE", "MUXRT_PROBE_BRANCHES", "MUXRT_MEASURE_WORKER_STEPS", "CUDA_INJECTION64_PATH",
                    "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "MUXRT_CPU_PLACEMENT"):
            env.pop(key, None)
        if captured:
            env["MUXRT_PROBE_CAPTURE"] = "1"
        if branches:
            env["MUXRT_PROBE_BRANCHES"] = "1"
        with channel([host, "stream", folder/"deploy.json", "--reuse"], env=env) as proc:
            replies = [request(proc, True, prompt, str(i)) for i, (_, prompt) in enumerate(cases)]
        events = [json.loads(line) for line in log.read_text().splitlines()]
        if len(events) != len(cases):
            raise ValueError("missing burst measurements")
        return [dict(case=i, length=n, **reply, **times)
                for i, ((n, _), reply, times) in enumerate(zip(cases, replies, events, strict=True))
                if i >= 2*len(LENGTHS)]


def summarize(runs, frozen):
    order = [(run["frontend"], run["capture"]) for run in runs]
    if order != [("onnx", False), ("onnx", True), ("pt2", True), ("pt2", False)]:
        raise ValueError("expected direct/capture/capture/direct")
    groups = {n: dict(direct=[], first=[], warm=[]) for n in LENGTHS}
    for run in runs:
        for sample, (case, prompt, ids) in zip(run["samples"], frozen, strict=True):
            n = len(prompt)
            if (sample["case"], sample["length"], sample["ids"]) != (case, n, ids):
                raise ValueError("different decode history")
            if run["capture"]:
                first, *warm = sample["launch_ms"]
                if (len(warm) != 3 or sample["nodes"] < NEW-1
                        or not all(math.isfinite(x) and x > 0 for x in warm)):
                    raise ValueError("incomplete capture")
                groups[n]["first"].append(first)
                groups[n]["warm"].append(median(warm))
            else:
                groups[n]["direct"].append(sample["direct_ms"])
    result = {}
    for n, group in groups.items():
        if any(len(v) != 16 or not all(math.isfinite(x) and x > 0 for x in v) for v in group.values()):
            raise ValueError("incomplete or invalid timing panel")
        row = {name: median(values) for name, values in group.items()}
        result[n] = dict(row, speedup=row["direct"]/row["warm"])
    return result


def compare_branches(runs, frozen):
    # Keep the same ABBA ordering and validate every trajectory in both arms.
    normalized = []
    counts = set()
    for run in runs:
        samples = []
        for sample in run["samples"]:
            first, *warm = sample["launch_ms"]
            if (len(warm) != 3 or not all(math.isfinite(x) and x > 0 for x in [first, *warm])
                    or sample["nodes"] < NEW-1):
                raise ValueError("invalid branch timing")
            if run["branches"]:
                if sample.get("forks", 0) <= 0:
                    raise ValueError("missing independent branches")
            elif "forks" in sample:
                raise ValueError("unexpected parallel control")
            counts.add(sample["nodes"])
            samples.append(dict(sample, direct_ms=median(warm)))
        normalized.append(dict(frontend=run["frontend"], capture=run["branches"], samples=samples))
    if len(counts) != 1:
        raise ValueError("different kernel counts")
    return {n: dict(serial=row["direct"], branches=row["warm"], speedup=row["speedup"])
            for n, row in summarize(normalized, frozen).items()}


def main(args):
    reference = json.loads(gzip.decompress(args.reference.read_bytes()))
    frozen = list(histories(args.source, reference))
    cases = panel(args.source, reference["seed"])
    runs = []
    for fmt, capture in (("onnx", False), ("onnx", True), ("pt2", True), ("pt2", False)):
        folder = args.pair/fmt
        identity = check_package(args.source, folder, json.loads(args.audit.read_bytes()),
                                 capacity=reference["capacity"], profiled=True)
        if (identity != dict(reference["identity"], worker_sha256=identity["worker_sha256"])
                or identity["worker_sha256"] != digest(args.probe)
                or identity["direct_stream"]["turns"] < NEW-1):
            raise ValueError("need matching single-command plan and probe")
        if args.compare_branches:
            runs.append(dict(frontend=fmt, branches=capture,
                             samples=measure(args.host, folder, cases, True, branches=capture)))
        else:
            runs.append(dict(frontend=fmt, capture=capture, samples=measure(args.host, folder, cases, capture)))
    summary = compare_branches if args.compare_branches else summarize
    print(json.dumps(dict(identity=identity, reference_sha256=digest(args.reference),
                          host_sha256=digest(args.host), runs=runs, gpu_ms=summary(runs, frozen)),
                     allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "pair", "source", "audit", "reference", "probe"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--compare-branches", action="store_true")
    main(parser.parse_args())
