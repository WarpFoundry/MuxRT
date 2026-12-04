"""Measure end-to-end delivery of precomputed package outputs through a fixed worker."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def worker():
    frames = {}
    for line in sys.stdin:
        frame = json.loads(line)
        op = frame["op"]
        if op == "infer":
            size = frame["request"]["input"]
            if size not in frames:
                frames[size] = json.dumps(dict(ok=dict(phase="forward", output=list(range(size)),
                                                       telemetry={"items": size})), separators=(",", ":"))
            print(frames[size], flush=True)
        else:
            reply = dict(abi=1, stateless_infer=True) if op == "hello" else {}
            print(json.dumps(dict(ok=reply)), flush=True)
        if op == "unload":
            return


def measure(binary, sizes, repeats):
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import measured_service

    catalog = dict(version=1, devices={"cpu": 512}, plugins={"replay": dict(
        program=sys.executable, args=[str(Path(__file__).resolve()), "--worker"])},
        plans=[dict(id="copy", model="copy", tasks=["copy"], compute=["cpu"], plugin="replay",
                    resident_mib={"cpu": 1}, session_mib={}, work_mib={})])
    rows = []
    with TemporaryDirectory() as tmp:
        with measured_service(Path(tmp), catalog, dict(os.environ), binary=binary.resolve()) as (sock, digest):
            for size in sizes:
                expected = list(range(size))
                samples = []
                for i in range(-4, repeats):
                    start = perf_counter_ns()
                    reply = call(sock, dict(id=f"{size}-{i}", task="copy", input=size))
                    elapsed_us = (perf_counter_ns() - start) / 1000
                    assert reply["ok"] == expected
                    if i >= 0:
                        samples.append(elapsed_us)
                rows.append(dict(items=size, latency_us=samples))
    return dict(controller_sha256=digest, rows=rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("control", "candidate", "output"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--requests", type=int, default=24)
        args = parser.parse_args()
        arms = ("control", "candidate", "candidate", "control", "candidate", "control", "control", "candidate")
        results = [dict(arm=arm, **measure(getattr(args, arm), (16, 4096, 65536), args.requests))
                   for arm in arms]
        args.output.write_text(json.dumps(results) + "\n")
