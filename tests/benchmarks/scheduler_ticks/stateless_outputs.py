"""Measure end-to-end delivery of precomputed package outputs through a fixed worker."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def reference_output(size, kind):
    if kind == "integer":
        return list(range(size))
    # Deterministic finite binary64 values near the range of normalized embeddings.
    return [((i * 65537) % 104729 - 52364) / 104729 for i in range(size)]


def worker(kind, encode_each, trace_resources):
    frames = {}
    encode = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode
    for line in sys.stdin:
        frame = json.loads(line)
        op = frame["op"]
        if op == "infer":
            size = frame["request"]["input"]
            if size not in frames:
                payload = reference_output(size, kind)
                telemetry = {"items": size}
                if trace_resources:
                    telemetry["provider_samples"] = payload
                reply = dict(ok=dict(phase="forward", output=size if trace_resources else payload,
                                     telemetry=telemetry))
                frames[size] = reply if encode_each else encode(reply)
            print(encode(frames[size]) if encode_each else frames[size], flush=True)
        else:
            reply = dict(abi=1, stateless_infer=True) if op == "hello" else {}
            print(json.dumps(dict(ok=reply)), flush=True)
        if op == "unload":
            return


def measure(binary, sizes, repeats, kind="integer", encode_each=False, trace_resources=False):
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import measured_service

    catalog = dict(version=1, devices={"cpu": 512}, plugins={"replay": dict(
        program=sys.executable, args=[str(Path(__file__).resolve()), "--worker", kind] + (["--encode-each"] if encode_each else [])
        + (["--trace-resources"] if trace_resources else []))},
        plans=[dict(id="copy", model="copy", tasks=["copy"], compute=["cpu"], plugin="replay",
                    resident_mib={"cpu": 1}, session_mib={}, work_mib={})])
    rows = []
    with TemporaryDirectory() as tmp:
        with measured_service(Path(tmp), catalog, dict(os.environ), binary=binary.resolve()) as (sock, digest):
            for size in sizes:
                expected = reference_output(size, kind)
                samples = []
                work_us = []
                for i in range(-4, repeats):
                    start = perf_counter_ns()
                    reply = call(sock, dict(id=f"{size}-{i}", task="copy", input=size, trace=trace_resources))
                    elapsed_us = (perf_counter_ns() - start) / 1000
                    if trace_resources:
                        assert reply["ok"] == size
                        row, = reply["trace"]
                        assert row["resources"] == {"provider_samples": expected, "items": size}
                    else:
                        assert reply["ok"] == expected
                    if i >= 0:
                        samples.append(elapsed_us)
                        work_us.append(reply["work_ms"] * 1000)
                rows.append(dict(items=size, latency_us=samples, work_us=work_us))
    return dict(controller_sha256=digest, kind=kind, encode_each=encode_each, rows=rows,
                **({"trace_resources": True} if trace_resources else {}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2] if len(sys.argv) > 2 else "integer", "--encode-each" in sys.argv[2:], "--trace-resources" in sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("control", "candidate", "output"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--requests", type=int, default=24)
        parser.add_argument("--kind", choices=("integer", "float"), default="integer")
        parser.add_argument("--encode-each", action="store_true",
                            help="serialize the precomputed output inside every worker turn")
        parser.add_argument("--trace-resources", action="store_true",
                            help="deliver the same numeric payload in the turn trace instead of the model output")
        parser.add_argument("--sizes", type=int, nargs="+", default=(16, 4096, 65536))
        args = parser.parse_args()
        if args.requests < 1 or min(args.sizes) < 0:
            parser.error("provide positive repetitions and nonnegative output sizes")
        arms = ("control", "candidate", "candidate", "control", "candidate", "control", "control", "candidate")
        results = [dict(arm=arm, **measure(getattr(args, arm), args.sizes, args.requests, args.kind, args.encode_each, args.trace_resources))
                   for arm in arms]
        args.output.write_text(json.dumps(results) + "\n")
