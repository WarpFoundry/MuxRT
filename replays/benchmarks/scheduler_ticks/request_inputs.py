"""Compare service ingress for cooperative packages receiving token and sample arrays."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmark import service_job


def replay(previous, current):
    rows = []
    order = [previous, current, current, previous, current, previous, previous, current]
    for start, binary in enumerate(order):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "fixture.py").write_text(
                "def load(context):\n    return lambda task, values: [len(values), sum(values)]\n"
            )
            env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), CUDA_VISIBLE_DEVICES="")
            with service_job(folder, binary, env) as call:
                for length in (16, 8192, 65536):
                    values = [(index * 47) % 16381 for index in range(length)]
                    expected = [length, sum(values)]
                    samples = []
                    for i in range(-16, 60):
                        job = dict(id=f"{length}-{i}", model="tick-cost", task="rsi-generate", input=values)
                        begin = perf_counter_ns()
                        received = call(job)
                        elapsed_us = (perf_counter_ns() - begin) / 1000
                        assert received == expected
                        if i >= 0:
                            samples.append(elapsed_us)
                    rows.append(dict(start=start, arm="current" if binary == current else "previous",
                                     length=length, output=expected, latency_us=samples))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    records = replay(args.previous.resolve(), args.current.resolve())
    args.output.write_text(json.dumps(records) + "\n")
