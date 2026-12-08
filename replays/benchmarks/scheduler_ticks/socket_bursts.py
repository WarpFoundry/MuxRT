"""Measure admission and completion for simultaneous requests through the Unix service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter_ns

from benchmark import ROOT, service_job


def sample(path, gate, ident):
    job = {"id": ident, "model": "tick-cost", "task": "rsi-generate", "input": {"steps": 3}}
    frame = json.dumps({"submit": job}).encode() + b"\n"
    gate.wait()
    start = perf_counter_ns()
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(10)
        connection.connect(str(path))
        connection.sendall(frame)
        with connection.makefile("rb") as replies:
            accepted = json.loads(replies.readline())
            ack = perf_counter_ns()
            result = json.loads(replies.readline())
            end = perf_counter_ns()
    assert accepted["accepted"] and accepted["id"] == ident, accepted
    assert result["id"] == ident and len(result["ok"]) == 3, result
    return [(ack - start) / 1000, (end - start) / 1000]


def replay(binary, width, waves, warmups):
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    samples = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(Path(__file__).with_name("fixture.py"), root / "fixture.py")
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), CUDA_VISIBLE_DEVICES="")
        with service_job(root, binary, env, expected_sha256=digest), ThreadPoolExecutor(width) as clients:
            gate = Barrier(width)
            for wave in range(-warmups, waves):
                pending = [clients.submit(sample, root / "service.sock", gate, f"wave-{wave}-{slot}")
                           for slot in range(width)]
                rows = [future.result() for future in pending]
                if wave >= 0:
                    samples.extend(rows)
    summary = {}
    for index, name in enumerate(("accepted_us", "completed_us")):
        values = [row[index] for row in samples]
        summary[name] = dict(p50=median(values), p95=quantiles(values, n=100, method="inclusive")[94])
    return dict(controller_sha256=digest, width=width, waves=waves, warmups=warmups,
                summary=summary, samples_us=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--waves", type=int, default=200)
    parser.add_argument("--warmups", type=int, default=20)
    args = parser.parse_args()
    if args.width < 1 or args.waves < 2 or args.warmups < 0:
        parser.error("positive width, at least two waves and nonnegative warmups required")
    args.output.write_text(json.dumps(replay(args.binary.resolve(), args.width, args.waves, args.warmups)) + "\n")
