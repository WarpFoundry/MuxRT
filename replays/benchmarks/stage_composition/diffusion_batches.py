"""Replay overlapping DDIM requests against one resident fixed-grant CUDA instance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def trial(root, binary, worker):
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"),
               MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
    model = dict(path=str(ROOT / "src/products/muxrt/examples/latent_denoiser"), device="gpu",
                 max_sessions=4, prewarm=False, worker_python=str(worker))
    deployment = {"models": [model]}
    with measured_service(root, deployment, env, binary=binary) as (sock, digest):
        def submit(index):
            request = dict(id=f"row-{index}", task="sample-latent", trace=True,
                           input=dict(noise=[0.5 + index / 16, -0.25]))
            before = perf_counter_ns()
            reply = call(sock, request)
            return reply, (perf_counter_ns() - before) / 1e6

        expected = [submit(i)[0]["ok"] for i in range(8)]

        def resident():
            owners = call(sock, {"resources": True})["owners"]
            owner, = [item for item in owners if item["kind"] == "resident"]
            return owner

        owner = resident()
        instance = call(sock, {"instances": True})["instances"][owner["plan"]]
        grant = instance["load_report"]["fixed_memory"]["reserved_mib"]
        assert grant == owner["reserved_mib"]
        by_width = {}
        samples = []
        with ThreadPoolExecutor(8) as clients:
            for repeat in range(-2, 20):
                turns = {}
                for i, (reply, elapsed) in enumerate(clients.map(submit, range(8))):
                    assert reply.get("ok") == expected[i], reply
                    if repeat >= 0:
                        samples.append(elapsed)
                        for event in reply["trace"]:
                            turns[event["dispatch_us"]] = event["batch_width"]
                for width in turns.values():
                    by_width[width] = by_width.get(width, 0) + 1
        after = resident()
        assert after["plan"] == owner["plan"] and after["reserved_mib"] == grant
        assert max(by_width) > 1
        return dict(controller_sha256=digest, request_ms=samples, turns_by_width=by_width,
                    fixed_mib=grant, outputs=expected, bindings=instance["load_report"]["stage_bindings"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "worker", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    runs = []
    for arm in ("control", "candidate", "candidate", "control"):
        with TemporaryDirectory() as path:
            run = trial(Path(path), getattr(args, arm).resolve(), args.worker.absolute())
        if runs:
            assert all(run[k] == runs[0][k] for k in ("fixed_mib", "bindings", "outputs"))
        runs.append(dict(arm=arm, **run))
    args.output.write_text(json.dumps(runs) + "\n")
