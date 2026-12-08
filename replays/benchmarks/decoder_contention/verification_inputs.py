"""Record host-visible verifier inputs in a diagnostic service run on frozen prompts."""

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from replays.benchmarks.stage_composition.panel import generation_input, start_ready, worker_receipt
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def capture(deployment, reference, binary, count, cap, stops, graph_timing):
    env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1")
    with gzip.open(reference, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if not 1 <= count <= len(rows):
        raise ValueError("request count must fit the frozen panel")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = json.loads(subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment], env=env))
        (plan,) = config["plans"]
        command = config["plugins"][plan["plugin"]]
        script, = command["args"]
        wrapper = Path(__file__).with_name("verification_worker.py").resolve()
        marker, captures = root / "record", root / "calls.jsonl"
        command["args"] = [str(wrapper), script, str(marker), str(captures)]
        if graph_timing:
            command["args"].append("--graph-timing")
        with measured_service(root, config, env, binary=binary.resolve()) as (sock, digest):
            instance = start_ready(sock, plan["id"])
            receipt = worker_receipt(instance)
            verified = 0
            marker.touch()
            for row in rows[:count]:
                data = generation_input("spec-generate", row["input_ids"], cap, stops)
                reply = call(sock, dict(id=row["id"], task="spec-generate", input=data))
                assert reply["ok"]["token_ids"] == row["token_ids"][0], reply
                verified += reply["ok"]["verification_steps"]
        observed = [json.loads(line) for line in captures.read_text().splitlines()]
        assert 0 < len(observed) <= verified  # A final target-only round can bypass the helper.
        report = dict(controller_sha256=digest, plan=plan["id"], worker=receipt,
                    requests=[r["id"] for r in rows[:count]], verification_steps=verified, calls=observed,
                      max_output_tokens=cap, explicit_stop_ids=stops)
        if graph_timing:
            report["graph_ms_by_packet"] = [json.loads(line) for line in captures.with_suffix(".graphs").read_text().splitlines()]
            assert len(report["graph_ms_by_packet"]) == len(observed) and any(report["graph_ms_by_packet"])
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("deployment", "reference", "binary", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--stop-id", type=int, action="append", default=[])
    parser.add_argument("--graph-timing", action="store_true", help="record completed CUDA graph intervals at the host verification boundaries")
    args = parser.parse_args()
    evidence = capture(args.deployment, args.reference, args.binary, args.requests, args.tokens, args.stop_id, args.graph_timing)
    with gzip.open(args.output, "wt") as stream:
        json.dump(evidence, stream)
