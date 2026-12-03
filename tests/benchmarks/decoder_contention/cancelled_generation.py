"""Time cancellation of a running MTP generation and delivery of the next request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def run(engine, deployment, row, offsets):
    config = json.loads(deployment.read_text())
    config["models"][0]["worker_cpus"] = list(range(8))
    package = Path(config["models"][0]["path"])
    model = json.loads((package / "muxrt_model.json").read_text())["model"]
    def job(ident, limit):
        return dict(id=ident, model=model, task="rsi-generate",
                    input=dict(input_ids=row["input_ids"], output_tokens=limit, stop_ids=[248046]))
    with TemporaryDirectory() as tmp, serve(Path(tmp), config, dict(os.environ), binary=engine) as sock:
        expected = row["token_ids"][0]
        for i in range(2):
            warm = call(sock, job(f"warm-{i}", 256))
            assert warm.get("ok", {}).get("token_ids") == [expected], warm.get("error")
        plan = warm["plan"]
        def grant():
            owners = call(sock, {"resources": True})["owners"]
            return [o["reserved_mib"] for o in owners if o["kind"] == "resident" and o["plan"] == plan]
        fixed = grant()
        assert len(fixed) == 1
        observations = []
        for i, offset in enumerate(offsets):
            ident = f"background-{i}"
            with socket.socket(socket.AF_UNIX) as conn, ThreadPoolExecutor(1) as pool:
                conn.settimeout(5)
                conn.connect(str(sock))
                conn.sendall(json.dumps({"submit": job(ident, 256)}).encode() + b"\n")
                with conn.makefile() as stream:
                    assert json.loads(stream.readline())["accepted"]
                    accepted = perf_counter_ns()
                    def read_completion():
                        response = json.loads(stream.readline())
                        return response, perf_counter_ns()
                    cancelled = pool.submit(read_completion)
                    sleep(offset / 1000.)
                    begin = perf_counter_ns()
                    receipt = call(sock, {"cancel": ident})
                    acknowledged = perf_counter_ns()
                    assert receipt.get("cancel_requested"), receipt
                    foreground = call(sock, job(f"foreground-{i}", 8))
                    finished = perf_counter_ns()
                    terminal, stopped = cancelled.result()
            assert terminal.get("error_kind") == "cancelled", terminal
            assert foreground.get("ok", {}).get("token_ids") == [expected[:8]], foreground
            assert grant() == fixed
            observations.append(dict(offset_ms=offset, scheduled_age_ms=(begin-accepted)/1e6,
                                     cancel_ack_ms=(acknowledged-begin)/1e6,
                                     cancel_final_ms=(stopped-begin)/1e6,
                                     next_response_ms=(finished-acknowledged)/1e6,
                                     next_dispatch_ms=foreground["first_dispatch_ms"]))
        return dict(plan=plan, grant=fixed[0], foreground_tokens=expected[:8], requests=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "reference", "previous", "current", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with gzip.open(args.reference, "rt") as src:
        row = next(r for r in map(json.loads, src) if len(r["token_ids"][0]) == 256)
    results = {"prompt": row["id"], "previous": [], "current": []}
    for i, arm in enumerate(("previous", "current", "current", "previous")):
        offsets = [30, 45, 60, 75] * 2
        if i >= 2:
            offsets.reverse()
        results[arm].append(run(getattr(args, arm).resolve(), args.deployment, row, offsets))
    args.output.write_text(json.dumps(results, indent=2) + "\n")
