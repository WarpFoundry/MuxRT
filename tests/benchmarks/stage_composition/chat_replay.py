"""Compare public service chat responses with an archived model-worker run."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def replay(deployment, request, reference, binary, *, trace_transfers=False):
    expected = [reference["first_request"], *reference["warm"]]
    rows = []
    with TemporaryDirectory() as tmp, serve(
        Path(tmp), deployment, dict(os.environ), binary=binary
    ) as sock:
        (plan,) = call(sock, {"models": True})["plans"]
        for i, row in enumerate(expected):
            job = dict(id=f"chat-{i}", plan=plan, task="chat", input=request)
            start = perf_counter_ns()
            reply = call(sock, job)
            elapsed = (perf_counter_ns() - start) / 1e9
            if reply.get("ok") != row["output"]:
                state = call(sock, {"instances": True})
                raise ValueError(f"request {i} differs from reference: {reply}, {state}")
            rows.append(dict(wall_s=elapsed, output=reply["ok"]))
        result = dict(plan=plan, first=rows[0], warm=rows[1:])
        if trace_transfers:
            samples = []
            for i in range(2):
                reply = call(sock, dict(id=f"trace-{i}", plan=plan, task="chat", input=request, trace=True))
                if reply.get("ok") != expected[-1]["output"]:
                    raise ValueError(f"trace response differs from warm response: {reply}")
                tick = reply["trace"][-1]["resources"]
                samples.append(dict(transfers=tick["transfers"], retained=tick["retained_weight_bytes"]))
            result["transfer_samples"] = samples
        stop = call(sock, {"stop_model": plan})
        if "error" in stop:
            raise RuntimeError(stop)
        wait_for_state(sock, plan, lambda row: row["state"] == "unloaded")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "request", "reference", "binary", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--trace-transfers", action="store_true")
    args = cli.parse_args()
    result = replay(
        json.loads(args.deployment.read_text()),
        json.loads(args.request.read_text()),
        json.loads(args.reference.read_text()),
        args.binary.resolve(),
        trace_transfers=args.trace_transfers,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
