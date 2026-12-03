"""Time cancellation of a running speculative generation and delivery of the next request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from tests.benchmarks.stage_composition.panel import generated_tokens, generation_input
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def run(engine, deployment, row, offsets, task, stops):
    config = json.loads(deployment.read_text())
    config["models"][0]["worker_cpus"] = list(range(8))
    package = Path(config["models"][0]["path"])
    model = json.loads((package / "muxrt_model.json").read_text())["model"]
    def job(ident, limit):
        return dict(id=ident, model=model, task=task, input=generation_input(task, row["input_ids"], limit, stops))
    with TemporaryDirectory() as tmp, serve(Path(tmp), config, dict(os.environ), binary=engine) as sock:
        expected = row["token_ids"][0]
        limit = len(expected)
        for i in range(2):
            warm = call(sock, job(f"warm-{i}", limit))
            assert "ok" in warm and generated_tokens(task, warm["ok"]) == expected, (deployment, i, warm.get("error"))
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
                conn.sendall(json.dumps({"submit": job(ident, limit)}).encode() + b"\n")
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
            assert "ok" in foreground and generated_tokens(task, foreground["ok"]) == expected[:8], foreground
            assert grant() == fixed
            observations.append(dict(offset_ms=offset, scheduled_age_ms=(begin-accepted)/1e6,
                                     cancel_ack_ms=(acknowledged-begin)/1e6,
                                     cancel_final_ms=(stopped-begin)/1e6,
                                     next_response_ms=(finished-acknowledged)/1e6,
                                     next_dispatch_ms=foreground["first_dispatch_ms"]))
        stopped = call(sock, {"stop_model": plan})
        assert "error" not in stopped, stopped
        wait_for_state(sock, plan, lambda state: state["state"] == "unloaded")
        return dict(plan=plan, grant=fixed[0], foreground_tokens=expected[:8], requests=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "reference", "previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--current-deployment", type=Path, help="compare two package profiles on one service build")
    parser.add_argument("--task", choices=("rsi-generate", "spec-generate"), default="rsi-generate")
    parser.add_argument("--stop-id", type=int, action="append")
    parser.add_argument("--background-tokens", type=int, default=256, help="select a full-length frozen reference row")
    parser.add_argument("--offset-ms", type=int, nargs="+", default=[30, 45, 60, 75])
    args = parser.parse_args()
    if min(args.offset_ms) < 0:
        parser.error("--offset-ms requires nonnegative delays")
    stops = args.stop_id if args.stop_id is not None else ([248046] if args.task == "rsi-generate" else [])
    if args.background_tokens < 8:
        parser.error("--background-tokens must cover the eight-token foreground request")
    with gzip.open(args.reference, "rt") as src:
        row = next((r for r in map(json.loads, src) if len(r["token_ids"][0]) == args.background_tokens), None)
    if row is None:
        parser.error("no full-length row for --background-tokens in the frozen reference")
    results = {"prompt": row["id"], "background_tokens": args.background_tokens, "task": args.task, "stop_ids": stops, "previous": [], "current": []}
    for i, arm in enumerate(("previous", "current", "current", "previous")):
        offsets = args.offset_ms * 2
        if i >= 2:
            offsets.reverse()
        deployment = (args.current_deployment or args.deployment) if arm == "current" else args.deployment
        results[arm].append(run(getattr(args, arm).resolve(), deployment, row, offsets, args.task, stops))
    reference_run = results["previous"][0]
    for arm in ("previous", "current"):
        assert all(run["grant"] == reference_run["grant"] for run in results[arm])
    args.output.write_text(json.dumps(results, indent=2) + "\n")
