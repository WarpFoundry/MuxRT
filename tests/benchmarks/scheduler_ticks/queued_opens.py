"""Observe dispatch order for two acknowledged requests behind the same busy worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time


def worker():
    for line in sys.stdin:
        frame = json.loads(line)
        op = frame["op"]
        if op == "hello":
            result = {"abi": 1, "stateless_infer": True}
        elif op == "infer":
            req = frame["request"]
            if req["input"].get("gate"):
                gate = Path(req["input"]["gate"])
                gate.with_suffix(".entered").touch()
                until = time.monotonic() + 5
                while not gate.exists():
                    if time.monotonic() >= until:
                        raise TimeoutError(gate)
                    time.sleep(.001)
            time.sleep(req["input"].get("delay", 0))
            result = {"phase": "compute", "output": req["id"]}
        elif op in ("load", "unload"):
            result = {}
        else:
            raise ValueError(op)
        print(json.dumps({"ok": result}), flush=True)
        if op == "unload":
            break


def replay(binary, folder):
    from tests.integration.service import call
    from tests.runtime.delayed_worker_reply import wait_file
    from tests.runtime.package_checkpoints import measured_service

    names = ("holder", "slow", "fast")
    plans = [dict(id=name, model=name, tasks=["run"], plugin="worker", compute=["cpu:0"],
                  resident_mib={}, session_mib={}, work_mib={}) for name in names]
    cfg = dict(version=1, devices={"cpu:0": 32}, plans=plans, plugins=dict(
        worker=dict(program=sys.executable, args=[str(Path(__file__).resolve()), "--worker"])))
    def job(model, ident, **options):
        return dict(id=ident, task="run", model=model, trace=True,
                    input=dict(delay=.012 if model == "slow" else .0002), **options)
    results = {}
    with measured_service(folder, cfg, dict(os.environ, MUXRT_POLICY="interactive"), binary=binary) as (sock, digest):
        for name in names:
            for i in range(2):
                req = job(name, f"warm-{name}-{i}")
                assert call(sock, req)["ok"] == req["id"]
        for scenario, changes in (("equal", {}), ("slow-higher", {"priority": 4}),
                                  ("slow-deadline", {"deadline_ms": 1000})):
            gate = folder / scenario
            req = job("holder", "holder")
            req["input"]["gate"] = str(gate)
            with ThreadPoolExecutor(1) as pool, ExitStack() as stack:
                active = pool.submit(call, sock, req)
                wait_file(gate.with_suffix(".entered"), 5)
                stack.callback(gate.touch)
                clients = []
                for name in ("slow", "fast"):
                    conn = stack.enter_context(socket.socket(socket.AF_UNIX))
                    conn.settimeout(5)
                    conn.connect(str(sock))
                    message = job(name, name, **(changes if name == "slow" else {}))
                    conn.sendall(json.dumps({"submit": message}).encode() + b"\n")
                    stream = stack.enter_context(conn.makefile("rb"))
                    assert json.loads(stream.readline())["accepted"]
                    clients.append(stream)
                gate.touch()
                assert active.result(timeout=5)["ok"] == "holder"
                replies = [json.loads(s.readline()) for s in clients]
                assert [r["ok"] for r in replies] == ["slow", "fast"]
                results[scenario] = [r["ok"] for r in sorted(replies, key=lambda r: r["trace"][0]["dispatch_us"])]
        return dict(controller_sha256=digest, order=results)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("binary", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args()
        with TemporaryDirectory() as tmp:
            result = replay(args.binary.resolve(), Path(tmp))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
