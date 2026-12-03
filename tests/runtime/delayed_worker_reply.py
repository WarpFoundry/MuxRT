"""Deliver a retired worker's buffered reply while its replacement processes the same request ID."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory


def wait_file(marker, timeout):
    deadline = time.monotonic() + timeout
    while not marker.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(marker)
        time.sleep(0.005)


def worker():
    root = Path.cwd()
    marker = root / "crashed"
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        out = None
        if op == "hello":
            out = {"abi": 1}
        elif op == "tick":
            if not marker.exists():
                marker.touch()
                # Keep the old output pipe alive after the actual model worker exits.
                if os.fork() == 0:
                    try:
                        wait_file(root / "replacement-running", 5)
                        try:
                            os.write(1, b'{"ok":{"phase":"done","output":"stale"}}\n')
                        except BrokenPipeError:
                            pass
                        (root / "old-reply-sent").touch()
                    finally:
                        os._exit(0)
                os._exit(73)
            (root / "replacement-running").touch()
            wait_file(root / "old-reply-sent", 2)
            out = {"phase": "done", "output": "current"}
        print(json.dumps({"ok": out}), flush=True)
        if op == "unload":
            break


def replay(binary):
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import serve

    with TemporaryDirectory() as temp:
        root = Path(temp)
        cfg = dict(
            version=1,
            devices={"isolated-test": 8},
            plugins={
                "model": dict(
                    program=sys.executable,
                    args=[str(Path(__file__).resolve()), "--worker"],
                )
            },
            restart=dict(backoff_ms=[1], cooldown_ms=1),
            plans=[
                dict(
                    id="plan",
                    model="counter",
                    tasks=["count"],
                    plugin="model",
                    compute=["isolated-test"],
                    resident_mib={"isolated-test": 1},
                    session_mib={},
                    work_mib={},
                    options=dict(worker_timeout_ms=500),
                )
            ],
        )
        with serve(root, cfg, dict(os.environ), binary=binary.resolve()) as socket:
            job = dict(id="same-request", model="counter", task="count", input=[])
            first = call(socket, job)
            assert "error" in first and "timed out" in first["error"], first
            time.sleep(0.02)
            assert call(socket, job)["ok"] == "current"
            assert (root / "old-reply-sent").exists()
            assert call(socket, dict(job, id="next"))["ok"] == "current"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        replay(args.binary)
