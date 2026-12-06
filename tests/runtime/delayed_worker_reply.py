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


def worker(combined, stream):
    root = Path.cwd()
    marker = root / "crashed"
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        out = None
        if op == "hello":
            out = {"abi": 1, "open_tick": combined}
        elif op == "load" and stream:
            print(json.dumps({"ok": {}, "input_tick": True}), flush=True)
            continue
        elif stream and op == "open_tick":
            out = {"phase": "listen", "input_boundary": {"update": "ready"}}
        elif op == ("input_tick" if stream else "open_tick" if combined else "tick"):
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


def replay(binary, combined=False, stream=False):
    from tests.integration.gpu_instance_isolation import wait_for_state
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
                    args=[str(Path(__file__).resolve()), "--worker"] + (["--combined"] if combined else [])
                         + (["--stream"] if stream else []),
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
            def run(request):
                first = call(socket, request)
                if stream:
                    assert first.get("await_input") and first["next_sequence"] == 0, first
                    return call(socket, dict(append_input=request["id"], chunk=dict(sequence=0, data=3, end=True)))
                return first

            first = run(job)
            if stream:
                assert first.get("unconfirmed_input_sequence") == 0 and "next_sequence" not in first, first
            operation = "input_tick" if stream else "open_tick" if combined else "tick"
            assert f"timed out during {operation} " in first.get("error", ""), first
            wait_for_state(socket, "plan", lambda row: (row.get("recovery") or {}).get("retry_after_ms", 0) == 0)
            replacement = run(job)
            assert replacement.get("ok") == "current", replacement
            assert (root / "old-reply-sent").exists()
            assert run(dict(job, id="next"))["ok"] == "current"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.combined, args.stream)
    else:
        replay(args.binary, combined=False)
        replay(args.binary, combined=True)
        replay(args.binary, combined=True, stream=True)
