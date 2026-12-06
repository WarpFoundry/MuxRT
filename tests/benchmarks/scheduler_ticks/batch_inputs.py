"""Measure four admitted input arrays across one worker batch on the public service."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def worker(folder, timed=False):
    intervals = []
    for line in sys.stdin:
        if timed:
            received = perf_counter_ns()
        frame = json.loads(line)
        op = frame["op"]
        if op == "hello":
            result = {"abi": 1, "stateless_infer": True}
        elif op == "infer" and timed and frame["request"]["id"] == "timings":
            result = {"phase": "timings", "output": intervals}
        elif op == "infer":
            gate = folder / frame["request"]["id"]
            gate.touch()
            with (folder / "release").open("rb", buffering=0) as release:
                assert release.read(1) == b"1"
            if timed:
                released = perf_counter_ns()
            result = {"phase": "gated", "output": True}
        elif op == "batch":
            result = []
            for row in frame["requests"]:
                values = row["input"]
                result.append({"id": row["id"], "ok": {"phase": "sum", "output":
                    [len(values), sum(values), len(frame["requests"]), os.getppid()]}})
        elif op in ("load", "unload"):
            result = {}
        else:
            raise ValueError(op)
        if timed and op == "batch":
            computed = perf_counter_ns()
            intervals.append((frame["requests"][0]["id"], released, received, computed))
        print(json.dumps({"ok": result}), flush=True)
        if op == "unload":
            break


def submit(stack, sock, ident, values):
    conn = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    conn.settimeout(20)
    conn.connect(str(sock))
    conn.sendall(json.dumps({"submit": {"id": ident, "task": "sum", "input": values}}).encode() + b"\n")
    stream = stack.enter_context(conn.makefile())
    assert json.loads(stream.readline())["accepted"]
    return stream


def trial(binary, length, repetitions, *, time_stages=False):
    from tests.integration.service import call
    from tests.runtime.delayed_worker_reply import wait_file
    from tests.runtime.package_checkpoints import measured_service

    rows = [[(j * 47 + i) % 16381 for j in range(length)] for i in range(4)]
    totals = [sum(values) for values in rows]
    elapsed = []
    boundaries = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        os.mkfifo(folder / "release")
        device = "batch-fixture"
        worker_args = [str(Path(__file__).resolve()), "--worker", tmp]
        if time_stages:
            worker_args.append("--time-stages")
        cfg = dict(version=1, devices={device: 128},
                   plugins={"sum": dict(program=sys.executable, args=worker_args)},
                   plans=[dict(id="sum", model="sum", tasks=["sum"], plugin="sum", compute=[device],
                               resident_mib={device: 1}, session_mib={}, work_mib={}, batch={"sum": 4})])
        with measured_service(folder, cfg, dict(os.environ), binary=binary) as (sock, digest):
            for n in range(repetitions + 1):
                with ExitStack() as stack:
                    gate = f"gate-{n}"
                    held = submit(stack, sock, gate, [])
                    wait_file(folder / gate, 15)
                    streams = [submit(stack, sock, f"{n}-{i}", values) for i, values in enumerate(rows)]
                    with (folder / "release").open("wb", buffering=0) as release:
                        begin = perf_counter_ns()
                        release.write(b"1")
                    assert json.loads(held.readline())["ok"] is True
                    outputs = [json.loads(s.readline())["ok"] for s in streams]
                    end = perf_counter_ns()
                    duration = (end - begin) / 1000
                    for out, total in zip(outputs, totals, strict=True):
                        assert out[:3] == [length, total, 4], out
                    if n:
                        elapsed.append(duration)
                        if time_stages:
                            boundaries[f"{n}-0"] = (begin, end)
            intervals = []
            if time_stages:
                saved = call(sock, {"id": "timings", "task": "sum", "input": []})["ok"]
                assert len(saved) == repetitions + 1
                for ident, released, received, computed in saved[1:]:
                    begin, end = boundaries.pop(ident)
                    assert begin <= released <= received <= computed <= end
                    intervals.append([(b - a) / 1000 for a, b in zip(
                        (begin, released, received, computed), (released, received, computed, end))])
                assert not boundaries
            status = Path(f"/proc/{outputs[0][3]}/status").read_text().splitlines()
            peak = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
    record = dict(controller_sha256=digest, elements_per_row=length, width=4,
                totals=totals, dispatch_to_reply_us=elapsed, controller_peak_kib=peak)
    if time_stages:
        record["stage_us"] = dict(zip(("worker_wakeup", "dispatch_and_transport", "parse_and_compute",
                                       "reply_and_delivery"), zip(*intervals, strict=True), strict=True))
    return record


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), "--time-stages" in sys.argv[3:])
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        for key in ("previous", "candidate", "output"):
            cli.add_argument(key, type=Path)
        cli.add_argument("--repetitions", type=int, default=8)
        cli.add_argument("--time-stages", action="store_true",
                         help="collect same-host monotonic boundaries inside the fixture worker")
        args = cli.parse_args()
        if args.repetitions < 1:
            cli.error("repetitions must be positive")
        result = []
        for length in (16, 16384, 65536):
            for arm in ("previous", "candidate", "candidate", "previous"):
                result.append(dict(arm=arm, **trial(getattr(args, arm).resolve(), length, args.repetitions,
                                                    time_stages=args.time_stages)))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
