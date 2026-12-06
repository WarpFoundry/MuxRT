"""Time a service draining an admitted backlog behind one CPU worker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.runtime.delayed_worker_reply import wait_file


def replay(binary, folder, depth, repeats):
    plan = dict(id="local", model="local", tasks=["run"], plugin="cpu", compute=["cpu:0"],
                resident_mib={}, session_mib={}, work_mib={})
    worker = dict(program=sys.executable, args=[str(Path(__file__).with_name("queued_opens.py")), "--worker"])
    catalog = folder / "catalog.json"
    catalog.write_text(json.dumps(dict(version=1, devices={"cpu:0": 32}, plugins=dict(cpu=worker), plans=[plan])))
    env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_CACHE=str(folder / "cache"))
    with subprocess.Popen([binary, "run", catalog], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as service:
        def send(value):
            service.stdin.write(json.dumps(value) + "\n")
            service.stdin.flush()

        def reply():
            return json.loads(service.stdout.readline())

        def job(ident, **fields):
            return dict(id=ident, model="local", task="run", input={}, **fields)

        rows = []
        try:
            digest = hashlib.sha256(Path(f"/proc/{service.pid}/exe").read_bytes()).hexdigest()
            send(job("warm"))
            assert reply()["ok"] == "warm"
            for repeat in range(repeats):
                for timed in ((False, True) if repeat % 2 == 0 else (True, False)):
                    gate = folder / f"gate-{repeat}-{timed}"
                    send(dict(job("holder"), input=dict(gate=str(gate))))
                    wait_file(gate.with_suffix(".entered"), 5)
                    expected = {"holder"}
                    for index in range(depth):
                        ident = f"queued-{index}"
                        request = job(ident)
                        if timed and index == depth // 2:
                            request["deadline_ms"] = 60_000
                        send({"submit": request})
                        assert reply() == {"accepted": True, "id": ident}
                        expected.add(ident)
                    start = perf_counter_ns()
                    gate.touch()
                    for _ in range(depth + 1):
                        result = reply()
                        assert result["ok"] == result["id"]
                        expected.remove(result["id"])
                    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                    assert not expected
                    rows.append(dict(repeat=repeat, one_deadline=timed, drain_ms=elapsed_ms))
        finally:
            service.stdin.close()
            if sys.exc_info()[0] is not None:
                service.terminate()
            service.wait(timeout=10)
        assert service.returncode == 0
    return dict(controller_sha256=digest, queued=depth, cpu_affinity=sorted(os.sched_getaffinity(0)), samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(args.depth, args.repeats) < 1:
        parser.error("depth and repeats must be positive")
    with TemporaryDirectory() as tmp:
        result = replay(args.binary.resolve(), Path(tmp), args.depth, args.repeats)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
