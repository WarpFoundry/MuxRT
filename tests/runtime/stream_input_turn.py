"""Exercise input acceptance, step failure and request ID reuse over the public stream APIs."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


class State:
    def __init__(self):
        self.value = None

    def append(self, chunk):
        if chunk["data"] == "decline":
            raise ValueError("cannot accept this chunk")
        if chunk["data"] == "slow-append":
            time.sleep(.12)
        self.value = chunk["data"]


class Receiver:
    def __init__(self, plan):
        self.input_tick = plan.get("options", {}).get("input_tick", False)

    def open(self, task, data):
        return State()

    def step_with_budget(self, state, budget_ms):
        if state.value == "slow-append":
            return dict(phase="sum", output={"grant_ms": budget_ms})
        return self.step(state)

    def step(self, state):
        if state.value == "fail":
            raise ValueError("step failed after acceptance")
        if state.value == "invalid-output":
            return dict(phase="sum", output=float("nan"))
        if state.value is None:
            return dict(phase="listen", input_boundary=dict(update=0))
        return dict(phase="sum", output=state.value)


def command_rows(root, ident, last_op, count=1):
    deadline = time.monotonic() + 3
    path = root / "logs/muxrt.jsonl"
    while True:
        data = path.read_bytes() if path.exists() else b""
        records = [json.loads(line) for line in data.split(b"\n")[:-1]]
        rows = [r["fields"] for r in records if r["event"] == "worker_command"
                and r["fields"].get("request_id") == ident]
        if sum(row["op"] == last_op for row in rows) >= count:
            return rows
        assert time.monotonic() < deadline, rows
        time.sleep(.01)


def trial():
    from tests.harness import binaries
    from tests.harness.service import call
    from tests.harness.package_checkpoints import serve

    with TemporaryDirectory() as temp:
        root = Path(temp)
        env = dict(os.environ, MUXRT_LOG_DIR=str(root / "logs"), MUXRT_LOG_LEVEL="debug",
                   MUXRT_LOG_SAMPLE_EVERY="1")
        plan = dict(id="stream", model="stream", tasks=["sum"], plugin="stream",
                    compute=["cpu:0"], resident_mib={}, session_mib={}, work_mib={}, options=dict(input_tick=True))
        config = dict(version=1, devices={"cpu:0": 128}, plans=[plan], step_slice_ms=5,
                      plugins=dict(stream=dict(program=sys.executable, args=[str(Path(__file__).resolve()), "--worker"])))
        job = dict(id="receive", model="stream", task="sum", input={})

        def append(value, ident="receive"):
            return call(sock, dict(append_input=ident, chunk=dict(sequence=0, data=value, end=True)))

        with serve(root, config, env) as sock:
            assert call(sock, dict(job, id="peer"))["await_input"]
            for value, kind in [("fail", "invalid_request"), ("invalid-output", "model_output_error")]:
                assert call(sock, job)["await_input"]
                retry = append("decline")
                assert retry["next_sequence"] == 0 and "cannot accept" in retry["error"], retry
                terminal = append(value)
                assert terminal["error_kind"] == kind and "next_sequence" not in terminal, terminal
            assert call(sock, job)["await_input"]
            assert append(7)["ok"] == 7
            assert append(8, ident="peer")["ok"] == 8
            ops = command_rows(root, job["id"], "input_tick", 5)
        turns = [row for row in ops if row["op"] == "input_tick"]
        assert len(turns) == 5 and all(row["budget_ms"] == 5 for row in turns), ops
        assert all(row["op"] not in ("input", "tick") for row in ops)
        wire = [job, dict(sequence=0, data=9, end=True)]
        sdk = subprocess.check_output(
            [binaries.example("stream_input"), root / "catalog.json", "stream"],
            text=True, input="".join(json.dumps(row) + "\n" for row in wire))
        partial, terminal = map(json.loads, sdk.splitlines())
        assert partial["partial"] == 0 and terminal["ok"] == 9

        legacy = root / "separate"
        legacy.mkdir()
        env["MUXRT_LOG_DIR"] = str(legacy / "logs")
        with serve(legacy, dict(config, plans=[dict(plan, options={})]), env) as sock:
            assert call(sock, job)["await_input"]
            assert append(9)["ok"] == 9
            commands = command_rows(legacy, job["id"], "tick")
        assert [row["op"] for row in commands] == ["open_tick", "input", "tick"]

        # The waiting peer needs the domain occupied by the listening session.
        # Its deadline continues to run while the package accepts the input.
        contested = root / "contested"
        contested.mkdir()
        dom = "stream-memory"
        owner = dict(plan, compute=[dom], resident_mib={dom: 1})
        peer = dict(owner, id="other", model="other", step_ms=30)
        config.update(devices={dom: 1}, plans=[owner, peer], live_probe=False)
        del config["step_slice_ms"]
        env.update(MUXRT_LOG_DIR=str(contested / "logs"), MUXRT_POLICY="interactive")
        for clock, cost, cap in [("local", 30, None), ("other", 30, None), ("missing", 30, None),
                                 ("local", 1960, None), ("local", 30, 17)]:
            case = contested / f"{clock}-{cost}-{cap}"
            case.mkdir()
            opts = dict(env, MUXRT_LOG_DIR=str(case / "logs"), TEST_WORKER_CLOCK=clock)
            peer["step_ms"] = cost
            cfg = dict(config, step_slice_ms=cap)
            with serve(case, cfg, opts) as sock:
                assert call(sock, job)["await_input"]
                with socket.socket(socket.AF_UNIX) as pending:
                    pending.settimeout(5)
                    pending.connect(str(sock))
                    waiting = dict(job, model="other", id="waiting", deadline_ms=2000, priority=5)
                    pending.sendall((json.dumps(dict(submit=waiting)) + "\n").encode())
                    with pending.makefile() as replies:
                        assert json.loads(replies.readline())["accepted"]
                        grant = append("slow-append")["ok"]["grant_ms"]
                        assert json.loads(replies.readline())["await_input"]
                assert append(10, ident="waiting")["ok"] == 10
                last = "input_tick" if clock == "local" else "tick"
                commands = command_rows(case, job["id"], last)
            expected = ["open_tick", "input_tick"] if clock == "local" else ["open_tick", "input", "tick"]
            assert [row["op"] for row in commands] == expected, commands
            if cap is not None:
                assert grant == cap, grant
            elif cost == 1960:
                assert grant == 0, grant
            else:
                assert 0 < grant <= 1880, grant


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
        from runtime import task_worker
        mode = os.environ.get("TEST_WORKER_CLOCK")
        if mode in ("missing", "other"):
            task_worker.monotonic_domain = lambda: None if mode == "missing" else "different-clock"
        task_worker.serve(Receiver)
    else:
        trial()
