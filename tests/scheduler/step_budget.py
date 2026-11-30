"""Check that an external model controls its work units through the SDK and service."""

from concurrent.futures import ThreadPoolExecutor
import json
import socket
import time
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call

MODEL = """
from pathlib import Path
import time
class Sum:
    def open(self, task, data):
        gate = data.get("gate") if isinstance(data, dict) else None
        values = data["values"] if gate else data
        return dict(data=values, gate=gate, total=0, widths=[])
    def step(self, state):
        if state["gate"] and not state["widths"]:
            gate = Path(state["gate"])
            gate.with_suffix(".entered").touch()
            while not gate.exists():
                time.sleep(.005)
            return self.take(state, 1)
        return self.take(state, len(state["data"]))
    def step_with_budget(self, state, budget_ms):
        result = self.take(state, max(1, int(budget_ms)))
        result["telemetry"] = {"grant_ms": budget_ms}
        return result
    def take(self, state, width):
        values = state["data"][:width]
        del state["data"][:width]
        state["widths"].append(len(values))
        state["total"] += sum(values)
        reply = dict(phase="integrate", work=dict(unit="readings", count=len(values)))
        if not state["data"]:
            reply["output"] = dict(total=state["total"], widths=state["widths"])
        return reply
def load_model(context):
    return Sum()
"""


def trial(root):
    package = root / "model"
    package.mkdir()
    target = dict(resident_mib={"cpu:0": 1}, session_mib={}, work_mib={})
    spec = dict(
        abi=1,
        model="sample-sum",
        tasks=["sum"],
        files=[],
        targets={"linux-host": target},
    )
    (package / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    for args, expected in [([], [7]), (["--step-slice-ms", "2"], [2, 2, 2, 1])]:
        cat = json.loads(
            subprocess.check_output(
                [sys.executable, ROOT / "tools/catalog.py", package, *args]
            )
        )
        (plan,) = cat["plans"]
        case = root / str(len(expected))
        case.mkdir()
        logdir = case / "logs"
        env = dict(
            os.environ,
            MUXRT_CACHE=str(root / "cache"),
            MUXRT_LOG_DIR=str(logdir),
            MUXRT_LOG_LEVEL="debug",
            MUXRT_LOG_SAMPLE_EVERY="1",
        )
        job = dict(id="sum", task="sum", input=list(range(1, 8)), trace=True)
        with serve(case, cat, env) as sock:
            answer = call(sock, job)
            until = time.monotonic() + 2
            while True:
                records = [
                    json.loads(line)
                    for line in (logdir / "muxrt.jsonl").read_text().splitlines()
                    if line.endswith("}")
                ]
                grants = [
                    r["fields"].get("budget_ms")
                    for r in records
                    if r["event"] == "worker_command"
                    and r["fields"].get("request_id") == "sum"
                    and r["fields"]["op"] == "tick"
                ]
                if len(grants) == len(expected):
                    break
                assert time.monotonic() < until
                time.sleep(0.01)
            assert grants == [2 if args else None] * len(expected)
        direct = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/stream_input",
                    case / "catalog.json",
                    plan["id"],
                ],
                input=json.dumps(job) + "\n",
                text=True,
                env=env,
            )
        )
        assert direct["ok"] == answer["ok"] == {"total": 28, "widths": expected}
        assert [r["work"] for r in answer["trace"]] == [
            dict(unit="readings", count=n) for n in expected
        ]

    # The peer cannot obtain a resident grant until this model yields all of
    # its memory. Its deadline alone should constrain the current model.
    gate = root / "release"
    case = root / "competing"
    case.mkdir()
    cat.pop("step_slice_ms")
    cat.update(live_probe=False, devices={"cpu:0": 1})
    (a,) = cat["plans"]
    b = dict(a, id="peer", model="peer", step_ms=120)
    cat["plans"].append(b)
    background = dict(
        job, id="holder", plan=a["id"], input=dict(gate=str(gate), values=[4, 5, 6])
    )
    peer = dict(job, id="urgent", plan=b["id"], deadline_ms=1000, priority=5)
    with (
        serve(case, cat, env) as sock,
        ThreadPoolExecutor(1) as pool,
        socket.socket(socket.AF_UNIX) as client,
    ):
        future = pool.submit(call, sock, background)
        try:
            until = time.monotonic() + 5
            while not gate.with_suffix(".entered").exists():
                assert not future.done() and time.monotonic() < until
                time.sleep(0.005)
            client.settimeout(5)
            client.connect(str(sock))
            client.sendall((json.dumps({"submit": peer}) + "\n").encode())
            with client.makefile() as replies:
                assert json.loads(replies.readline())["accepted"]
                gate.touch()
                result = future.result()
                assert json.loads(replies.readline())["ok"]["total"] == 28
        finally:
            gate.touch()
        assert result["ok"]["total"] == 15
        first, second = result["trace"]
        assert "grant_ms" not in (first["resources"] or {})
        assert 0 < second["resources"]["grant_ms"] <= 880


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp))
