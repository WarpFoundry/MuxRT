"""Check that an external model controls its work units through the SDK and service."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import socket
import time
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call
from tests.harness import binaries

# Wall-clock deadlines for the competing requests. They include the peer worker's cold
# start, which can take most of a second on a loaded machine, so they leave headroom;
# the assertions only use the relations between them.
URGENT_MS = 5000
LATER_MS = 2 * URGENT_MS
PEER_STEP_MS = 120

MODEL = """
from pathlib import Path
import time
class Sum:
    def open(self, task, data):
        gate = data.get("gate") if isinstance(data, dict) else None
        if isinstance(data, dict) and data.get("slow_open"):
            time.sleep(.12)
        values = data["values"] if isinstance(data, dict) else data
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
                [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0", "--legacy-elastic", *args]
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
                    and r["fields"]["op"] in ("open_tick", "tick")
                ]
                if len(grants) == len(expected):
                    break
                assert time.monotonic() < until
                time.sleep(0.01)
            commands = [r["fields"]["op"] for r in records if r["event"] == "worker_command"
                        and r["fields"].get("request_id") == "sum"]
            assert commands == ["open_tick"] + ["tick"] * (len(expected) - 1), commands
            assert grants == [2 if args else None] * len(expected)
        direct = json.loads(
            subprocess.check_output(
                [
                    binaries.example("stream_input"),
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
    # its memory. Queued deadlines should constrain the current model.
    gate = root / "release"
    case = root / "competing"
    case.mkdir()
    cat.pop("step_slice_ms")
    # This synthetic one-MiB domain has its own ledger, independent of live model grants.
    domain = f"budget-{root.name}"
    cat.update(live_probe=False, devices={domain: 1}, compute_devices={}, features={},
               compute_probes={}, memory_probes={})
    (a,) = cat["plans"]
    a.update(compute=[domain], requires={}, resident_mib={domain: 1})
    # Pause after the host sends the continuation budget and before the model consumes it.
    # A process may be descheduled at exactly this boundary on a shared machine.
    shim = root / "delay_tick.py"
    shim.write_text("""
import json, pathlib, runpy, sys, time
def delayed(lines):
    for line in lines:
        frame = json.loads(line)
        if frame["op"] == "tick" and frame["id"] == "holder":
            time.sleep(.08)
        yield line
sys.stdin = delayed(sys.stdin)
sys.argv = sys.argv[1:]
sys.path[0] = str(pathlib.Path(sys.argv[0]).parent)
runpy.run_path(sys.argv[0], run_name="__main__")
""")
    cat["plugins"][a["plugin"]]["args"].insert(0, str(shim))
    b = dict(a, id="peer", model="peer", step_ms=PEER_STEP_MS, max_sessions=2)
    cat["plans"].append(b)
    background = dict(
        job, id="holder", plan=a["id"], input=dict(gate=str(gate), values=[4, 5, 6])
    )
    peer = dict(job, id="urgent", plan=b["id"], deadline_ms=URGENT_MS, priority=5)
    with (
        serve(case, cat, env) as sock,
        ThreadPoolExecutor(1) as pool,
        ExitStack() as connections,
    ):
        future = pool.submit(call, sock, background)
        try:
            until = time.monotonic() + 5
            while not gate.with_suffix(".entered").exists():
                if future.done():
                    raise AssertionError(future.result())
                assert time.monotonic() < until, "holder did not enter its first step"
                time.sleep(0.005)
            streams = []
            for waiting in (dict(peer, input=dict(values=job["input"], slow_open=True)), dict(peer, id="later", deadline_ms=LATER_MS)):
                client = connections.enter_context(socket.socket(socket.AF_UNIX))
                client.settimeout(5)
                client.connect(str(sock))
                client.sendall((json.dumps({"submit": waiting}) + "\n").encode())
                replies = connections.enter_context(client.makefile())
                assert json.loads(replies.readline())["accepted"]
                streams.append(replies)
            gate.touch()
            result = future.result()
            for replies in streams:
                answer = json.loads(replies.readline())
                assert answer.get("ok", {}).get("total") == 28, answer
                if answer["id"] == "urgent":
                    # The later deadline, less one peer step, bounds the urgent turn.
                    assert 0 < answer["trace"][0]["resources"]["grant_ms"] <= LATER_MS - PEER_STEP_MS, answer
        finally:
            gate.touch()
        assert result["ok"]["total"] == 15
        first, second = result["trace"]
        assert "grant_ms" not in (first["resources"] or {})
        assert 0 < second["resources"]["grant_ms"] <= URGENT_MS - PEER_STEP_MS

    # The first peer started with a second deadline already waiting. Its budget
    # must be sampled after open. The last peer can start with one command.
    records = [json.loads(line) for line in (logdir / "muxrt.jsonl").read_text().splitlines()]

    def commands_for(request):
        return [r["fields"]["op"] for r in records if r["event"] == "worker_command"
                and r["fields"].get("request_id") == request]

    sent, = [r["fields"]["budget_ms"] for r in records if r["event"] == "worker_command"
             and r["fields"].get("op") == "tick" and r["fields"].get("request_id") == "holder"]
    consumed = second["resources"]["grant_ms"]
    assert sent - consumed >= 75, (sent, consumed)

    assert commands_for("urgent") == ["open_tick"], commands_for("urgent")
    assert commands_for("later") == ["open_tick"], commands_for("later")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp))
