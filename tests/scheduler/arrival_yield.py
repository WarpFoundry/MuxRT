"""Only a more urgent arrival competing for the same queue can shorten a live slice."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


WORKER = """
from pathlib import Path
import time
from runtime.cooperation import bind_turn
from runtime.task_worker import serve

class Stream:
    value = None

    def append(self, chunk):
        self.value = chunk["data"]

class Worker:
    def __init__(self):
        self.denoise = bind_turn(self.advance, phase="denoise", max_steps=8)

    def open(self, task, data):
        if data.get("stream"):
            return Stream()
        return dict(count=0, **data)

    def step(self, state):
        if isinstance(state, Stream):
            if state.value is None:
                return dict(phase="listen", input_boundary={})
            return dict(phase="finish", output=state.value)
        return self.denoise(state)

    def advance(self, state):
        state["count"] += 1
        if state.get("gate") and state["count"] == 1:
            gate = Path(state["gate"])
            gate.with_suffix(".entered").touch()
            while not gate.exists():
                time.sleep(.001)
        if state.get("unit_ms"):
            time.sleep(state["unit_ms"] / 1000)
        report = dict(phase="denoise", next_phase="denoise", work=dict(unit="noise_steps", count=1))
        if state["count"] == state["limit"]:
            report["output"] = state["count"]
        return report

def load(plan):
    if gate := (plan.get("options") or {}).get("load_gate"):
        gate = Path(gate)
        gate.with_suffix(".entered").touch()
        while not gate.exists():
            time.sleep(.001)
    return Worker()

serve(load)
"""


def trial(binary):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        script = root / "worker.py"
        script.write_text(WORKER)
        plans = [
            dict(
                id=name,
                model=name,
                plugin="worker",
                tasks=["run"],
                compute=[queue],
                resident_mib={},
                session_mib={},
                work_mib={},
            )
            for name, queue in [("long", "one"), ("same", "one"), ("separate", "two")]
        ]
        plans.extend(
            dict(p, id="alternative-" + p["id"], model="alternative")
            for p in plans[1:3]
        )
        cfg = dict(
            version=1,
            plans=plans,
            devices={"one": 1, "two": 1},
            prewarm=[p["id"] for p in plans],
            plugins={
                "worker": dict(
                    program=sys.executable,
                    args=[str(script)],
                    env={"PYTHONPATH": os.pathsep.join([str(ROOT / "src/platform/python"), str(ROOT / "src")])},
                )
            },
        )
        env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_COOPERATIVE_YIELD="1")
        with (
            serve(root, cfg, env, binary=binary) as sock,
            ThreadPoolExecutor(2) as pool,
        ):
            deadline = time.monotonic() + 10
            while any(
                s["state"] != "ready"
                for s in call(sock, {"instances": True})["instances"].values()
            ):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            for i, (peer, priority, widths) in enumerate(
                [
                    ("same", 8, [1, 7]),
                    ("same", 0, [8]),
                    ("separate", 8, [8]),
                    ("alternative", 8, [8]),
                ]
            ):
                gate = root / f"gate-{i}"
                active = pool.submit(
                    call,
                    sock,
                    dict(
                        id=f"long-{i}",
                        task="run",
                        model="long",
                        trace=True,
                        input=dict(limit=8, gate=str(gate)),
                    ),
                )
                try:
                    deadline = time.monotonic() + 5
                    while not gate.with_suffix(".entered").exists():
                        assert time.monotonic() < deadline
                        time.sleep(0.002)
                    ack = call(
                        sock,
                        {
                            "submit": dict(
                                id=f"peer-{i}",
                                model=peer,
                                task="run",
                                priority=priority,
                                input=dict(limit=1),
                            )
                        },
                    )
                    assert ack.get("accepted"), ack
                finally:
                    gate.touch()
                out = active.result()
                assert out.get("ok") == 8, out
                observed = [t["work"]["count"] for t in out["trace"]]
                assert observed == widths, (peer, priority, observed)

            # The waiting stream has the same explicit priority in both cases.
            # Observe acceptance while the active worker is inside the first round.
            for label, hard, widths in [("ordinary", {}, [1, 7]),
                                        ("hard", {"deadline_ms": 30000}, [8])]:
                stream = f"stream-{label}"
                assert call(sock, dict(id=stream, task="run", model="same",
                                       input={"stream": True}))["await_input"]
                gate = root / label
                active = pool.submit(call, sock, dict(
                    id=f"active-{label}", task="run", model="long", trace=True,
                    input=dict(limit=8, gate=str(gate)), **hard))
                try:
                    deadline = time.monotonic() + 5
                    while not gate.with_suffix(".entered").exists():
                        assert not active.done() and time.monotonic() < deadline
                        time.sleep(.002)
                    chunk = dict(sequence=0, data=41, end=True)
                    pending = pool.submit(call, sock, dict(append_input=stream, chunk=chunk,
                                                          response_target_ms=50))
                    while True:
                        # Sequence 99 cannot advance the session. Once the real input
                        # is queued, the service reports that the boundary is occupied.
                        probe = call(sock, dict(append_input=stream, chunk=dict(chunk, sequence=99)))
                        if "not waiting for input" in probe["error"]:
                            break
                        assert "expected input sequence" in probe["error"] and time.monotonic() < deadline
                finally:
                    gate.touch()
                out = active.result()
                assert out["ok"] == 8 and pending.result()["ok"] == 41
                observed = [t["work"]["count"] for t in out["trace"]]
                assert observed == widths, (label, observed)


if __name__ == "__main__":
    trial(Path(sys.argv[1]).resolve())
