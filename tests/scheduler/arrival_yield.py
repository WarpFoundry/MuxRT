"""Only a more urgent arrival competing for the same queue can shorten a live slice."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


WORKER = """
from pathlib import Path
import time
from runtime.speculation import decode_slice
from runtime.task_worker import serve

class Worker:
    def open(self, task, data):
        return dict(count=0, **data)

    def step(self, state):
        return decode_slice(self.advance, state, max_rounds=8)

    def advance(self, state):
        state["count"] += 1
        if state.get("gate") and state["count"] == 1:
            gate = Path(state["gate"])
            gate.with_suffix(".entered").touch()
            while not gate.exists():
                time.sleep(.001)
        report = dict(phase="verify", work=dict(unit="rounds",count=1))
        if state["count"] == state["limit"]:
            report["output"] = state["count"]
        return report

serve(lambda plan: Worker())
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
                    env={"PYTHONPATH": str(ROOT / "src")},
                )
            },
        )
        env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_COOPERATIVE_YIELD="1")
        with (
            serve(root, cfg, env, binary=binary) as sock,
            ThreadPoolExecutor(1) as pool,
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


if __name__ == "__main__":
    trial(Path(sys.argv[1]).resolve())
