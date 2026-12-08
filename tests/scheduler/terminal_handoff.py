"""An urgent request can use a cooperative replica while a terminal forward stays live."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import socket
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service
from tests.scheduler.arrival_yield import WORKER


TERMINAL = """
from pathlib import Path
from time import sleep
from runtime.forward import SingleForward
from runtime.task_worker import serve

def wait(name):
    gate = Path(name)
    gate.with_suffix(".entered").touch()
    while not gate.exists():
        sleep(.001)

def load(plan):
    if gate := (plan.get("options") or {}).get("load_gate"):
        wait(gate)
    def predict(task, data):
        if gate := data.get("gate"):
            wait(gate)
        return 1
    predict.load_report = {"kind": "opaque"}
    return SingleForward(predict)

serve(load)
"""


def entered(gate):
    until = monotonic() + 5
    while not gate.with_suffix(".entered").exists():
        assert monotonic() < until, gate
        sleep(0.001)


def trial(binary, cold, *, previous=False, keep_loading=False, both_loading=False, cooperative_preferred=False):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        plugins = {}
        for name, source in [("terminal", TERMINAL), ("steps", WORKER)]:
            script = root / f"{name}.py"
            script.write_text(source)
            plugins[name] = dict(
                program=sys.executable,
                args=[str(script)],
                env=dict(PYTHONPATH=os.pathsep.join([str(ROOT / "src/platform/python"), str(ROOT / "src")])),
            )
        load, forward, segment = (
            root / name for name in ("load", "forward", "segment")
        )
        plans = [
            dict(
                id=name,
                model=model,
                plugin=plugin,
                tasks=["run"],
                compute=[device],
                resident_mib={},
                session_mib={},
                work_mib={},
                step_ms=ms,
            )
            for name, model, plugin, device, ms in [
                ("opaque", "opaque", "terminal", "one", 1),
                ("iterative", "iterative", "steps", "two", 1),
                ("preferred", "urgent", "steps", "one", 1),
                ("alternative", "urgent", "steps", "two", 20),
            ]
        ]
        if cold:
            plans[0]["options"] = dict(load_gate=str(load))
        if cooperative_preferred:
            plans[0]["plugin"] = "steps"
        iterative_load = root / "iterative-load"
        if both_loading:
            plans[1]["options"] = dict(load_gate=str(iterative_load))
        cfg = dict(
            version=1,
            devices={"one": 1, "two": 1},
            plugins=plugins,
            plans=plans,
            prewarm=["preferred", "alternative"],
        )
        # Both compute queues are synthetic. Keep their launch lock local to this service.
        env = dict(os.environ, HOME=str(root), MUXRT_POLICY="interactive", MUXRT_COOPERATIVE_YIELD="1")
        with (
            measured_service(root, cfg, env, binary=binary) as (sock, digest),
            ThreadPoolExecutor(2) as pool,
        ):

            def run(ident, **data):
                return call(
                    sock,
                    dict(id=ident, model=ident, task="run", input=data, trace=True),
                )

            for ident in ("preferred", "alternative"):
                until = monotonic() + 5
                while (
                    call(sock, {"instances": True})["instances"][ident]["state"]
                    != "ready"
                ):
                    assert monotonic() < until
                    sleep(0.001)
            active = pool.submit(
                run, "iterative", gate=str(segment), limit=8, unit_ms=4
            )
            try:
                entered(iterative_load if both_loading else segment)
                held = pool.submit(run, "opaque", gate=str(forward), limit=8)
                if both_loading:
                    # The preferred owner waits behind the cooperative owner's startup lock.
                    until = monotonic() + 5
                    while call(sock, {"instances": True})["instances"]["opaque"]["state"] != "starting":
                        assert monotonic() < until
                        sleep(0.001)
                else:
                    entered(load if cold else forward)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(5)
                    client.connect(str(sock))
                    urgent = dict(
                        id="priority",
                        model="urgent",
                        task="run",
                        priority=8,
                        input={"limit": 1},
                    )
                    client.sendall(json.dumps({"submit": urgent}).encode() + b"\n")
                    with client.makefile("r") as responses:
                        assert json.loads(responses.readline())["accepted"]
                        if not keep_loading:
                            load.touch()
                            entered(forward)
                            # LOAD and the first inference run on independent threads.
                            until = monotonic() + 5
                            while not call(sock, {"instances": True})["instances"][
                                "opaque"
                            ].get("load_report"):
                                assert monotonic() < until
                                sleep(0.001)
                        if both_loading:
                            iterative_load.touch()
                            entered(segment)
                            until = monotonic() + 5
                            while call(sock, {"instances": True})["instances"]["iterative"]["state"] == "starting":
                                assert monotonic() < until
                                sleep(0.001)
                        start = monotonic()
                        segment.touch()
                        answer = json.loads(responses.readline())
                        foreground_ms = (monotonic() - start) * 1000
                        assert answer["ok"] == 1 and answer["plan"] == "alternative", (
                            answer
                        )
                result = active.result(timeout=5)
                counts = [row["work"]["count"] for row in result["trace"]]
                assert result["ok"] == 8 and counts == ([8] if previous else [1, 7]), (
                    counts
                )
                assert not held.done()
            finally:
                iterative_load.touch()
                load.touch()
                segment.touch()
                forward.touch()
            late = held.result(timeout=5)
            assert late["ok"] == (8 if cooperative_preferred else 1)
            late_turns = [row["work"]["count"] for row in late["trace"]]
            if cooperative_preferred:
                assert late_turns == ([1, 7] if previous else [8]), late_turns
            return dict(
                controller_sha256=digest,
                urgent_during_load=cold,
                still_loading_at_reply=keep_loading,
                cooperative_loading_at_arrival=both_loading,
                cooperative_turns=counts,
                **({"late_cooperative_turns": late_turns} if cooperative_preferred else {"terminal_completed": True}),
                foreground_plan=answer["plan"],
                foreground_after_release_ms=foreground_ms,
            )


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    previous = "--previous" in sys.argv[2:]
    cases = [(False, False, False), (True, False, False), (True, True, False)]
    cooperative_preferred = "--both-cooperative" in sys.argv[2:]
    if "--concurrent-load" in sys.argv[2:] or cooperative_preferred:
        cases = [(True, True, True)]
    print(
        json.dumps(
            [
                trial(binary, cold, previous=previous, keep_loading=held, both_loading=both,
                      cooperative_preferred=cooperative_preferred)
                for cold, held, both in cases
            ],
            indent=2,
        )
    )
