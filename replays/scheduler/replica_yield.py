"""Exercise a worker's live yield hint with a full or available independent replica."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.runtime.delayed_worker_reply import wait_file


def worker():
    import torch
    from runtime.cooperation import yield_requested
    from runtime.task_worker import serve

    class Counter:
        def __init__(self, plan):
            device = plan["compute"][0]
            self.device = "cuda:0" if device.startswith("cuda:GPU-") else device

        def fixed_warmup(self, plan):
            return {"sample": torch.ones(1, device=self.device).int().item()}

        def open(self, task, data):
            if data.get("hold"):
                yield dict(phase="listen", input_boundary={})
                return
            if "first_tokens" in data:
                yield dict(phase="opening", tokens=data["first_tokens"], next_phase="compute")
            value = torch.zeros(1, dtype=torch.int32, device=self.device)
            used = 0
            widths = []
            for i in range(data["steps"]):
                value.add_(1)
                count = int(value.item())
                used += 1
                if data.get("gate") and i == 0:
                    suffix = "-" + data["gate"] if isinstance(data["gate"], str) else ""
                    if data.get("record_hint"):
                        Path("page").write_text(os.environ["MUXRT_WORKER_YIELD_PAGE"])
                    Path("boundary" + suffix).touch()
                    wait_file(Path("admitted" + suffix), 15)
                if count != data["steps"] and not yield_requested():
                    continue
                if data.get("record_turn"):
                    Path("completed-turn").write_text(str(count))
                if count == data["steps"]:
                    yield dict(phase="compute", output=dict(value=count, turns=[*widths, used]))
                else:
                    widths.append(used)
                    yield dict(phase="compute", next_phase="compute")
                    used = 0

        def step(self, state):
            return next(state)

    serve(Counter)


def run(binary, python, slots, *, cpu_capacity=4096):
    from tests.harness.service import call
    from tests.harness.package_checkpoints import serve

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        plugin = dict(program=str(python), args=[str(Path(__file__).resolve()), "--worker"])
        plans = [dict(id=device, model="counter", tasks=["compute"], compute=[device], plugin="counter",
                      resident_mib={device: 128}, session_mib={device: 1}, work_mib={device: 1},
                      max_sessions=limit) for device, limit in (("cpu:0", slots), ("cuda:0", 2))]
        catalog = dict(version=1, devices={"cpu:0": cpu_capacity, "cuda:0": 4096}, plugins={"counter": plugin}, plans=plans)
        env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive")
        def job(id, **keys):
            return dict(id=id, model="counter", task="compute", **keys)
        with serve(root, catalog, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:
            assert call(sock, job("stream", plan="cpu:0", input={"hold": True}))["await_input"]
            assert call(sock, job("warm", plan="cuda:0", input={"steps": 1}))["ok"]["value"] == 1
            back = pool.submit(call, sock, job("background", plan="cuda:0", input={"steps": 8, "gate": True}))
            wait_file(root / "boundary", 15)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(20)
                client.connect(str(sock))
                submit = {"submit": job("foreground", priority=4, input={"steps": 1})}
                client.sendall(json.dumps(submit).encode() + b"\n")
                with client.makefile() as stream:
                    assert json.loads(stream.readline())["accepted"]
                    # One resident, one held session, one new session and one work unit.
                    cpu_available = slots >= 2 and cpu_capacity >= 128 + 1 + 1 + 1
                    if not cpu_available:
                        (root / "admitted").touch()
                    try:
                        foreground = json.loads(stream.readline())
                    finally:
                        (root / "admitted").touch()
            background = back.result()["ok"]
            assert background["value"] == 8 and foreground["ok"]["value"] == 1
            assert foreground["plan"] == ("cpu:0" if cpu_available else "cuda:0")
            return dict(slots=slots, cpu_capacity_mib=cpu_capacity, foreground_plan=foreground["plan"], background_turns=background["turns"])


if __name__ == "__main__":
    _REPO = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("baseline", "candidate", "worker", "output"):
            parser.add_argument(key, type=Path)
        args = parser.parse_args()
        results = {name: [run(binary.resolve(), args.worker.absolute(), slots) for slots in (1, 2)]
                   for name, binary in (("baseline", args.baseline), ("candidate", args.candidate))}
        assert results["candidate"][0]["background_turns"] == [1, 7]
        assert results["candidate"][1]["background_turns"] == [8]
        args.output.write_text(json.dumps(results, indent=2) + "\n")
