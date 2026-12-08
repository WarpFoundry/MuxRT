"""Observe worker turn widths when a cold fixed replica misses GPU capacity by one MiB."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory


def worker():
    import torch
    from runtime.task_worker import serve
    from tests.runtime.delayed_worker_reply import wait_file

    class Counter:
        def __init__(self, plan):
            queue, = plan["compute"]
            self.device = "cuda:0" if queue.startswith("cuda:") else "cpu"

        def fixed_warmup(self, plan):
            return {"sample": torch.ones(1, device=self.device).int().item()}

        def open(self, task, data):
            return dict(data=data, value=torch.zeros(1, device=self.device), widths=[])

        def step_with_budget(self, state, budget_ms):
            data, widths = state["data"], state["widths"]
            left = data["units"] - sum(widths)
            width = min(left, max(1, int(budget_ms)))
            if not widths and data.get("gate"):
                gate = Path(data["gate"])
                gate.with_suffix(".entered").touch()
                wait_file(gate, 30)
                width = 1
            widths.append(width)
            value = int(state["value"].add_(width).item())
            row = dict(phase="count", work=dict(unit="items", count=width))
            if width == left:
                row["output"] = dict(value=value, widths=widths)
            return row

        def step(self, state):
            return self.step_with_budget(state, state["data"]["units"])

    serve(Counter)


def replay(binary, python, gpu):
    from tests.harness.service import call
    from tests.runtime.delayed_worker_reply import wait_file
    from tests.harness.package_checkpoints import measured_service

    grant = 1024
    cpu = "cpu:0"
    plans = []
    for name, model, queue in [("active", "background", gpu), ("cold", "foreground", gpu),
                               ("alternate", "foreground", cpu)]:
        p = dict(id=name, model=model, tasks=["count"], plugin="worker", compute=[queue],
                 resident_mib={queue: grant if queue == gpu else 16}, work_mib={}, session_mib={},
                 step_ms=60_000 if model == "foreground" else 1, max_sessions=2)
        if queue == gpu:
            p["fixed_memory"] = dict(outside_pool_mib=128)
        plans.append(p)
    cfg = dict(version=1, step_slice_ms=80, devices={gpu: grant * 2 - 1, cpu: 4096}, plans=plans,
               plugins=dict(worker=dict(program=str(python), args=[str(Path(__file__).resolve()), "--worker"])))
    env = dict(os.environ, MUXRT_POLICY="interactive", PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with measured_service(root, cfg, env, binary=binary) as (sock, digest), ThreadPoolExecutor(2) as pool:
            occupied = []
            gates = [root / "gpu-gate", root / "cpu-gate"]
            try:
                for plan, gate, units in zip(["active", "alternate"], gates, [9, 1], strict=True):
                    occupied.append(pool.submit(call, sock, dict(
                        id=plan, plan=plan, task="count", input=dict(gate=str(gate), units=units))))
                    wait_file(gate.with_suffix(".entered"), 30)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(30)
                    client.connect(str(sock))
                    urgent = dict(id="urgent", task="count", model="foreground", priority=4,
                                  deadline_ms=30_000, input=dict(units=1))
                    client.sendall(json.dumps({"submit": urgent}).encode() + b"\n")
                    with client.makefile() as stream:
                        assert json.loads(stream.readline())["accepted"]
                        gates[0].touch()
                        background = occupied[0].result(timeout=15)["ok"]
                        gates[1].touch()
                        foreground = json.loads(stream.readline())
                assert occupied[1].result()["ok"]["value"] == 1
                assert foreground["plan"] == "alternate" and foreground["ok"]["value"] == 1, foreground
                rows = call(sock, {"instances": True})["instances"]
                assert rows["cold"]["state"] == "unloaded"
                fixed = rows["active"]["load_report"]["fixed_memory"]
                assert fixed["reserved_mib"][gpu] == grant and fixed["receipt"]["backed_bytes"] > 0
                assert background["value"] == 9
                return dict(controller_sha256=digest, background=background, foreground_plan=foreground["plan"],
                            grant_mib=grant, capacity_mib=cfg["devices"][gpu], backed_bytes=fixed["receipt"]["backed_bytes"])
            finally:
                for gate in gates:
                    gate.touch()


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        repo = Path(__file__).resolve().parents[2]
        sys.path[:0] = [str(repo / "src/platform/python"), str(repo / "src")]
        worker()
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        for key in ("binary", "python", "output"):
            cli.add_argument(key, type=Path)
        cli.add_argument("--gpu", required=True)
        cli.add_argument("--expected-widths", type=int, nargs="+", default=[1, 8],
                         help="expected GPU work units per turn, including the gated first unit")
        args = cli.parse_args()
        result = replay(args.binary.resolve(), args.python.absolute(), args.gpu)
        assert result["background"]["widths"] == args.expected_widths, result
        args.output.write_text(json.dumps(result, indent=2) + "\n")
