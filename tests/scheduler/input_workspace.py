"""Exercise package-defined first-forward memory bounds under shared CUDA pressure."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call

MODEL = """
import torch

class Waiting:
    def open(self, task, data):
        return object()

    def step(self, state):
        return {"phase": "wait", "input_boundary": {"update": "held"}}

def load_model(context):
    if context["plan"]["id"] == "holder":
        return Waiting()
    gain = torch.tensor(int((context["root"] / "weight").read_text()), device="cuda")
    def predict(task, data):
        samples = data["rows"]
        before = torch.cuda.memory_allocated()
        x = torch.empty((len(samples), 262144), device=gain.device)
        allocated = torch.cuda.memory_allocated() - before
        for row, value in zip(x, samples):
            row.fill_(value).mul_(gain)
        return {"activation_bytes": allocated, "values": x[:, -1].tolist()}
    return predict
"""


def setup(root, python):
    pkg = root / "model"
    pkg.mkdir()
    target = {
        "resident_mib": {"$device": 384},
        "session_mib": {},
        "load_work_mib": {"$device": 6},
        "work_mib": {"$device": 32},
        "input_workspace": {
            "apply": {
                "array": "/rows",
                "tiers": [
                    {"max_items": 4, "work_mib": {"$device": 4}},
                    {"max_items": 8, "work_mib": {"$device": 8}},
                ],
            }
        },
    }
    spec = {
        "abi": 1,
        "tasks": ["apply", "hold"],
        "files": ["weight"],
        "targets": {"cuda": target},
    }
    (pkg / "weight").write_text("3")
    (pkg / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    cfg = catalog(pkg, "--gpu-only", "--python", python)
    (model,) = cfg["plans"]
    model["id"] = "transform"
    (device,) = model["compute"]
    holder = dict(
        model,
        id="holder",
        tasks=["hold"],
        work_mib={device: 1},
        load_work_mib={device: 1},
    )
    del holder["input_workspace"]
    cfg["plans"].append(holder)
    cfg["devices"][device] = 776
    return cfg, device


def replay(folder, cfg, device, engine, current):
    folder.mkdir()
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"))

    def job(count):
        return {
            "id": f"rows-{count}",
            "plan": "transform",
            "task": "apply",
            "trace": True,
            "input": {"rows": list(range(count))},
        }

    rows = []
    with serve(folder, cfg, env, binary=engine) as sock:
        held = call(sock, {"id": "held", "task": "hold", "plan": "holder", "input": {}})
        assert held["partial"] == "held", held
        if current:
            assert (
                call(sock, {"models": True})["plans"]["transform"]["input_workspace"]
                == cfg["plans"][0]["input_workspace"]
            )
        for count, budget in [(3, 6), (4, 4), (8, 8), (9, None)]:
            req = job(count)
            # The cold CUDA worker needs time to import its tensor library.
            reply = call(sock, req | {"deadline_ms": 8000 if budget else 200})
            if not current or budget is None:
                assert reply.get("error_kind") == "deadline" and not reply.get(
                    "trace"
                ), reply
                rows.append({"count": count, "result": "expired_before_dispatch"})
                continue
            (step,) = reply["trace"]
            assert step["reserved_work_mib"][device] == budget, step
            expected = {
                "activation_bytes": count * 2**20,
                "values": [x * 3 for x in range(count)],
            }
            assert reply["ok"] == expected, reply
            rows.append({"count": count, "reserved_mib": budget, **expected})
        call(sock, {"cancel": "held"})
        req = job(9)
        reply = call(sock, req)
        assert reply["trace"][0]["reserved_work_mib"][device] == 32, reply
        expected = {"activation_bytes": 9 * 2**20, "values": [x * 3 for x in range(9)]}
        assert reply["ok"] == expected, reply
    if current:
        sdk = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/stream_input",
                    folder / "catalog.json",
                    "transform",
                ],
                input=json.dumps(req) + "\n",
                text=True,
                env=env,
            )
        )
        assert sdk["ok"] == expected, sdk
    return {"under_pressure": rows, "after_release": expected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["python", "report", "--baseline"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg, gpu = setup(root, args.python.resolve())
        result = {
            "device": gpu,
            "capacity_mib": 776,
            "available_after_two_residents_mib": 8,
            "deadline_ms_by_count": {3: 8000, 4: 8000, 8: 8000, 9: 200},
        }
        if args.baseline:
            result["before"] = replay(
                root / "before", cfg, gpu, args.baseline.resolve(), False
            )
        result["after"] = replay(
            root / "after", cfg, gpu, ROOT / "target/release/muxrt", True
        )
        args.report.write_text(json.dumps(result, indent=2) + "\n")
