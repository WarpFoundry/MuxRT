"""Keep a real CUDA worker step active until the test releases its queue."""

from pathlib import Path
from time import monotonic

import torch

EDGE_MODEL = {
    "abi": 1,
    "model": "cuda-queue",
    "tasks": ["score"],
    "files": [],
    "targets": {
        "cuda": {
            "resident_mib": {"$device": 512, "cpu:0": 768},
            "session_mib": {},
            "work_mib": {"$device": 8},
        }
    },
}


def load_model(context):
    weight = torch.ones((256, 256), device="cuda")

    def score(task, data):
        gate = Path(data["gate"]) if "gate" in data else None
        deadline = monotonic() + 30
        iterations = 0
        while True:
            result = weight @ weight
            torch.cuda.synchronize()
            iterations += 1
            if gate is None:
                break
            if iterations == 1:
                (gate / "active").touch()
            if (gate / "release").exists():
                break
            if monotonic() >= deadline:
                raise TimeoutError("GPU queue hold expired")
        return {"value": result[0, 0].item(), "submissions": iterations}

    return score
