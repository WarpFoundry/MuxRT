"""Calibrate a partially backed CUDA pool and check later backing in the service ledger."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def trial(folder, launcher):
    pkg = folder / "pool"
    pkg.mkdir()
    spec = {
        "abi": 1,
        "model": "pool",
        "files": [],
        "tasks": ["predict"],
        "targets": {
            "cuda": {
                "resident_mib": {"$device": 384},
                "work_mib": {"$device": 8},
                "session_mib": {},
                "memory_profile": {
                    "margin_percent": 20,
                    "cases": [{"task": "predict", "inputs": [1]}],
                },
            }
        },
    }
    (pkg / "muxrt_model.py").write_text(
        "MUXRT_MODEL = "
        + repr(spec)
        + """
import torch
class Pool:
    def __init__(self, context):
        self.domain = context["device"]
        self.grant = context["plan"]["resident_mib"][self.domain]
        self.blocks = []
        self.grow()
    def grow(self):
        self.blocks.append(torch.full((16 << 20,), 7, dtype=torch.uint8, device="cuda"))
    def resident_pool_bytes(self):
        return {self.domain: {"quota": 96 << 20, "allocated": len(self.blocks) * (16 << 20),
                              "allocation_generation": len(self.blocks)}}
    def __call__(self, task, count):
        for i in range(count):
            self.grow()
        return {"grant":self.grant, "checksum":sum(x[-1].item() for x in self.blocks)}
load_model = Pool
"""
    )
    config = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                pkg,
                "--gpu-only",
                "--python",
                launcher,
            ]
        )
    )
    (plan,) = config["plans"]
    (device,) = plan["compute"]
    env = os.environ | {"MUXRT_CACHE": str(folder / "cache")}
    with serve(folder, config, env) as sock:
        subprocess.run(
            [ROOT / "target/release/muxrt", "start", sock, plan["id"]],
            check=True,
            capture_output=True,
            timeout=45,
        )
        state = call(sock, {"instances": True})["instances"][plan["id"]]
        report = state["lifecycle"]["memory_profile"]
        load = report["load"]
        end = report["cases"][0]["sample"]
        assert load["resident_pool"] == {"quota": 96 << 20, "allocated": 16 << 20}
        assert end["resident_pool"] == {"quota": 96 << 20, "allocated": 32 << 20}
        bound = max(load["driver_mib"] + 80, end["driver_mib"] + 64)
        expected = (bound * 120 + 99) // 100
        assert report["resident_with_pool_mib"] == bound
        assert state["resident_mib"][device] == expected
        assert (
            report["resident_mib"] == max(load["driver_mib"], end["driver_mib"]) < bound
        )

        def owner():
            return next(
                row
                for row in call(sock, {"resources": True})["owners"]
                if row["kind"] == "resident" and row["plan"] == plan["id"]
            )

        first = owner()
        assert first["resident_pool_bytes"][device]["allocated"] == 16 << 20
        output = call(
            sock, {"plan": plan["id"], "id": "fill", "task": "predict", "input": 5}
        )
        assert output["ok"] == {"grant": expected, "checksum": 42}, output
        full = owner()
        assert full["resident_pool_bytes"][device]["allocated"] == 96 << 20
        assert first["reserved_mib"] == full["reserved_mib"] == {device: expected}
    return {
        "device": device,
        "pool_quota_mib": 96,
        "load": load,
        "after_dummy": end,
        "driver_resident_mib": report["resident_mib"],
        "resident_including_unused_pool_mib": bound,
        "effective_resident_mib": expected,
        "margin_percent": 20,
        "full_pool_result": output["ok"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(Path(tmp), args.python.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
