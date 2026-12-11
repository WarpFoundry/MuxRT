"""An external package decides whether a decoded input fits its execution plan."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.harness.device_headroom import catalog
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call
from tests.harness import binaries

MODEL = """
from runtime.extension import PlanInputMismatch, SessionBusy

class Held:
    def __init__(self, model):
        self.model = model

    def close(self):
        self.model.held = False


class Model:
    def __init__(self, context):
        self.held = False
        self.limit = {"small": 2, "large": 4}[context["plan"]["profile"]]

    def open(self, task, data):
        if self.held:
            raise SessionBusy("workspace held until input completes")
        if data == "hold":
            self.held = True
            return Held(self)
        values = bytes.fromhex(data)
        if len(values) > self.limit:
            raise PlanInputMismatch(f"{len(values)} decoded bytes exceed {self.limit}")
        return values

    def step(self, values):
        if isinstance(values, Held):
            return {"phase":"pending", "input_boundary":{"update":0}}
        if not values:
            raise PlanInputMismatch("raised after open")
        return {"phase": "sum", "output": sum(values)}

load_model = Model
"""


def run():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "octets"
        package.mkdir()
        budget = {"resident_mib": {"cpu:0": 32}, "session_mib": {}, "work_mib": {}}
        spec = {
            "abi": 1,
            "tasks": ["sum"],
            "files": [],
            "targets": {
                "linux-host": [dict(budget, profile=p) for p in ("small", "large")]
            },
        }
        (package / "muxrt_model.py").write_text(
            "MUXRT_MODEL = " + repr(spec) + "\n" + MODEL
        )
        config = catalog("--device", "cpu:0", "--python", sys.executable, package)
        small = next(p["id"] for p in config["plans"] if p["profile"] == "small")
        large = next(p["id"] for p in config["plans"] if p["profile"] == "large")

        def job(name, data, **options):
            return dict(id=name, task="sum", input=data, trace=True, **options)

        with serve(root, config, os.environ.copy()) as sock:
            assert call(sock, job("warm", "01", plan=small))["ok"] == 1
            routed = call(sock, job("three", "010203"))
            assert routed["ok"] == 6 and routed["plan"] == large
            assert [(r["phase"], r["plan"]) for r in routed["trace"]] == [
                ("open_declined", small),
                ("sum", large),
            ]
            capped = call(sock, job("five", "0102030405"))
            assert capped["error_kind"] == "plan_input_mismatch"
            assert sorted(r["plan"] for r in capped["trace"]) == sorted([small, large])
            invalid = call(sock, job("invalid", "xyz"))
            assert invalid["error_kind"] == "invalid_request"
            late = call(sock, job("late", ""))
            assert (
                late["error_kind"] == "invalid_request"
                and late["error"] == "raised after open"
            )
            assert call(sock, job("another", "02", plan=small))["ok"] == 2

        with serve(root, config, os.environ.copy()) as sock:
            assert call(sock, job("holder", "hold", plan=small))["await_input"]
            routed = call(sock, job("alternate", "02"))
            assert routed["ok"] == 2 and routed["plan"] == large
            wait = routed["trace"][0]
            assert wait["phase"] == "open_wait" and wait["resources"]["owner"] == "holder"
            assert call(sock, {"cancel": "holder"})["cancel_requested"]

        sdk = subprocess.run(
            [
                binaries.example("stream_input"),
                root / "catalog.json",
                small,
            ],
            input=json.dumps(job("direct", "010203")) + "\n",
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert sdk.returncode and "3 decoded bytes exceed 2" in sdk.stderr


if __name__ == "__main__":
    run()
