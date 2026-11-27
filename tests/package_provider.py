"""Use the ABI 1 directory tool with a device provider outside the source tree."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from service import ROOT

PROVIDER = """
PLUGIN_ID = "fixture"
DEVICE_ABI = 1
def probe():
    return {"compute": {key: {"ready": True, "features": [], "memory_domains": ["cpu:0"]}
                        for key in ("test:0", "test:1")}, "domains": {}}
def bind_package(queue, target, release):
    if queue["id"] == "test:0":
        raise OSError("queue down")
    return "external", {"program": "unused"}, {"queue": queue["id"]}
"""


def trial():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "device_plugin.py"
        provider.write_text(PROVIDER)
        common = {"resident_mib": {}, "session_mib": {}, "work_mib": {}}
        package = {
            "abi": 1,
            "files": [],
            "tasks": ["classify", "features"],
            "quality": {"suite": "fixture", "score": 0.9},
            "targets": {
                "linux-host": common | {"input_equals": {"/mode": "score"}},
                "fixture": common
                | {"provider_options": {}, "quality": None, "tasks": ["classify"]},
            },
        }
        (root / "edge_model.py").write_text("EDGE_MODEL = " + repr(package))
        result = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "tools/catalog.py",
                    root,
                    "--device-plugin",
                    provider,
                ]
            )
        )
        plans = {p["compute"][0]: p for p in result["plans"]}
        assert set(plans) == {"cpu:0", "test:1"}
        assert plans["cpu:0"]["tasks"] == ["classify", "features"]
        assert plans["test:1"]["tasks"] == ["classify"]
        assert plans["cpu:0"]["input_equals"] == {"/mode": "score"}
        assert "input_equals" not in plans["test:1"]
        assert plans["test:1"]["options"]["queue"] == "test:1"
        assert (
            plans["test:1"]["options"]["revision"]
            == plans["cpu:0"]["options"]["revision"]
        )
        assert (
            plans["cpu:0"]["quality"] == package["quality"]
            and "quality" not in plans["test:1"]
        )
        assert result["device_probe_errors"][f"test:0/{root.name}"] == "queue down"


if __name__ == "__main__":
    trial()
