"""Use the ABI 1 directory tool with a device provider outside the source tree."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.harness.service import ROOT

PROVIDER = """
PLUGIN_ID = "fixture"
DEVICE_ABI = 1
def probe():
    return {"compute": {key: {"ready": True, "features": [], "memory_domains": ["cpu:0"]}
                        for key in ("test:0", "test:1")}, "domains": {}}
def bind_package(queue, target, release):
    if queue["id"] == "test:0":
        raise OSError("queue down")
    worker = ("external", {"program": "unused"}, {"queue": queue["id"]})
    if opt := target["provider_options"]:
        return *worker, {"/wire":1}, opt["optional"]
    return worker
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
        (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(package))
        command = [
            sys.executable,
            ROOT / "src/products/muxrt/tools/catalog.py",
            root,
            "--device-plugin",
            provider,
            "--device", "cpu:0",
            "--device", "test:0",
            "--device", "test:1",
        ]
        result = json.loads(subprocess.check_output(command))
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

        package["targets"]["linux-host"].update(
            session_mib={"$device": 8}, lazy_session_domains=["$device"]
        )
        target = package["targets"]["fixture"]
        package["targets"]["fixture"] = [
            dict(target, profile="single", input_equals={"/n": 1}, input_max_items={"classify": {"/frames": 0}}),
            dict(target, profile="double", input_equals={"/n": 2},
                 input_max_items={"classify": {"/frames": {"only": [2, 4]}}}),
            dict(target, profile="unsorted", input_max_items={"classify": {"/frames": {"except": [4, 2]}}}),
            dict(target, profile="invalid", tasks=["missing"]),
            dict(target, profile="bad-path", input_equals={"/mode~3": "score"}),
            dict(target, profile="bad-limit", input_max_items={"classify": {"/frames": True}}),
            dict(target, profile="unknown-file", files=["absent.blob"]),
            dict(target, profile="missing-domain", lazy_session_domains=["unknown"]),
        ]
        (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(package))
        result = json.loads(subprocess.check_output(command))
        named = {p["profile"]: p for p in result["plans"] if p.get("profile")}
        assert set(named) == {"single", "double"}
        assert next(p for p in result["plans"] if p["compute"] == ["cpu:0"])[
            "lazy_session_domains"
        ] == ["cpu:0"]
        assert (
            "session budget domains"
            in result["device_probe_errors"][
                f"test:1@profile=missing-domain/{root.name}"
            ]
        )
        assert len({p["id"] for p in named.values()}) == 2
        assert len({p["options"]["revision"] for p in result["plans"]}) == 1
        assert named["double"]["input_max_items"] == {"classify": {"/frames": {"only": [2, 4]}}}
        assert "invalid input_max_items" in result["device_probe_errors"][f"test:1@profile=unsorted/{root.name}"]
        assert named["single"]["input_max_items"] == {"classify": {"/frames": 0}}
        assert "invalid input_max_items" in result["device_probe_errors"][f"test:1@profile=bad-limit/{root.name}"]
        for name, n in [("single", 1), ("double", 2)]:
            assert named[name]["compute"] == ["test:1"] and named[name][
                "input_equals"
            ] == {"/n": n}
        assert (
            "nonempty subset"
            in result["device_probe_errors"][f"test:1@profile=invalid/{root.name}"]
        )
        assert (
            "invalid input JSON pointer"
            in result["device_probe_errors"][f"test:1@profile=bad-path/{root.name}"]
        )
        assert (
            "subset of the package release"
            in result["device_probe_errors"][f"test:1@profile=unknown-file/{root.name}"]
        )
        # A field may be omitted only when both the device and the model allow it.
        for model_optional, device_optional in [
            (True, False),
            (False, True),
            (True, True),
        ]:
            first = package["targets"]["fixture"][0]
            first.update(
                input_equals={"/wire": 1},
                input_optional=["/wire"] if model_optional else [],
                provider_options={"optional": ["/wire"] if device_optional else []},
            )
            (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(package))
            catalog = json.loads(subprocess.check_output(command))
            bound = next(p for p in catalog["plans"] if p.get("profile") == "single")
            assert bound.get("input_optional", []) == (
                ["/wire"] if model_optional and device_optional else []
            )
        package["targets"]["fixture"][1]["profile"] = "single"
        (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(package))
        duplicate = subprocess.run(command, capture_output=True, text=True)
        assert (
            duplicate.returncode and "duplicate deployment profile" in duplicate.stderr
        )


if __name__ == "__main__":
    trial()
