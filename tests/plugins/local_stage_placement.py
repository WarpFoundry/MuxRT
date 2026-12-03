"""Choose a physical queue after checking all selected stage providers."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.integration.service import ROOT

DEVICE = """
PLUGIN_ID = "dual-queue"
DEVICE_ABI = 1

def probe():
    return {"compute": {
        key: {"ready": True, "features": [], "memory_domains": ["cpu:0"]}
        for key in ("cuda:a", "cuda:b")
    }, "domains": {}}
"""


def trial():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        device = root / "device.py"
        device.write_text(DEVICE)
        (root / "model.py").write_text(
            "raise AssertionError('loaded during discovery')"
        )
        contract = dict(name="state", version=1)
        slot = dict(provider="local", requires=contract)
        provider = dict(offers=contract, devices=["cuda:b"])
        composition = dict(
            stages={
                "encode": {
                    "compute": slot,
                    "optional": dict(requires=contract, optional=True),
                }
            },
            providers={"local": provider},
        )
        target = dict(
            stage_composition=composition, resident_mib={}, work_mib={}, session_mib={}
        )
        manifest = dict(
            abi=1,
            tasks=["score"],
            files=["model.py"],
            entrypoint="model:load",
            targets={"dual-queue": target},
        )
        spec = root / "muxrt_model.json"
        spec.write_text(json.dumps(manifest))
        deployment = root / "deployment.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=".")])))
        cmd = [
            sys.executable,
            ROOT / "tools/catalog.py",
            "--deployment",
            deployment,
            "--device-plugin",
            device,
        ]
        (plan,) = json.loads(subprocess.check_output(cmd))["plans"]
        assert plan["compute"] == ["cuda:b"], plan["compute"]
        deployment.write_text(
            json.dumps(dict(models=[dict(path=".", device="cuda:a")]))
        )
        fail = subprocess.run(cmd, text=True, capture_output=True)
        assert (
            fail.returncode
            and "encode.compute" in fail.stderr
            and "cuda:a" in fail.stderr
        )
        provider["devices"] = ["cuda"]
        spec.write_text(json.dumps(manifest))
        (plan,) = json.loads(subprocess.check_output(cmd))["plans"]
        assert plan["compute"] == ["cuda:a"]


if __name__ == "__main__":
    trial()
