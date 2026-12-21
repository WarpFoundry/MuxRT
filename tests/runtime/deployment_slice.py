"""Check a deployment's cooperative budget through the service and offline SDK."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve
from tests.harness import binaries


RUNNER = """
class Runner:
    def __init__(self):
        self.storage = bytearray(1 << 20)

    def fixed_memory_receipt(self):
        return {"backend": "fixture", "backed_bytes": len(self.storage)}

    def open(self, task, data):
        return data

    def step(self, state):
        return {"phase": "observed", "output": {"budget": None}}

    def step_with_budget(self, state, budget_ms):
        return {"phase": "observed", "output": {"budget": budget_ms}}


def load(context):
    return Runner()
"""


class DeploymentSlice(unittest.TestCase):
    def test_service_sdk_and_catalog_override(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            package = root / "model"
            package.mkdir()
            (package / "runner.py").write_text(RUNNER)
            target = dict(resident_mib={"cpu:0": 1}, work_mib={}, session_mib={})
            manifest = dict(abi=1, model="slice-probe", tasks=["observe"], files=["runner.py"],
                            entrypoint="runner:load", targets={"linux-host": target})
            (package / "muxrt_model.json").write_text(json.dumps(manifest))

            # A host-backed test queue lets the real worker run without hardware dependencies.
            inventory = root / "inventory"
            device = dict(provider="linux-host", ready=True, device_class="npu",
                          features=[], memory_domains=["cpu:0"])
            host_mib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1 << 20)
            report = dict(devices={"cpu:0": host_mib}, compute_devices={"cpu:0": device},
                          features={"cpu:0": []})
            inventory.write_text(f"#!{sys.executable}\nprint({json.dumps(report)!r})\n")
            inventory.chmod(0o755)
            env = dict(os.environ, MUXRT_DEVICE_INVENTORY=str(inventory),
                       MUXRT_CACHE=str(root / "cache"), MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
            row = dict(path=str(package), device="cpu:0", prewarm=False)
            dep = root / "deployment.json"
            job = dict(id="request", model="slice-probe", task="observe", input={})
            command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", dep]
            for fields, expected in [({}, None), ({"step_slice_ms": 42, "direct_stream": dict(turns=16, cpu_placement="inherit")}, 42)]:
                config = dict(models=[row], **fields)
                dep.write_text(json.dumps(config))
                catalog = json.loads(subprocess.check_output(command, env=env))
                self.assertEqual(catalog.get("step_slice_ms"), expected)
                self.assertEqual(catalog.get("direct_stream"), fields.get("direct_stream"))
                plan, = catalog["plans"]
                sdk = subprocess.check_output(
                    [binaries.example("stream_input"), dep, plan["id"]],
                    input=json.dumps(job) + "\n", text=True, env=env)
                with serve(root, config, env) as socket:
                    service = call(socket, job)["ok"]
                for result in (json.loads(sdk)["ok"], service):
                    if expected is None:
                        self.assertIsNone(result["budget"])
                    else:
                        self.assertGreater(result["budget"], 0)
                        self.assertLessEqual(result["budget"], expected)

            override = json.loads(subprocess.check_output([*command, "--step-slice-ms", "9"], env=env))
            self.assertEqual(override["step_slice_ms"], 9)
            self.assertEqual(override["plans"][0]["id"], plan["id"])
            for invalid in [True, 0, -1, 2**64, "42"]:
                with self.subTest(invalid=invalid):
                    dep.write_text(json.dumps(dict(models=[row], step_slice_ms=invalid)))
                    result = subprocess.run(command, capture_output=True, text=True, env=env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("step_slice_ms", result.stderr)
