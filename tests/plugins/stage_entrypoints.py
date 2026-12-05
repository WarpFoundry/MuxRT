"""Activate release-local providers through a manifest, the service and the offline SDK."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


class StageEntrypoints(unittest.TestCase):
    def test_only_selected_release_code_is_loaded_and_shared_with_the_model(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "package"
            package.mkdir()
            (package / "ops.py").write_text(
                "class Reading(int): pass\n"
                "def adjust(value): return Reading(value + 3)\n"
            )
            (package / "unused.py").write_text("raise AssertionError('unused provider imported')\n")
            (package / "model.py").write_text(
                "from .ops import Reading\n"
                "def load(context):\n"
                "    stages = context['stage_providers']\n"
                "    assert set(stages) == {'observe', 'decide'}\n"
                "    def predict(task, value):\n"
                "        first = stages['observe']['adjust'](value)\n"
                "        assert type(first) is Reading\n"
                "        return stages['decide']['adjust'](first)\n"
                "    def bind(selected):\n"
                "        assert selected['observe']['internal'] == 'built-in'\n"
                "        return selected\n"
                "    predict.bind_stages = bind\n"
                "    return predict\n"
            )
            contract = dict(name="sensor.offset", version=1)
            offer = dict(offers=contract, devices=["cpu"])
            adjust = dict(requires=contract, provider="offset")
            spec = dict(
                stages=dict(observe=dict(adjust=adjust, internal=dict(requires=contract, provider="built-in")),
                            decide=dict(adjust=adjust, optional=dict(requires=contract, optional=True))),
                providers={"offset": offer, "built-in": offer, "unused": offer},
            )
            target = dict(stage_composition=spec, stage_entrypoints={"offset": "ops:adjust", "unused": "unused:load"},
                          resident_mib={"cpu:0": 16}, work_mib={}, session_mib={})
            manifest = dict(abi=1, model="sensor", tasks=["measure"], files=["model.py", "ops.py", "unused.py"],
                            entrypoint="model:load", targets={"linux-host": target})
            path = package / "muxrt_model.json"
            command = [sys.executable, ROOT / "tools/catalog.py", package, "--device", "cpu:0",
                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"))
            path.write_text(json.dumps(manifest))
            catalog = json.loads(subprocess.check_output(command, env=env))
            (plan,) = catalog["plans"]
            request = dict(id="sensor", task="measure", input=4, plan=plan["id"])
            with serve(work, catalog, env) as sock:
                self.assertEqual(call(sock, request).get("ok"), 10)
                receipt = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
                self.assertEqual(receipt["stage_bindings"], {
                    "observe": {"adjust": "offset", "internal": "built-in"}, "decide": {"adjust": "offset"}})
            sdk = ROOT / "target/release/examples/stream_input"
            result = subprocess.check_output([sdk, work / "catalog.json", plan["id"]],
                                             input=json.dumps(request) + "\n", text=True, env=env)
            self.assertEqual(json.loads(result)["ok"], 10)

            # Reject a bad selected export before calling the model factory.
            target["stage_entrypoints"]["offset"] = "ops:missing"
            path.write_text(json.dumps(manifest))
            invalid = json.loads(subprocess.check_output(command, env=env))
            with serve(work, invalid, env) as sock:
                failure = call(sock, dict(request, plan=invalid["plans"][0]["id"]))
                self.assertIn("stage provider offset", failure["error"])
                self.assertIn("ops:missing", failure["error"])

            for name, entry, reason in (("offset", "absent:load", "missing from target files"),
                                        ("unknown", "ops:adjust", "declared stage provider IDs")):
                target["stage_entrypoints"] = {name: entry}
                path.write_text(json.dumps(manifest))
                failed = subprocess.run(command, capture_output=True, text=True, env=env)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(reason, failed.stderr)
