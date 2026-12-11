"""Exercise optional installed and packaged decoders through the local MuxRT executable."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.harness import binaries
from tests.harness.service import ROOT

sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.speculation import greedy_commit


class SpeculativePackage(unittest.TestCase):
    def test_greedy_commit(self):
        self.assertEqual(greedy_commit([], [3], 2), ([3], 0))
        self.assertEqual(greedy_commit([3, 5], [3, 5, 7], 3), ([3, 5, 7], 2))
        self.assertEqual(greedy_commit([3, 5], [3, 4, 9], 3), ([3, 4], 1))
        self.assertEqual(greedy_commit([6, 5], [3, 4, 9], 3), ([3], 0))
        self.assertEqual(greedy_commit([3, 5], [3, 5, 7], 1), ([3], 1))
        self.assertEqual(greedy_commit([3, 5], [3, 5, 7], 0), ([], 0))
        self.assertEqual(greedy_commit([3, 5], [3, 5, 7], 4, {3}), ([3], 1))
        with self.assertRaises(ValueError):
            greedy_commit([3, 5], [3], 3)

    def test_decode_profiles(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixtures = ROOT / "tests/fixtures/speculative"
            shutil.copyfile(fixtures / "model.py", folder / "model.py")
            shutil.copyfile(fixtures / "decoder.py", folder / "decoder.py")
            target = dict(resident_mib={"cpu:0": 32}, work_mib={}, session_mib={})
            plugin = dict(entrypoint="decoder:bind", options={"mismatch": 99})
            common = dict(target, plugin_warmups={"speculative_decoding": {"prompt": [1, 2]}})
            profiles = [
                dict(target, profile="plain", files=["model.py"]),
                dict(common, profile="packaged", speculative_decoding=plugin),
                dict(common, profile="failed-probe", speculative_decoding=plugin,
                     plugin_warmups={"speculative_decoding": {"prompt": [1], "expect_accepted": 2}}),
                dict(common, profile="installed", files=["model.py"],
                     speculative_decoding=dict(plugin, source="installed", entrypoint="test_drafter:bind")),
            ]
            manifest = dict(abi=1, model="counter", tasks=["generate", "score"], files=["model.py", "decoder.py"],
                            entrypoint="model:load", targets={"linux-host": profiles})
            (folder / "muxrt_model.json").write_text(json.dumps(manifest))
            catalog = subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", folder,
                                              "--device", "cpu:0", "--disable-device-plugin", "cuda",
                                              "--disable-device-plugin", "intel-npu"])
            plans = {p["profile"]: p for p in json.loads(catalog)["plans"]}
            self.assertNotIn("decoder.py", plans["plain"]["release"])
            self.assertNotIn("decoder.py", plans["installed"]["release"])
            path = folder / "catalog.json"
            path.write_bytes(catalog)
            env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), PYTHONPATH=str(folder / "wheel"))
            binary = os.environ.get("MUXRT_BIN", binaries.muxrt())

            def run(profile, task="generate"):
                job = dict(id="fixture", plan=plans[profile]["id"], task=task,
                           input={"prompt": [2, 3], "limit": 9})
                reply = subprocess.check_output([binary, "run", path], input=json.dumps(job) + "\n",
                                                text=True, env=env)
                return json.loads(reply)

            expected = run("plain")["ok"]
            self.assertEqual(len(expected), 9)
            self.assertEqual(run("packaged")["ok"], expected)
            self.assertIn("did not confirm readiness", run("failed-probe")["error"])
            self.assertIn("test_drafter", run("installed")["error"])
            (folder / "wheel").mkdir()
            shutil.copyfile(fixtures / "decoder.py", folder / "wheel/test_drafter.py")
            self.assertEqual(run("installed")["ok"], expected)
            self.assertEqual(run("installed", "score")["ok"], run("plain", "score")["ok"])
            self.assertEqual(run("plain")["ok"], expected)


if __name__ == "__main__":
    unittest.main()
