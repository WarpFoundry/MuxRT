"""Exercise per-target worker transport selection and failure isolation on one queue."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


class ResultEncoder(unittest.TestCase):
    def test_models_on_one_queue_keep_independent_encoders(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            marker = work / "invoked"
            (work / "site_encoder.py").write_text(
                "from pathlib import Path\nfrom runtime.worker_frames import encode_frame\n"
                "def encode(reply):\n"
                f"    with Path({str(marker)!r}).open('a') as stream: stream.write('called\\n')\n"
                "    return encode_frame(reply)\n"
            )
            target = dict(resident_mib={"cpu:0": 16}, work_mib={}, session_mib={})
            profiles = [dict(target, profile="default"),
                        dict(target, profile="custom", result_encoder="site_encoder:encode"),
                        dict(target, profile="broken", result_encoder="json:missing_callable")]
            (work / "model.py").write_text(
                "def load(context):\n"
                "    def predict(task, value): return value\n"
                "    predict.load_report = {'result_encoder': 'unused:encode', "
                "'stage_bindings': {'unused': {'slot': 'unbound'}}, 'weights': 'loaded'}\n"
                "    return predict\n"
            )
            manifest = dict(abi=1, model="echo", tasks=["echo"], files=["model.py"],
                            entrypoint="model:load", targets={"linux-host": profiles})
            (work / "muxrt_model.json").write_text(json.dumps(manifest))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(work), str(ROOT / "src/platform/python"), str(ROOT / "src")]),
                       MUXRT_CACHE=str(work / "cache"))
            command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", work, "--device", "cpu:0",
                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
            config = json.loads(subprocess.check_output(command, env=env))
            plans = {p["id"].split("@profile=")[1]: p for p in config["plans"]}
            self.assertEqual(len({p["plugin"] for p in plans.values()}), 1)
            self.assertNotIn("result_encoder", plans["default"])

            def echo(sock, profile, ident):
                return call(sock, dict(id=ident, plan=plans[profile]["id"], input=ident, task="echo"))

            with serve(work, config, env) as sock:
                directory = call(sock, {"models": True})["plans"]
                self.assertNotIn("result_encoder", directory[plans["default"]["id"]])
                self.assertEqual(directory[plans["custom"]["id"]]["result_encoder"], "site_encoder:encode")
                self.assertEqual(echo(sock, "default", "a")["ok"], "a")
                self.assertFalse(marker.exists())
                self.assertEqual(echo(sock, "custom", "b")["ok"], "b")
                self.assertEqual(marker.read_text().splitlines(), ["called"])
                instances = call(sock, {"instances": True})["instances"]
                default_report = instances[plans["default"]["id"]]["load_report"]
                self.assertEqual(default_report["weights"], "loaded")
                self.assertNotIn("stage_bindings", default_report)
                self.assertNotIn("result_encoder", default_report)
                report = instances[plans["custom"]["id"]]["load_report"]
                self.assertEqual(report["result_encoder"], "site_encoder:encode")
                self.assertIn("error", echo(sock, "broken", "c"))
                self.assertEqual(echo(sock, "default", "d")["ok"], "d")
                self.assertEqual(echo(sock, "custom", "e")["ok"], "e")
                self.assertEqual(marker.read_text().splitlines(), ["called", "called"])

            # A raw ABI worker may ignore newer plan fields. Its missing receipt
            # must reject startup even if it claims successful model loading.
            raw = work / "raw.py"
            raw.write_text(
                "import sys, json\n"
                "for line in sys.stdin:\n"
                "    op = json.loads(line)['op']\n"
                "    print(json.dumps({'ok': {'abi': 1} if op == 'hello' else {}}), flush=True)\n"
            )
            stale = dict(config, plans=[plans["custom"]])
            key = plans["custom"]["plugin"]
            stale["plugins"] = {key: dict(config["plugins"][key], args=[str(raw)])}
            with serve(work, stale, env) as sock:
                self.assertIn("did not confirm", echo(sock, "custom", "raw")["error"])

            # The release and its worker command stay fixed while an installed
            # provider changes. Probe its source without importing the module.
            profiles[1]["memory_profile"] = dict(cases=[dict(task="echo", inputs=["probe"])])
            (work / "muxrt_model.json").write_text(json.dumps(manifest))
            config = json.loads(subprocess.check_output(command, env=env))
            selected, = [p for p in config["plans"] if p.get("result_encoder") == "site_encoder:encode"]
            modules = selected["memory_profile"]["python_modules"]
            self.assertIn("site_encoder", modules)
            self.assertIn("runtime.worker_memory", modules)
            probe_env = dict(env, MUXRT_PROFILE_MODULES=json.dumps(modules))
            probe = [sys.executable, ROOT / "src/platform/python/runtime/python_identity.py", "--abi-worker"]
            digests = []
            for revision in ("first", "second"):
                (work / "site_encoder.py").write_text(f"raise RuntimeError('{revision}')\n")
                identity = json.loads(subprocess.check_output(probe, env=probe_env))
                digests.append(identity["python_modules"]["site_encoder"][0][1])
            self.assertNotEqual(*digests)

    def test_nested_abi_worker_resolves_the_installed_encoder_before_loading_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            scripts = package / "worker"
            scripts.mkdir(parents=True)
            loaded = root / "model-loaded"
            (scripts / "main.py").write_text(
                "from pathlib import Path\nfrom runtime.task_worker import serve\n"
                "from runtime.forward import SingleForward\n"
                f"def load(plan):\n    Path({str(loaded)!r}).touch()\n"
                "    return SingleForward(lambda task, value: value)\nserve(load)\n"
            )
            site = root / "site"
            (site / "site_codec").mkdir(parents=True)
            (site / "site_codec/__init__.py").touch()
            (site / "site_codec/frames.py").write_text("from runtime.worker_frames import encode_frame as encode\n")
            target = dict(python_worker="worker/main.py", result_encoder="site_codec.frames:encode",
                          resident_mib={"cpu:0": 16}, session_mib={}, work_mib={})
            files = ["worker/main.py"]
            manifest = dict(abi=1, model="echo", tasks=["echo"], files=files, targets={"linux-host": target})
            env = dict(os.environ, PYTHONPATH=str(site), MUXRT_CACHE=str(root / "cache"))
            command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]

            def run():
                (package / "muxrt_model.json").write_text(json.dumps(manifest))
                config = json.loads(subprocess.check_output(command, env=env))
                with serve(root, config, env) as sock:
                    return call(sock, dict(id="check", task="echo", input=9, plan=config["plans"][0]["id"]))

            self.assertEqual(run()["ok"], 9)
            self.assertTrue(loaded.exists())
            loaded.unlink()
            shadow = scripts / "site_codec/__init__.py"
            shadow.parent.mkdir()
            shadow.write_text("raise AssertionError('release initializer was executed')\n")
            files.append(str(shadow.relative_to(package)))
            self.assertIn("shadowed by release module site_codec", run()["error"])
            self.assertFalse(loaded.exists())
