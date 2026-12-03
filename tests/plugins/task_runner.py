"""Exercise package-selected runners through catalog resolution and the shared service."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


class TaskRunner(unittest.TestCase):
    def test_package_runner_precedes_optional_decoder_and_uses_release_files(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "package"
            package.mkdir()
            (package / "model.py").write_text("def load(context): return (2, 3)\n")
            (package / "math_ops.py").write_text(
                "def dot(x, y): return sum(a*b for a,b in zip(x,y))\n"
            )
            (package / "project.py").write_text(
                "from .math_ops import dot\n"
                "def bind(weights, context, options):\n"
                "    return lambda task, values: dot(weights, values) + options['bias']\n"
            )
            (package / "outer.py").write_text(
                "def bind(runner, context, options):\n"
                "    def predict(task, values): return runner(task, values) * 2\n"
                "    predict.plugin_warmups = {'speculative_decoding': lambda cfg: {'ready': True}}\n"
                "    return predict\n"
            )
            target = dict(
                resident_mib={"cpu:0": 32},
                work_mib={},
                session_mib={},
                task_runner=dict(entrypoint="project:bind", options=dict(bias=1)),
            )
            manifest = dict(
                abi=1,
                model="projection",
                tasks=["project"],
                files=["model.py", "math_ops.py", "project.py", "outer.py"],
                entrypoint="model:load",
                targets={"linux-host": target},
            )
            path = package / "muxrt_model.json"
            catalog = [
                sys.executable,
                str(ROOT / "tools/catalog.py"),
                str(package),
                "--device",
                "cpu:0",
                "--disable-device-plugin",
                "cuda",
                "--disable-device-plugin",
                "intel-npu",
            ]
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"))
            for wrapped in (False, True):
                if wrapped:
                    target.update(
                        speculative_decoding=dict(entrypoint="outer:bind"),
                        plugin_warmups=dict(speculative_decoding={}),
                    )
                path.write_text(json.dumps(manifest))
                config = json.loads(subprocess.check_output(catalog, env=env))
                with serve(work, config, env) as sock:
                    response = call(
                        sock,
                        dict(
                            id="check", model="projection", task="project", input=[3, 5]
                        ),
                    )
                    self.assertEqual(
                        response.get("ok"), 44 if wrapped else 22, response
                    )
                # Exercise the same loaded package through the standalone Rust executor.
                sdk = ROOT / "target/release/examples/stream_input"
                job = dict(
                    id="sdk-check",
                    model="projection",
                    task="project",
                    input=[3, 5],
                    trace=True,
                )
                raw = subprocess.check_output(
                    [sdk, work / "catalog.json", config["plans"][0]["id"], "--reuse"],
                    input=json.dumps(job) + "\n",
                    text=True,
                    env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"),
                )
                receipt = json.loads(raw)
                self.assertEqual(receipt["ok"], 44 if wrapped else 22)
                self.assertGreater(
                    receipt["trace"][-1]["resources"]["worker_step_us"], 0
                )
            target["task_runner"]["entrypoint"] = "missing:bind"
            path.write_text(json.dumps(manifest))
            failed = subprocess.run(catalog, capture_output=True, text=True, env=env)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("missing from target files", failed.stderr)
