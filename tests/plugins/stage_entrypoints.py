"""Activate release-local providers through a manifest, the service and the offline SDK."""

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


class StageEntrypoints(unittest.TestCase):
    def test_stage_loader_accepts_an_older_catalog_and_skips_unused_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ops.py").write_text("def transform(x): return x * 2\n")
            (root / "unused.py").write_text("raise AssertionError('unselected export imported')\n")
            program = """
import sys
from runtime.release_modules import stage_loader

entries = {"active": "ops:transform", "unused": "unused:fail"}
plan = {"options": {"stage_entrypoints": entries}, "stage_bindings": {"score": {"op": "active"}}}
loader = stage_loader(lambda plan, slots: slots["score"]["op"](3), sys.argv[1])
assert loader(plan) == 6
plan["stage_bindings"] = {"score": {"op": "internal"}}
assert stage_loader(lambda plan, slots: slots)(plan) == {}
"""
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src/platform/python"), str(ROOT / "src")]))
            env.pop("MUXRT_RELEASE_ROOT", None)
            subprocess.run([sys.executable, "-c", program, directory], env=env, check=True)

    def test_dormant_and_installed_stage_exports_preserve_the_embedded_factory(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "package"
            package.mkdir()
            (package / "__init__.py").write_text("raise RuntimeError('unused release namespace')\n")
            entry = package / "muxrt_model.py"
            entry.write_text(
                "def load_model(context):\n"
                "    transform = context['stage_providers'].get('score', {}).get('op', abs)\n"
                "    def predict(task, value): return transform(value)\n"
                "    predict.bind_stages = lambda selected: selected\n"
                "    return predict\n"
            )
            exports = {"dormant": "unavailable:transform",
                       "external": {"source": "installed", "entrypoint": "operator:neg"}}
            for selected, expected in (({}, 3), ({"score": {"op": "external"}}, -3)):
                with self.subTest(selected=selected):
                    options = dict(entry=str(entry), revision="test", stage_entrypoints=exports)
                    frames = [dict(op="load", plan=dict(compute=["cpu:0"], options=options,
                                                        stage_bindings=selected)),
                              dict(op="infer", request=dict(id="one", task="score", input=3))]
                    wire = subprocess.check_output(
                        [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                        input="".join(json.dumps(row) + "\n" for row in frames), text=True)
                    loaded, output = map(json.loads, wire.splitlines())
                    self.assertIn("ok", loaded)
                    self.assertEqual(output["ok"]["output"], expected)

    def test_nested_worker_binds_release_exports_before_construction_in_both_entrypoints(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "package"
            scripts = package / "engine"
            scripts.mkdir(parents=True)
            # Device providers may materialize a callable lazily on attribute access.
            (scripts / "ops.py").write_text(
                "def __getattr__(name):\n"
                "    if name == 'transform': return lambda value: value + 7\n"
                "    raise AttributeError(name)\n"
            )
            worker = scripts / "launch" / "nested" / "worker.py"
            worker.parent.mkdir(parents=True)
            marker = work / "constructed"
            worker.write_text(
                "from pathlib import Path\n"
                "from runtime.release_modules import stage_loader\n"
                "from runtime.task_worker import serve\n"
                "from runtime.forward import SingleForward\n"
                "def load(plan, slots):\n"
                "    assert slots['apply']['op'] is slots['final']['op'], 'duplicate provider handle'\n"
                f"    Path({str(marker)!r}).touch()\n"
                "    def bind(selected):\n"
                "        runner.predict = lambda task, value: slots['apply']['op'](value)\n"
                "        return selected\n"
                "    runner = SingleForward(None)\n"
                "    runner.bind_stages = bind\n"
                "    return runner\n"
                "serve(stage_loader(load))\n"
            )
            contract = dict(name="transform", version=1)
            target = dict(python_worker=str(worker.relative_to(package)), stage_entrypoints={"custom": "engine.ops:transform"},
                          stage_composition=dict(stages={name: {"op": dict(provider="custom", requires=contract)} for name in ("apply", "final")},
                                                 providers={"custom": dict(offers=contract, devices=["cpu"])}),
                          resident_mib={"cpu:0": 16}, work_mib={}, session_mib={})
            spec = dict(abi=1, model="external", tasks=["apply"], files=[target["python_worker"], "engine/ops.py"],
                        targets={"linux-host": target})
            (package / "muxrt_model.json").write_text(json.dumps(spec))
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"))
            command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
            catalog = subprocess.check_output(command, env=env)
            path = work / "catalog.json"
            path.write_bytes(catalog)
            (plan,) = json.loads(catalog)["plans"]
            request = dict(id="custom", task="apply", plan=plan["id"], input=5)
            raw = subprocess.check_output([ROOT / "target/release/examples/stream_input", path, plan["id"]],
                                          input=json.dumps(request) + "\n", text=True, env=env)
            self.assertEqual(json.loads(raw)["ok"], 12)

            with serve(work, json.loads(catalog), env) as sock:
                self.assertEqual(call(sock, request).get("ok"), 12)
            self.assertTrue(marker.exists())
            marker.unlink()
            target["stage_entrypoints"]["custom"] = "engine.ops:missing"
            (package / "muxrt_model.json").write_text(json.dumps(spec))
            invalid = json.loads(subprocess.check_output(command, env=env))
            path.write_text(json.dumps(invalid))
            invalid_plan = invalid["plans"][0]["id"]
            failed = subprocess.run([ROOT / "target/release/examples/stream_input", path, invalid_plan],
                                    input=json.dumps(dict(request, plan=invalid_plan)) + "\n",
                                    capture_output=True, text=True, env=env)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("engine.ops:missing", failed.stderr)
            self.assertFalse(marker.exists())
            with serve(work, invalid, env) as sock:
                error = call(sock, dict(request, plan=invalid["plans"][0]["id"]))["error"]
                self.assertIn("engine.ops:missing", error)
                self.assertFalse(marker.exists())

    def test_abi_worker_site_stage_avoids_release_initializers_and_rejects_shadowing(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package, site = work / "release", work / "site"
            package.mkdir()
            site.mkdir()
            (package / "__init__.py").write_text("raise AssertionError('unexpected release initialization')\n")
            (site / "scale.py").write_text("def apply(x): return x * 3\n")
            program = """
from runtime.release_modules import stage_loader
plan = {"options": {"stage_entrypoints": {"p": {"source": "installed", "entrypoint": "scale:apply"}}},
        "stage_bindings": {"score": {"op": "p"}}}
assert stage_loader(lambda plan, slots: slots["score"]["op"](4))(plan) == 12
"""
            env = dict(os.environ, MUXRT_RELEASE_ROOT=str(package),
                       PYTHONPATH=os.pathsep.join(map(str, [package, site, ROOT / "src/platform/python", ROOT / "src"])))
            run = [sys.executable, "-c", program]
            subprocess.run(run, env=env, check=True)
            (package / "scale.py").write_text("raise AssertionError('unexpected shadow import')\n")
            rejected = subprocess.run(run, env=env, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("shadowed by release module scale", rejected.stderr)

    def test_installed_stage_can_be_shared_without_packaging_a_runner_adapter(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "release"
            package.mkdir()
            site = work / "site"
            site.mkdir()
            (site / "sensor_op.py").write_text(
                "def __getattr__(name):\n"
                "    if name == 'offset': return lambda value: value + 4\n"
                "    raise AttributeError(name)\n"
            )
            (package / "model.py").write_text(
                "def load(context):\n"
                "    handles = context['stage_providers']\n"
                "    fn = handles['read']['op']\n"
                "    assert fn is handles['score']['op']\n"
                "    def run(task, value): return fn(fn(value))\n"
                "    run.bind_stages = lambda selected: selected\n"
                "    return run\n"
            )
            contract = dict(name="offset", version=1)
            offer = dict(offers=contract, devices=["cpu"])
            spec = dict(
                stages={name: {"op": dict(requires=contract, provider="site")} for name in ("read", "score")},
                providers={"site": offer, "unused": offer},
            )
            entries = {name: dict(source="installed", entrypoint=export) for name, export in
                       (("site", "sensor_op:offset"), ("unused", "missing_unused_plugin:offset"))}
            target = dict(stage_composition=spec, stage_entrypoints=entries, resident_mib={"cpu:0": 16},
                          work_mib={}, session_mib={})
            manifest = dict(abi=1, model="sensor", tasks=["measure"], entrypoint="model:load",
                            files=["model.py"], targets={"linux-host": target})
            path = package / "muxrt_model.json"
            path.write_text(json.dumps(manifest))
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"), PYTHONPATH=str(site))
            cmd = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
                   "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
            def catalog():
                return json.loads(subprocess.check_output(cmd, env=env))
            config = catalog()
            plan, = config["plans"]
            request = dict(id="a", plan=plan["id"], task="measure", input=5)
            with serve(work, config, env) as sock:
                self.assertEqual(call(sock, request).get("ok"), 13)
                report = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
                self.assertEqual(report["stage_bindings"], {"read": {"op": "site"}, "score": {"op": "site"}})
            raw = subprocess.check_output([ROOT / "target/release/examples/stream_input", work / "catalog.json", plan["id"]],
                                          env=env, input=json.dumps(request) + "\n", text=True)
            self.assertEqual(json.loads(raw)["ok"], 13)
            entries["site"]["entrypoint"] = "sensor_op:absent"
            path.write_text(json.dumps(manifest))
            config = catalog()
            with serve(work, config, env) as sock:
                failure = call(sock, dict(request, plan=config["plans"][0]["id"]))
                self.assertIn("sensor_op:absent", failure["error"])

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
                "    ready = []\n"
                "    def probe(config):\n"
                "        ready.append(config['offset'])\n"
                "        return dict(ready=True, offset=ready[0])\n"
                "    def predict(task, value):\n"
                "        assert ready == [3]\n"
                "        first = stages['observe']['adjust'](value)\n"
                "        assert type(first) is Reading\n"
                "        return stages['decide']['adjust'](first)\n"
                "    def bind(selected):\n"
                "        assert selected['observe']['internal'] == 'built-in'\n"
                "        context['register_plugin_warmup']('offset', probe)\n"
                "        return selected\n"
                "    predict.bind_stages = bind\n"
                "    return predict\n"
                "def wrap(target, context, options):\n"
                "    def predict(task, value): return target(task, value)\n"
                "    return predict\n"
                "wrap.requires_bound_target = True\n"
            )
            contract = dict(name="sensor.offset", version=1)
            offer = dict(offers=contract, devices=["cpu"])
            adjust = dict(requires=contract, provider="offset")
            spec = dict(
                stages=dict(observe=dict(adjust=adjust, internal=dict(requires=contract, provider="built-in")),
                            decide=dict(adjust=adjust, optional=dict(requires=contract, optional=True))),
                providers={"offset": dict(offer, warmup={"offset": 3}), "built-in": offer,
                           "unused": dict(offer, warmup={"offset": 999})},
            )
            target = dict(stage_composition=spec, stage_entrypoints={"offset": "ops:adjust", "unused": "unused:load"},
                          resident_mib={"cpu:0": 16}, work_mib={}, session_mib={})
            target["task_runner"] = {"entrypoint": "model:wrap"}
            # This device profile ships only the implementations it actually selects.
            target["files"] = ["model.py", "ops.py"]
            manifest = dict(abi=1, model="sensor", tasks=["measure"], files=["model.py", "ops.py", "unused.py"],
                            entrypoint="model:load", targets={"linux-host": target})
            path = package / "muxrt_model.json"
            command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"))
            path.write_text(json.dumps(manifest))
            catalog = json.loads(subprocess.check_output(command, env=env))
            (plan,) = catalog["plans"]
            self.assertNotIn("unused.py", plan["release"])
            request = dict(id="sensor", task="measure", input=4, plan=plan["id"])
            with serve(work, catalog, env) as sock:
                self.assertEqual(call(sock, request).get("ok"), 10)
                receipt = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
                self.assertEqual(receipt["plugin_warmups"], {"offset": {"ready": True, "offset": 3}})
                self.assertEqual(receipt["stage_bindings"], {
                    "observe": {"adjust": "offset", "internal": "built-in"}, "decide": {"adjust": "offset"}})
            sdk = ROOT / "target/release/examples/stream_input"
            result = subprocess.check_output([sdk, work / "catalog.json", plan["id"]],
                                             input=json.dumps(request) + "\n", text=True, env=env)
            self.assertEqual(json.loads(result)["ok"], 10)

            # The outer adapter cannot claim a readiness callback already owned by a stage.
            peer = work / "conflicting"
            shutil.copytree(package, peer)
            entry = peer / "model.py"
            original = entry.read_text()
            entry.write_text(original.replace(
                "def predict(task, value): return target(task, value)",
                "context['register_plugin_warmup']('offset', lambda cfg: {'ready': True})\n"
                "    def predict(task, value): return target(task, value)"))
            conflicting = json.loads(subprocess.check_output([*command[:3], peer, *command[3:]], env=env))
            bad, = (p["id"] for p in conflicting["plans"] if p["id"] != plan["id"])
            with serve(work, conflicting, env) as sock:
                self.assertEqual(call(sock, request).get("ok"), 10)
                def instance():
                    return call(sock, {"instances": True})["instances"][plan["id"]]
                pid = instance()["host_cpu"]["pid"]
                failed = call(sock, dict(request, plan=bad))
                self.assertIn("plugin warmup already registered: offset", failed["error"])
                self.assertEqual(call(sock, request).get("ok"), 10)
                self.assertEqual(instance()["host_cpu"]["pid"], pid)

            # Reject a bad selected export before calling the model factory.
            target["stage_entrypoints"]["offset"] = "ops:missing"
            path.write_text(json.dumps(manifest))
            invalid = json.loads(subprocess.check_output(command, env=env))
            with serve(work, invalid, env) as sock:
                failure = call(sock, dict(request, plan=invalid["plans"][0]["id"]))
                self.assertIn("stage provider offset", failure["error"])
                self.assertIn("ops:missing", failure["error"])

            # The catalog identifies the engine code that activates external plugins
            # alongside the package's own installed memory-profile dependencies.
            target["stage_entrypoints"]["offset"] = "ops:adjust"
            target["memory_profile"] = dict(cases=[dict(task="measure", inputs=[4])],
                                            python_modules=["model_support.storage", "runtime.activation"])
            path.write_text(json.dumps(manifest))
            profiled = json.loads(subprocess.check_output(command, env=env))["plans"][0]
            self.assertEqual(profiled["memory_profile"]["python_modules"],
                             ["model_support.storage", "runtime.activation", "runtime.release_modules", "runtime.extension", "runtime.plugin_contract"])

            for name, entry, reason in (("offset", "absent:load", "missing from target files"),
                                        ("offset", "unused:load", "missing from target files"),
                                        ("unknown", "ops:adjust", "declared stage provider IDs")):
                target["stage_entrypoints"] = {name: entry}
                path.write_text(json.dumps(manifest))
                failed = subprocess.run(command, capture_output=True, text=True, env=env)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(reason, failed.stderr)
