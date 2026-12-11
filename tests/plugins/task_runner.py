"""Exercise package-selected runners through catalog resolution and the shared service."""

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


class TaskRunner(unittest.TestCase):
    def test_raw_worker_and_catalog_reject_the_same_adapter_before_import(self):
        from runtime.planning.plugins import configure_plugins

        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "model.py"
            marker = root / "imported"
            entry.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
            for declaration in (
                dict(source="unknown", entrypoint="adapter:attach"),
                dict(entrypoint="adapter:not-a-symbol"),
                dict(entrypoint="adapter:attach", options=[]),
            ):
                with self.subTest(declaration=declaration):
                    with self.assertRaises(ValueError) as rejected:
                        configure_plugins({"options": {}}, {"task_runner": declaration}, {"adapter.py": {}})
                    options = dict(entry=str(entry), revision="test", task_runner=declaration)
                    load = dict(op="load", plan=dict(compute=["cpu:0"], options=options))
                    wire = subprocess.check_output(
                        [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                        input=json.dumps(load) + "\n", text=True)
                    self.assertIn(str(rejected.exception), json.loads(wire)["error"])
                    self.assertFalse(marker.exists())

    def test_release_plugins_share_types_with_the_factory_across_loads(self):
        with TemporaryDirectory() as directory:
            commands = []
            for revision, explicit_entry in enumerate((False, True, True)):
                # Releases from different origins may use the same directory name.
                root = Path(directory) / str(revision) / "release"
                root.mkdir(parents=True)
                (root / "state.py").write_text(f"class State: revision = {revision}\n")
                (root / "model.py").write_text(
                    "from .state import State\ndef load_model(context): return State()\n"
                )
                (root / "adapter.py").write_text(
                    "from .state import State\n"
                    "def attach(model, context, options):\n"
                    "    assert isinstance(model, State), 'different release module identities'\n"
                    "    return lambda task, data: model.revision\n"
                )
                options = dict(entry=str(root / "model.py"), revision=str(revision),
                               task_runner=dict(entrypoint="adapter:attach"))
                if explicit_entry:
                    options.update(package_module="model", package_factory="load_model")
                commands.extend((dict(op="load", plan=dict(compute=["cpu:0"], options=options)),
                                 dict(op="infer", request=dict(id="one", task="score", input={}))))
            commands.append(dict(op="unload"))
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(row) + "\n" for row in commands), text=True,
            )
            replies = list(map(json.loads, wire.splitlines()))
            for i in range(3):
                self.assertIn("ok", replies[2 * i])
                self.assertEqual(replies[2 * i + 1]["ok"]["output"], i)

    def test_installed_adapters_use_the_declared_source_before_model_construction(self):
        with TemporaryDirectory() as directory:
            release, site = (Path(directory) / name for name in ("release", "site"))
            release.mkdir()
            site.mkdir()
            marker = release / "constructed"
            entry = release / "model.py"
            entry.write_text(
                "from pathlib import Path\ndef load_model(context):\n"
                f"    Path({str(marker)!r}).touch()\n"
                "    return lambda task, value: value\n"
            )
            (site / "processor.py").write_text(
                "def wrap(model, context, options): return lambda task, value: model(task, value) + 2\n"
            )
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [release, site, ROOT / "src/platform/python", ROOT / "src"])))
            for role in ("task_runner", "speculative_decoding"):
                with self.subTest(role=role):
                    shadow = release / "processor.py"
                    shadow.unlink(missing_ok=True)
                    options = dict(entry=str(entry), revision="test")
                    options[role] = dict(source="installed", entrypoint="processor:wrap")
                    load = dict(op="load", plan=dict(compute=["cpu:0"], options=options))
                    def run(*frames):
                        wire = subprocess.check_output([sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                            input="".join(json.dumps(row) + "\n" for row in frames), text=True, env=env)
                        return list(map(json.loads, wire.splitlines()))
                    _, result = run(load, dict(op="infer", request=dict(id="one", task="score", input=3)))
                    self.assertEqual(result["ok"]["output"], 5)
                    marker.unlink()
                    shadow.write_text("def wrap(model, context, options): return model\n")
                    rejected, = run(load)
                    self.assertIn("shadowed by release module processor", rejected.get("error", ""))
                    self.assertFalse(marker.exists())

    def test_load_preserves_the_runner_that_owns_open_sessions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "model.py"
            activations = root / "loads"
            entry.write_text(
                "def load_model(context):\n"
                "    revision = context['revision']\n"
                f"    with open({str(activations)!r}, 'a') as stream: stream.write(revision + '\\n')\n"
                "    return lambda task, value: [revision, value]\n"
            )

            def load(revision):
                return dict(op="load", plan=dict(compute=["cpu:0"], options=dict(
                    entry=str(entry), revision=revision)))

            def session(ident):
                return dict(op="open", request=dict(task="score", id=ident, input=5))

            commands = [load("first"), session("a"), session("b"), load("next"),
                        dict(op="tick", id="a"), load("next"), dict(op="cancel", id="b"),
                        load("next"), session("a"), dict(op="tick", id="a"), dict(op="unload")]
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(row) + "\n" for row in commands), text=True)
            replies = list(map(json.loads, wire.splitlines()))
            for index in (3, 5):
                self.assertIn("open sessions", replies[index].get("error", ""))
            self.assertEqual(replies[4]["ok"]["output"], ["first", 5])
            self.assertEqual(replies[9]["ok"]["output"], ["next", 5])
            self.assertEqual(activations.read_text().splitlines(), ["first", "next"])

    def test_package_configuration_cannot_redirect_an_adapter_or_drop_a_batch_requirement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "model.py"
            entry.write_text(
                "def load_model(context):\n"
                "    plan = context['plan']\n"
                "    plan['options']['task_runner']['entrypoint'] = 'ops:alternate'\n"
                "    if 'step_batch' in plan: plan['step_batch'].clear()\n"
                "    return lambda task, value: value\n"
            )
            (root / "ops.py").write_text(
                "def selected(model, context, options): return lambda task, value: model(task, value) + 1\n"
                "def alternate(model, context, options): return lambda task, value: model(task, value) + 99\n"
            )
            plan = dict(compute=["cpu:0"], options=dict(entry=str(entry), revision="test",
                        task_runner=dict(entrypoint="ops:selected")))
            frames = [dict(op="load", plan=plan), dict(op="infer", request=dict(id="one", task="score", input=5)),
                      dict(op="load", plan=dict(plan, step_batch={"score": 2})), dict(op="unload")]
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(r) + "\n" for r in frames), text=True,
            )
            ready, result, invalid, _ = map(json.loads, wire.splitlines())
            self.assertIn("ok", ready)
            with self.subTest("adapter"):
                self.assertEqual(result["ok"]["output"], 6)
            with self.subTest("activation"):
                self.assertIn("does not implement step_batch", invalid.get("error", ""))

    def test_invalid_outer_export_fails_before_model_allocation_or_adapter_attachment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.py"
            marker = root / "constructed"
            model.write_text(
                "from pathlib import Path\n"
                "def load_model(context):\n"
                f"    Path({str(marker)!r}).touch()\n"
                "    return 1\n"
            )
            (root / "ops.py").write_text("def attach(model, context, options): return model\nbad = 1\n")
            options = dict(entry=str(model), revision="local", task_runner=dict(entrypoint="ops:attach"),
                           speculative_decoding=dict(entrypoint="ops:bad"))
            plan = dict(compute=["cpu:0"], options=options)
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input=json.dumps(dict(op="load", plan=plan)) + "\n", text=True)
            self.assertIn("speculative_decoding requires callable ops:bad", json.loads(wire)["error"])
            self.assertFalse(marker.exists())

    def test_provider_receipt_is_owned_by_its_activation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            context = root / "device.py"
            context.write_text("def load_context(plan): return {'fixed_memory': {'backed_bytes': 64}}\n")
            entry = root / "model.py"
            entry.write_text("""
def load_model(ctx):
    ctx["plan"]["_fixed_device_receipt"] = {"backed_bytes": 800}
    if "provider" in ctx:
        ctx["provider"]["fixed_memory"]["backed_bytes"] = 1200
    return lambda task, value: value
""")
            options = dict(entry=str(entry), revision="test")
            with_provider = dict(compute=["test:0"], options=dict(options, package_context=str(context)))
            plain = dict(compute=["test:0"], options=options)
            frames = [dict(op="load", plan=with_provider), dict(op="fixed_ready"),
                      dict(op="load", plan=plain), dict(op="fixed_ready"), dict(op="unload")]
            output = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(r) + "\n" for r in frames), text=True,
            )
            first, ready, next_load, missing, _ = map(json.loads, output.splitlines())
            self.assertIn("ok", first)
            self.assertEqual(ready["ok"], {"backed_bytes": 64})
            self.assertIn("ok", next_load)
            self.assertIn("does not confirm a fixed device allocation", missing["error"])

    def test_device_factory_and_binder_have_independent_stage_configuration(self):
        with TemporaryDirectory() as directory:
            device = Path(directory) / "device.py"
            device.write_text("""
def load_context(plan):
    return {"projection": plan["stage_bindings"]["score"].pop("projection")}
""")
            entry = Path(directory) / "model.py"
            entry.write_text("""
def load_model(context):
    # Consume our private configuration while preparing the model.
    local = context["plan"]["stage_bindings"]["score"].pop("projection")
    assert context["provider"]["projection"] == local
    def predict(task, value):
        return [local, value]
    def bind(selected):
        assert selected["score"]["projection"] == local
        return selected
    predict.bind_stages = bind
    return predict
""")
            bindings = {"score": {"projection": "dense"}}
            plan = dict(compute=["cpu:0"], options=dict(entry=str(entry), revision="local", package_context=str(device)),
                        stage_bindings=bindings)
            frames = [dict(op="load", plan=plan), dict(op="infer", request=dict(id="r", task="score", input=7))]
            output = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(frame) + "\n" for frame in frames), text=True)
            ready, result = map(json.loads, output.splitlines())
            self.assertEqual(ready.get("ok"), {"stage_bindings": bindings}, ready)
            self.assertEqual(result["ok"]["output"], ["dense", 7])

    def test_package_cannot_change_the_selected_provider_during_activation(self):
        with TemporaryDirectory() as directory:
            entry = Path(directory) / "model.py"
            entry.write_text("""
def load_model(context):
    def predict(task, value):
        return value
    def bind(selected):
        selected["score"]["projection"] = "different"
        return selected
    predict.bind_stages = bind
    return predict
""")
            plan = dict(compute=["cpu:0"], options=dict(entry=str(entry), revision="local"),
                        stage_bindings={"score": {"projection": "dense"}})
            commands = [dict(op="load", plan=plan), dict(op="unload")]
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(row) + "\n" for row in commands), text=True,
            )
            self.assertIn("did not bind the selected stage providers", json.loads(wire.splitlines()[0]).get("error", ""))

    def test_selected_stage_installs_hooks_on_the_final_runner_before_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "model.py"
            entry.write_text("def load_model(context): return 3\n")
            (root / "decoder.py").write_text(
                "def attach(weight, context, options):\n"
                "    def predict(task, value): return weight * value\n"
                "    def bind(selected):\n"
                "        assert not hasattr(predict, 'predict_batch'), 'bound twice'\n"
                "        predict.predict_batch = lambda task, xs: [{'ok': predict(task, x)} for x in xs]\n"
                "        predict.plugin_warmups = {'speculative_decoding': lambda cfg: {'ready': predict('score', 2) == 6}}\n"
                "        predict.load_report = {'weight': weight}\n"
                "        return selected\n"
                "    predict.bind_stages = bind\n"
                "    return predict\n"
            )
            selected = {"score": {"projection": "dense"}}
            plan = dict(
                compute=["cpu:0"],
                options=dict(entry=str(entry), revision="local",
                             speculative_decoding=dict(entrypoint="decoder:attach")),
                stage_bindings=selected, plugin_warmups={"speculative_decoding": {}},
                batch={"score": 2},
            )
            rows = [dict(id=str(x), task="score", input=x) for x in (2, 5)]
            commands = [
                dict(op="load", plan=plan),
                dict(op="warmup_plugin", plugin="speculative_decoding", config={}),
                dict(op="batch", requests=rows),
                dict(op="unload"),
            ]
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(row) + "\n" for row in commands), text=True,
            )
            loaded, warmed, batch, _ = map(json.loads, wire.splitlines())
            self.assertEqual(loaded.get("ok"), {"stage_bindings": selected, "weight": 3}, loaded)
            self.assertEqual(warmed.get("ok"), {"ready": True}, warmed)
            self.assertEqual([row["ok"]["output"] for row in batch["ok"]], [6, 15])

    def test_prompt_lookup_uses_the_verifier_selected_at_load(self):
        with TemporaryDirectory() as directory:
            entry = Path(directory) / "target.py"
            entry.write_text("""
class Verifier:
    def __init__(self, token):
        self.token = token

    def verify(self, pending, proposals):
        return [self.token] * (len(proposals) + 1)

class Target:
    def open_lookup_verifier(self):
        return Verifier(1)

    def bind_stages(self, selected):
        self.open_lookup_verifier = lambda: Verifier(7)
        return selected

def load_model(context):
    return Target()
""")
            selected = {"decode": {"verify": "seven"}}
            plan = dict(compute=["cpu:0"], stage_bindings=selected,
                        plugin_warmups={"speculative_decoding": {}},
                        options=dict(entry=str(entry), revision="test", speculative_decoding=dict(
                            source="installed", entrypoint="plugins.llm.decoding.prompt_lookup:bind")))
            job = dict(id="sample", task="spec-generate", input={"input_ids": [2], "max_new_tokens": 1})
            commands = [dict(op="load", plan=plan), dict(op="open", request=job),
                        dict(op="tick", id=job["id"]), dict(op="unload")]
            wire = subprocess.check_output(
                [sys.executable, ROOT / "src/platform/python/runtime/package_worker.py"],
                input="".join(json.dumps(row) + "\n" for row in commands), text=True,
            )
            loaded, opened, tick, _ = map(json.loads, wire.splitlines())
            self.assertEqual(loaded.get("ok", {}).get("stage_bindings"), selected, loaded)
            self.assertIn("ok", opened, opened)
            self.assertEqual(tick["ok"]["output"]["token_ids"], [7])

    def test_package_runner_precedes_optional_decoder_and_uses_release_files(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "package"
            package.mkdir()
            (package / "model.py").write_text(
                "class Model:\n"
                "    weights = (2, 3)\n"
                "    def bind_stages(self, selection):\n"
                "        assert selection == {'encode': {'projection': 'alternate'}}\n"
                "        assert self.weights == (2, 3), 'target bound twice'\n"
                "        self.weights = (4, 3)\n"
                "        return selection\n"
                "def load(context): return Model()\n"
            )
            (package / "math_ops.py").write_text(
                "def dot(x, y): return sum(a*b for a,b in zip(x,y))\n"
            )
            (package / "project.py").write_text(
                "from .math_ops import dot\n"
                "def bind(model, ctx, opts):\n"
                "    weights, bias = model.weights, opts['bias']\n"
                "    return lambda task, values: dot(weights, values) + bias\n"
                "bind.requires_bound_target = True\n"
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
                str(ROOT / "src/products/muxrt/tools/catalog.py"),
                str(package),
                "--device",
                "cpu:0",
                "--disable-device-plugin",
                "cuda",
                "--disable-device-plugin",
                "intel-npu",
            ]
            env = dict(os.environ, MUXRT_CACHE=str(work / "cache"))
            contract = dict(name="projection", version=1)
            for staged, wrapped in ((False, False), (False, True), (True, False), (True, True)):
                if staged:
                    target["stage_composition"] = dict(
                        stages={"encode": {"projection": dict(provider="alternate", requires=contract)}},
                        providers={"alternate": dict(offers=contract, devices=["cpu"])},
                    )
                target.pop("speculative_decoding", None)
                target.pop("plugin_warmups", None)
                expected = (28 if staged else 22) * (2 if wrapped else 1)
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
                        response.get("ok"), expected, response
                    )
                # Exercise the same loaded package through the standalone Rust executor.
                sdk = binaries.example("stream_input")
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
                self.assertEqual(receipt["ok"], expected)
                self.assertGreater(
                    receipt["trace"][-1]["resources"]["worker_step_us"], 0
                )
            target["task_runner"]["entrypoint"] = "missing:bind"
            path.write_text(json.dumps(manifest))
            failed = subprocess.run(catalog, capture_output=True, text=True, env=env)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("missing from target files", failed.stderr)
