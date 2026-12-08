"""A rejected replacement cannot publish its runner, callbacks or load receipt."""

import sys
from pathlib import Path
import io
import json
import unittest
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import task_worker


class Reload(unittest.TestCase):
    def test_binding_receipt_belongs_to_the_activation(self):
        from runtime.activation import activate

        diagnostics = {"weights": "loaded", "stage_bindings": {"unused": {}},
                       "result_encoder": "unused:encode"}

        class Runner:
            load_report = diagnostics

            def bind_stages(self, selected):
                return selected

        encoder = "runtime.worker_frames:encode_frame"
        bindings = {"audio": {"encode": "local"}}
        for plan in ({}, {"stage_bindings": bindings}, {"result_encoder": encoder},
                     {"stage_bindings": {}, "result_encoder": encoder}):
            with self.subTest(plan=plan):
                _, reply = activate(plan, lambda _: Runner(), None, None)
                self.assertEqual(reply["ok"], {"weights": "loaded", **plan})
        self.assertEqual(diagnostics, {"weights": "loaded", "stage_bindings": {"unused": {}},
                                       "result_encoder": "unused:encode"})

    def test_rejected_replacement_preserves_previous_activation(self):
        class Runner:
            def __init__(self, name):
                self.name = name
                self.load_report = {"name": name}
                self.plugin_warmups = {"check": lambda config: name}

            def open(self, task, value):
                return value

            def step(self, state):
                return {"output": self.name}

            @property
            def next_work_mib(self):
                if self.name == "hook-failure":
                    raise ValueError("unavailable work estimate")

            def resident_pool_bytes(self):
                if self.name == "pool-failure":
                    raise ValueError("no pool receipt")
                if self.name == "invalid-receipt":
                    return {"host": float("nan")}
                return {"host": 1}

        for rejected in ("hook-failure", "pool-failure", "invalid-receipt", "encoder-failure"):
            with self.subTest(rejected=rejected):
                frames = [dict(op="load", plan={"name": name}) for name in ("old", rejected)]
                if rejected == "encoder-failure":
                    frames[1]["plan"]["result_encoder"] = "json:__all__"
                frames += [dict(op="warmup_plugin", plugin="check", config={}),
                           dict(op="open_tick", request=dict(id="1", task="query", input=0)),
                           dict(op="load", plan={"name": "new"}),
                           dict(op="open_tick", request=dict(id="2", task="query", input=0))]
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
                    task_worker.serve(lambda plan: Runner(plan["name"]), output=output)
                old, failed, warm, first, new, second = map(json.loads, output.getvalue().splitlines())
                self.assertEqual(old["ok"]["name"], "old")
                self.assertIn("error", failed)
                self.assertEqual(warm["ok"], "old")
                self.assertEqual(first["ok"]["output"], "old")
                self.assertEqual(new["ok"]["name"], "new")
                self.assertEqual(second["ok"]["output"], "new")

    def test_declared_readiness_hooks_are_bound_before_replacing_an_abi_runner(self):
        from runtime.activation import DeviceBackedModel

        class Runner:
            def __init__(self, callbacks):
                self.plugin_warmups = callbacks

        for backed in (False, True):
            with self.subTest(device_backed=backed):
                def load(plan):
                    def probe(cfg):
                        return {"runner": plan["name"], "width": cfg["width"]}

                    hooks = {"shape": probe, "legacy": probe}
                    if plan["name"] == "missing":
                        del hooks["shape"]
                    if plan["name"] == "invalid":
                        hooks["shape"] = 3
                    runner = Runner(hooks)
                    return DeviceBackedModel(runner, {}) if backed else runner

                frames = [dict(op="load", plan={"name": name, "plugin_warmups": {"shape": {}}})
                          for name in ("old", "missing", "invalid")]
                frames += [dict(op="warmup_plugin", plugin=name, config={"width": 4})
                           for name in ("shape", "legacy")]
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
                    task_worker.serve(load, output=output)
                old, missing, invalid, selected, legacy = map(json.loads, output.getvalue().splitlines())
                self.assertIn("ok", old)
                for failure in (missing, invalid):
                    self.assertIn("shape", failure.get("error", ""))
                self.assertEqual(selected["ok"], {"runner": "old", "width": 4})
                self.assertEqual(legacy["ok"], {"runner": "old", "width": 4})

    def test_runner_and_checkpoint_plugins_receive_independent_plan_data(self):
        from runtime.activation import activate

        selected = {"audio": {"forward": "site"}}
        plan = {"stage_bindings": selected, "context": 16}

        class Runner:
            def bind_stages(self, bindings):
                return bindings

            def fixed_warmup(self, config):
                return {"limit": config["context"]}

            def fixed_memory_receipt(self):
                return {"backed_bytes": 4096}

        def configure(config, runner):
            self.assertEqual(config, {"stage_bindings": {"audio": {"forward": "site"}}, "context": 16})
            config["stage_bindings"]["audio"].clear()
            config["context"] = 8
            return runner

        def checkpoint(config, runner):
            configure(config, runner)
            return None

        active, reply = activate(plan, lambda config: Runner(), configure, checkpoint)
        self.assertEqual(reply["ok"]["stage_bindings"], {"audio": {"forward": "site"}})
        self.assertEqual(active.fixed_ready(None)["boundary"], {"limit": 16})

    def test_checkpoint_estimator_is_bound_once_per_activation(self):
        from runtime.activation import activate

        bound = []

        class Codec:
            group = "checkpoint-test"
            protocol = 1

            def __init__(self, size):
                self.size = size

            @property
            def staging_bound(self):
                bound.append(self.size)
                return lambda ident, session: self.size

        for size in (4, 8):
            runner, _ = activate({}, lambda plan: object(), None, lambda plan, model: Codec(size))
            for ident in ("first", "second"):
                result = {"phase": "ready"}
                runner.report_session(ident, None, result)
                self.assertEqual(result["telemetry"]["checkpoint_staging_bytes"], size)
        self.assertEqual(bound, [4, 8])

    def test_startup_cases_keep_the_probe_bound_at_load(self):
        from runtime.activation import DeviceBackedModel

        class Runner:
            def __init__(self):
                self.plugin_warmups = {"graph": self.probe}

            def probe(self, config):
                self.plugin_warmups["graph"] = lambda cfg: {"source": "replacement"}
                return {"source": "selected", "width": config["width"]}

        frames = [dict(op="load", plan={"plugin_warmups": {"graph": {"width": 4}}})]
        frames += [dict(op="warmup_plugin", plugin="graph", config={"width": width})
                   for width in (4, 8)]
        for backed in (False, True):
            with self.subTest(device_backed=backed):
                runner = Runner()
                model = DeviceBackedModel(runner, {"backed_bytes": 4096}) if backed else runner
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
                    task_worker.serve(lambda plan: model, output=output)
                loaded, first, second = map(json.loads, output.getvalue().splitlines())
                self.assertIn("ok", loaded)
                self.assertEqual(first["ok"], {"source": "selected", "width": 4})
                self.assertEqual(second["ok"], {"source": "selected", "width": 8})

    def test_boundary_receipt_belongs_to_one_readiness_check(self):
        from runtime.activation import LoadedPackage

        class Runner:
            def __init__(self, boundary):
                self.boundary = boundary

            def fixed_warmup(self, plan):
                return self.boundary

        backing = {"backed_bytes": 4096}
        first_boundary = {"verified_rows": 4}
        frames = [frame for boundary in (first_boundary, None) for frame in
                  (dict(op="load", plan={"boundary": boundary}), dict(op="fixed_ready"))]
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
            task_worker.serve(lambda plan: LoadedPackage(Runner(plan["boundary"]), backing), output=output)
        _, first, _, second = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(first["ok"], {"backed_bytes": 4096, "boundary": first_boundary})
        self.assertEqual(second["ok"], {"backed_bytes": 4096})
        self.assertEqual(backing, {"backed_bytes": 4096})
