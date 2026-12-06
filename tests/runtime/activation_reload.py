"""A rejected replacement cannot publish its runner, callbacks or load receipt."""

import io
import json
import unittest
from unittest.mock import patch

from src.runtime import task_worker


class Reload(unittest.TestCase):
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

        for rejected in ("hook-failure", "pool-failure", "invalid-receipt"):
            with self.subTest(rejected=rejected):
                frames = [dict(op="load", plan={"name": name}) for name in ("old", rejected)]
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
