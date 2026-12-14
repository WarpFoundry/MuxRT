"""Exercise arbitrary model-owned states and explicit cleanup over the worker protocol."""

import io
import json
import sys
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.task_worker import serve


class Payload:
    pass


class Quote(dict):
    close = 23.5  # A price supplied by the model.


class Owned(dict):
    def close(self):
        self["closed"].append(self["id"])


class Model:
    group = "test"
    protocol = "test"

    def __init__(self):
        self.live = weakref.WeakValueDictionary()
        self.closed = []

    def open(self, task, data):
        key = data["id"]
        value = Payload()
        self.live[key] = value
        state = {"id": key, "payload": value, "closed": self.closed}
        if data.get("quote"):
            return Quote(state)
        return Owned(state) if data.get("close") else state

    def step(self, state):
        return {"phase": "done", "output": state["id"]}

    def step_batch(self, states):
        return [{"ok": self.step(states[0])}, {"error": "bad row"}]

    def restore(self, ident, directory, bound):
        return "task", self.open("task", {"id": ident}), 0, None, {}

    def resident_pool_bytes(self):
        return {"cpu:0": {"quota": 128, "allocated": len(self.live)}}

    def predict_batch(self, task, inputs):
        return [{"error": "bad input"} for _ in inputs]


class StateTest(unittest.TestCase):
    def test_batch_budget_is_shared_and_honors_cutoff(self):
        model = Model()
        calls = []

        def limited(states, ms):
            calls.append(([s["id"] for s in states], ms))
            return model.step_batch(states)

        model.step_batch_with_budget = limited
        frames = [dict(op="hello"), dict(op="load", plan={})]
        for fields in [{}, {"budget_ms": 3}, {"budget_ms": 3, "deadline_monotonic_ns": 0}]:
            for ident in ["a", "b"]:
                frames.append(dict(op="open", request=dict(id=ident, task="t", input=dict(id=ident))))
            frames.append(dict(op="tick_batch", ids=["a", "b"], **fields))
        out = io.StringIO()
        with patch.object(sys, "stdin", (json.dumps(cmd) for cmd in frames)):
            serve(lambda plan: model, output=out)
        self.assertTrue(json.loads(out.getvalue().splitlines()[0])["ok"]["batch_budget"])
        self.assertEqual(calls, [(["a", "b"], 3), (["a", "b"], 0)])


    def test_unencodable_batch_rows_release_only_their_state(self):
        class OutputModel(Model):
            def step_batch(self, states):
                return [{"ok": {"phase": "wait", "input_boundary": {"update": value}}}
                        for value in (float("nan"), [1, 2])]

            def predict_batch(self, task, inputs):
                return [{"ok": value} for value in (float("inf"), None, Payload(), [0, False])]

        model = OutputModel()

        def commands():
            yield dict(op="load", plan={})
            yield dict(op="batch", requests=[dict(id=str(i), task="t", input=i) for i in range(4)])
            for ident in ("bad", "held"):
                yield dict(op="open", request=dict(id=ident, task="t", input=dict(id=ident, close=True)))
            yield dict(op="tick_batch", ids=["bad", "held"])
            self.assertEqual(set(model.live), {"held"})
            self.assertEqual(model.closed, ["bad"])
            yield dict(op="tick", id="held")
            yield dict(op="cancel", id="held")

        out = io.StringIO()
        with patch.object(sys, "stdin", (json.dumps(cmd) for cmd in commands())):
            serve(lambda plan: model, output=out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        terminal = replies[1]["ok"]
        self.assertEqual([r.get("error_kind") for r in terminal], ["model_output_error"] * 3 + [None])
        self.assertEqual(terminal[-1]["ok"]["output"], [0, False])
        batch = replies[4]
        self.assertEqual(batch["ok"][0]["error_kind"], "model_output_error")
        self.assertEqual(batch["ok"][1]["ok"]["input_boundary"]["update"], [1, 2])
        self.assertEqual(batch["batch_report"]["resident_pool_bytes"]["cpu:0"]["allocated"], 1)
        self.assertEqual(replies[5]["ok"]["phase"], "input_wait")
        self.assertEqual(model.closed, ["bad", "held"])

    def test_malformed_rows_only_fail_their_own_requests(self):
        model = Model()
        model.predict_batch = lambda task, inputs: [None, {"unexpected": 1}, {"ok": 42}]
        model.step_batch = lambda states: [{"ok": 1}, None, {"ok": {"output": 42}}]
        jobs = [{"id": i, "task": "t", "input": {"id": i, "close": True}}
                for i in ("a", "b", "c")]
        requests = [{"op": "load", "plan": {}}, {"op": "batch", "requests": jobs},
                    *[{"op": "open", "request": job} for job in jobs],
                    {"op": "tick_batch", "ids": ["a", "b", "c"]}]
        out = io.StringIO()
        with patch.object(sys, "stdin", map(json.dumps, requests)):
            serve(lambda plan: model, output=out)
        replies = list(map(json.loads, out.getvalue().splitlines()))
        for reply in (replies[1], replies[-1]):
            rows = reply["ok"]
            self.assertEqual([r["id"] for r in rows], ["a", "b", "c"])
            self.assertEqual([r.get("error_kind") for r in rows], ["model_output_error"] * 2 + [None])
            self.assertEqual(rows[-1]["ok"]["output"], 42)
        self.assertEqual(model.closed, ["a", "b", "c"])

    def test_release_on_all_paths(self):
        model = Model()

        def commands():
            def cmd(op, **args):
                return json.dumps(dict(op=op, **args)) + "\n"

            yield cmd("load", plan={})
            for key in ("plain", "owned"):
                yield cmd(
                    "open",
                    request={
                        "task": "t",
                        "id": key,
                        "input": {"id": key, "close": key == "owned"},
                    },
                )
            yield cmd(
                "batch", requests=[{"id": "other", "task": "test", "input": None}]
            )
            yield cmd("tick_batch", ids=["plain", "owned"])
            self.assertFalse(model.live)
            self.assertEqual(model.closed, ["owned"])
            yield cmd("restore", id="restored", directory="unused")
            self.assertIn("restored", model.live)
            yield cmd("cancel", id="restored")
            self.assertFalse(model.live)
            yield cmd("cancel", id="restored")
            yield cmd(
                "open", request={"task": "t", "id": "dict", "input": {"id": "dict"}}
            )
            yield cmd("tick", id="dict")
            self.assertFalse(model.live)
            yield cmd(
                "open",
                request={"task": "t", "id": "q", "input": {"id": "q", "quote": True}},
            )
            yield cmd("tick", id="q")
            self.assertFalse(model.live)
            yield cmd("unload")

        out = io.StringIO()
        with patch.object(sys, "stdin", commands()):
            serve(
                lambda plan: model,
                output=out,
                checkpoint_factory=lambda plan, model: model,
            )
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertTrue(all("ok" in row for row in replies), replies)
        batch_reports = [
            r["batch_report"]["resident_pool_bytes"]["cpu:0"]["allocated"]
            for r in replies
            if "batch_report" in r
        ]
        self.assertEqual(batch_reports, [2, 0])
        self.assertEqual(replies[-4]["ok"]["output"], "dict")
        self.assertEqual(replies[-2]["ok"]["output"], "q")


if __name__ == "__main__":
    unittest.main()
