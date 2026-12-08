"""Test package-supplied workspace estimates at cooperative worker boundaries."""

import json
import os
import sys
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.task_worker import serve


class Model:
    def __init__(self):
        self.estimated = []

    def open(self, task, data):
        return data

    def next_work_mib(self, state):
        self.estimated.append(state)
        if state == "failure":
            raise ValueError("shape estimate unavailable")
        return {"cpu:0": {"invalid": True, "large": 3}.get(state, 1)}

    def step(self, state):
        row = {"phase": "ready"}
        if state == "explicit":
            row["telemetry"] = {"next_work_mib": {"cpu:0": 2}}
        elif state == "input":
            row["input_boundary"] = {"update": 0}
        elif state == "done":
            row["output"] = 0
        return row

    def step_batch(self, states):
        return [{"ok": self.step(state)} for state in states]


class WorkspaceProtocolTest(unittest.TestCase):
    def test_pool_receipt_accepts_null_progress_telemetry_for_single_and_batch(self):
        class PoolModel(Model):
            def resident_pool_bytes(self):
                return {"gpu": {"quota": 4096, "allocated": 512}}

            def step(self, state):
                return {"phase": "complete", "output": state, "telemetry": None}

        model = PoolModel()
        frames = [{"op": "load", "plan": {}}]
        for name in ["single", "one", "two"]:
            op = "open_tick" if name == "single" else "open"
            frames.append({"op": op, "request": {"id": name, "task": "run", "input": name}})
        frames.extend([{"op": "tick_batch", "ids": ["one", "two"]}, {"op": "unload"}])
        output = StringIO()
        with patch.dict(os.environ, MUXRT_MEASURE_WORKER_STEPS="0"), patch.object(
            sys, "stdin", StringIO("\n".join(map(json.dumps, frames)))
        ):
            serve(lambda plan: model, output=output)
        _, single, _, _, batch, _ = map(json.loads, output.getvalue().splitlines())
        expected = {"resident_pool_bytes": model.resident_pool_bytes()}
        self.assertEqual(single["ok"]["telemetry"], expected)
        self.assertEqual(batch["batch_report"], expected)
        self.assertEqual([(row["id"], row["ok"]["output"], row["ok"]["telemetry"])
                          for row in batch["ok"]], [(name, name, expected) for name in ("one", "two")])

    def test_batch_estimates_observe_released_siblings_in_either_position(self):
        class Runner:
            def __init__(self):
                self.held = set()

            def open(self, task, name):
                self.held.add(name)
                class State:
                    def close(state):
                        self.held.remove(name)
                return State()

            def next_work_mib(self, state):
                return {"gpu": len(self.held)}

            def step_batch(self, states):
                return self.rows

        wait = {"ok": {"phase": "compute"}}
        for terminal in ({"ok": {"output": 1}}, {"error": "rejected"}):
            for rows in ([wait, terminal], [terminal, wait]):
                runner = Runner()
                runner.rows = json.loads(json.dumps(rows))
                frames = [{"op": "load", "plan": {}}]
                frames.extend({"op": "open", "request": {"id": name, "input": name, "task": "run"}}
                              for name in ("a", "b"))
                frames.append({"op": "tick_batch", "ids": ["a", "b"]})
                output = StringIO()
                with patch.object(sys, "stdin", StringIO("\n".join(map(json.dumps, frames)))):
                    serve(lambda plan: runner, output=output)
                batch = json.loads(output.getvalue().splitlines()[-1])["ok"]
                self.assertEqual(batch[rows.index(wait)]["ok"]["telemetry"]["next_work_mib"], {"gpu": 1})

    def test_row_estimates_after_batch(self):
        model = Model()
        states = ["small", "large", "explicit", "invalid", "failure", "input", "done"]
        requests = [{"op": "load", "plan": {}}]
        requests.extend(
            {"op": "open", "request": {"id": s, "task": "run", "input": s}}
            for s in states
        )
        requests.append({"op": "tick_batch", "ids": states})
        requests.extend([{"op": "tick", "id": "large"}, {"op": "unload"}])
        wire = StringIO("".join(json.dumps(r) + "\n" for r in requests))
        output = StringIO()
        with patch.object(sys, "stdin", wire):
            serve(lambda plan: model, output=output)
        replies = [json.loads(s)["ok"] for s in output.getvalue().splitlines()]
        batch = replies[-3]
        self.assertEqual(
            [r["ok"].get("telemetry", {}).get("next_work_mib") for r in batch],
            [{"cpu:0": 1}, {"cpu:0": 3}, {"cpu:0": 2}, None, None, None, None],
        )
        self.assertEqual(replies[-2]["telemetry"]["next_work_mib"], {"cpu:0": 3})
        self.assertEqual(
            model.estimated, ["small", "large", "invalid", "failure", "large"]
        )


if __name__ == "__main__":
    unittest.main()
