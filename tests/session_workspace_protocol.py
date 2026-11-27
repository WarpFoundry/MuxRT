"""Test package-supplied workspace estimates at cooperative worker boundaries."""

from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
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
