"""Check timing fields at the cooperative worker's JSON boundary."""

import io
import json
import os
import unittest
from unittest.mock import patch

from src.runtime import task_worker


class BatchBackend:
    def open(self, task, value):
        return value

    def step(self, state):
        return {"output": state, "phase": "forward", "telemetry": {"sample": 7}}

    def predict_batch(self, task, inputs):
        return [
            {"ok": value} if value else {"error": "invalid input"} for value in inputs
        ]

    def step_batch(self, states):
        return [
            {"ok": self.step(value)} if value else {"error": "invalid input"}
            for value in states
        ]


class WorkerTiming(unittest.TestCase):
    def test_optional_host_intervals_preserve_rows(self):
        jobs = [
            dict(id=str(i), task="test", input=value)
            for i, value in enumerate((1, 2, 0))
        ]
        commands = [{"op": "load", "plan": {}}, {"op": "batch", "requests": jobs}]
        commands += [{"op": "open", "request": job} for job in jobs]
        commands += [{"op": "tick_batch", "ids": [job["id"] for job in jobs]}]
        commands += [{"op": "open", "request": jobs[0]}, {"op": "tick", "id": "0"}]
        for enabled in ("0", "1"):
            with self.subTest(enabled=enabled):
                wire = io.StringIO("\n".join(map(json.dumps, commands)))
                out = io.StringIO()
                with (
                    patch.dict(os.environ, MUXRT_MEASURE_WORKER_STEPS=enabled),
                    patch("sys.stdin", wire),
                    patch.object(
                        task_worker,
                        "perf_counter_ns",
                        side_effect=[0, 2000, 5000, 9000, 10000, 16000],
                    ) as clock,
                ):
                    task_worker.serve(lambda plan: BatchBackend(), output=out)
                rows = [json.loads(line)["ok"] for line in out.getvalue().splitlines()]
                self.assertEqual(clock.call_count, 6 if enabled == "1" else 0)
                for index, micros in ((1, 2), (5, 4)):
                    for row in rows[index][:2]:
                        timing = row["ok"].get("telemetry", {})
                        self.assertEqual(
                            timing.get("worker_batch_us"),
                            micros if enabled == "1" else None,
                        )
                    self.assertEqual(
                        rows[index][2], {"id": "2", "error": "invalid input"}
                    )
                expected = {"sample": 7}
                if enabled == "1":
                    expected["worker_step_us"] = 6
                self.assertEqual(rows[-1]["telemetry"], expected)
