"""Check timing fields at the cooperative worker's JSON boundary."""

import sys
from pathlib import Path
import io
import json
import os
import unittest
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import task_worker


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
    def test_terminal_forward_preserves_errors_telemetry_and_open_sessions(self):
        def predict(task, value):
            return float("nan") if value == "invalid" else value

        predict.resident_pool_bytes = lambda: {"cpu:0": 16}
        predict.resident_demand = lambda: {"live": 1}

        def frame(op, value):
            return dict(op=op, request=dict(id="r", task="echo", input=value))

        commands = [dict(op="load", plan={}), frame("open", 7), frame("infer", 8),
                    dict(op="tick", id="r"), frame("infer", "invalid"), frame("infer", None),
                    frame("infer", 12), dict(op="unload")]
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO("".join(json.dumps(x) + "\n" for x in commands))), \
             patch.dict(os.environ, {"MUXRT_MEASURE_WORKER_STEPS": "1"}):
            task_worker.serve(lambda plan: task_worker.SingleForward(predict), output=out)
        loaded, _, duplicate, held, invalid, empty, retry, _ = map(json.loads, out.getvalue().splitlines())
        self.assertTrue(loaded["stateless_infer"])
        self.assertIn("duplicate session", duplicate["error"])
        self.assertEqual(held["ok"]["output"], 7)
        for error in (invalid, empty):
            self.assertEqual(error["error_kind"], "model_output_error")
        self.assertEqual(retry["ok"]["output"], 12)
        stats = retry["ok"]["telemetry"]
        self.assertGreaterEqual(stats.pop("worker_step_us"), 0)
        self.assertEqual(stats, {"live": 1, "resident_pool_bytes": {"cpu:0": 16}})

    def test_first_turn_distinguishes_open_from_step_failure_and_releases_only_its_state(self):
        closed = []
        class State:
            def __init__(self, value):
                self.value = value
            def close(self):
                closed.append(self.value)
        class Backend:
            def open(self, task, value):
                if value == "decline":
                    raise task_worker.PlanInputMismatch("route declined")
                if value == "busy":
                    raise task_worker.SessionBusy("slot in use", owner="held")
                return State(value)
            def step(self, state):
                if state.value == "tick-fail":
                    raise task_worker.PlanInputMismatch("after open")
                if state.value == "bad-wire":
                    return {"phase": "ready", "telemetry": {"invalid": float("nan")}}
                return {"output": state.value}

        def start(ident, value):
            return dict(op="open_tick", request=dict(id=ident, task="echo", input=value))

        frames = [dict(op="hello"), dict(op="load", plan={}),
                  dict(op="open", request=dict(id="held", task="echo", input="peer")),
                  start("held", "duplicate"), start("r", "decline"), start("r", "busy"),
                  start("r", "tick-fail"), start("r", "bad-wire"), start("r", "healthy"),
                  dict(op="tick", id="held")]
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
            task_worker.serve(lambda plan: Backend(), output=out)
        hello, _, _, duplicate, declined, busy, tick_error, wire_error, healthy, peer = map(
            json.loads, out.getvalue().splitlines())
        self.assertTrue(hello["ok"]["open_tick"])
        self.assertIn("duplicate session", duplicate["error"])
        self.assertEqual(declined["error_kind"], "plan_input_mismatch")
        self.assertEqual((busy["error_kind"], busy["owner"]), ("session_busy", "held"))
        self.assertEqual(tick_error, {"error": "after open"})
        self.assertEqual(wire_error["error_kind"], "model_output_error")
        self.assertEqual([healthy["ok"]["output"], peer["ok"]["output"]], ["healthy", "peer"])
        self.assertEqual(closed, ["tick-fail", "bad-wire", "healthy", "peer"])

    def test_load_report_cannot_override_the_bound_runner(self):
        backend = BatchBackend()
        backend.load_report = {"stateless_infer": True}
        job = dict(id="r", task="echo", input=9)
        commands = [dict(op="load", plan={}), dict(op="infer", request=job),
                    dict(op="open", request=job), dict(op="tick", id="r")]
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, commands)))):
            task_worker.serve(lambda plan: backend, output=out)
        loaded, rejected, _, completed = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(loaded, {"ok": {"stateless_infer": True}})
        self.assertIn("requires open and tick", rejected["error"])
        self.assertEqual(completed["ok"]["output"], 9)

    def test_combined_turn_accounts_for_setup_and_execution_separately(self):
        class State:
            def append(self, chunk):
                self.value = chunk["data"]

        class Runner:
            def open(self, task, value):
                return State()

            def step(self, state):
                if hasattr(state, "value"):
                    return {"phase": "finish", "output": state.value}
                return {"phase": "wait", "input_boundary": {"kind": "audio"}}

        frames = [dict(op="load", plan={}),
                  dict(op="open_tick", request=dict(id="r", task="record", input={})),
                  dict(op="input_tick", id="r", chunk=dict(sequence=0, end=True, data=9))]
        for enabled in ("0", "1"):
            wire, out = io.StringIO("\n".join(map(json.dumps, frames))), io.StringIO()
            with patch("sys.stdin", wire), patch.dict(os.environ, MUXRT_MEASURE_WORKER_STEPS=enabled), \
                 patch.object(task_worker, "perf_counter_ns", side_effect=[0, 2000, 5000, 9000, 16000, 27000]) as clock:
                task_worker.serve(lambda plan: Runner(), output=out)
            _, opened, appended = [json.loads(line)["ok"] for line in out.getvalue().splitlines()]
            self.assertEqual(appended["output"], 9)
            self.assertEqual(clock.call_count, 6 if enabled == "1" else 0)
            self.assertEqual(opened.get("telemetry"), {"worker_step_us": 3, "worker_open_us": 2} if enabled == "1" else None)
            self.assertEqual(appended.get("telemetry"), {"worker_step_us": 11, "worker_append_us": 7} if enabled == "1" else None)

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
