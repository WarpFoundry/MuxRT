"""Check request-local output errors on the worker's actual UTF-8 stream."""

import sys
from pathlib import Path
import io
import json
import unittest
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import task_worker


class TextResults(unittest.TestCase):
    def test_utf8_batch_error_releases_only_its_session(self):
        released = []

        class State:
            def __init__(self, value):
                self.value = value

            def close(self):
                released.append(self.value)

        class Model:
            def open(self, task, value):
                return State(value)

            def step_batch(self, states):
                return [{"ok": {"partial": s.value}} for s in states]

            def step(self, state):
                if state.value == "exception":
                    raise ValueError("diagnostic " + chr(0xD800))
                return {"output": state.value}

        invalid = chr(0xD800)
        valid = "语音 🎵"
        def open_request(ident, value, op="open"):
            return dict(op=op, request=dict(id=ident, task="stream", input=value))

        frames = [dict(op="load", plan={}), open_request("bad", invalid), open_request("peer", valid),
                  dict(op="tick_batch", ids=["peer", "bad"]), open_request("bad", "exception", "open_tick"),
                  dict(op="tick", id="peer"), open_request("bad", valid, "open_tick")]
        raw = io.BytesIO()
        output = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
        with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, frames)))):
            task_worker.serve(lambda plan: Model(), output=output)
        _, _, _, batch, diagnostic, peer, reused = map(json.loads, raw.getvalue().splitlines())
        good, bad = batch["ok"]
        self.assertEqual((good["id"], good["ok"]["partial"]), ("peer", valid))
        self.assertEqual((bad["id"], bad["error_kind"]), ("bad", "model_output_error"))
        self.assertIn("diagnostic", diagnostic["error"])
        self.assertEqual([peer["ok"]["output"], reused["ok"]["output"]], [valid, valid])
        self.assertEqual(released, [invalid, "exception", valid, valid])
