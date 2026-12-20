"""Offline checks for prompt calibration with unchanged decode dispatch."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .graph_tuning import binding_symbol, check_gate_logits, replay_length


class PromptCheck(unittest.TestCase):
    def test_gate_without_decode_change(self):
        def reply(*args, env, **kwargs):
            op = dict(rows=32, projection_kernel="gated_projection", candidate=int(env["MUXRT_GRAPH_TUNING"] == "reuse"))
            scores = [dict(position=i, logits=[0., 1.]) for i in range(36)]
            return json.dumps(dict(ok=dict(token_ids=[1]*5), trace=[dict(resources=dict(operators=[op, *scores]))]))
        with patch("subprocess.check_output", side_effect=reply) as run:
            checks = check_gate_logits(Path("host"), Path("folder"), Path("cache"), list(range(32)), split=False)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(checks[0]["positions"], 36)

    def test_trace_must_exercise_changed_tail(self):
        op = dict(rows=8, input_columns=1024, columns=1024, packed=True,
                  projection_kernel="narrow_prompt", candidate=1, tiles=32)
        scores = [dict(position=i, logits=[0., 1.]) for i in range(76)]
        row = dict(ok=dict(token_ids=[1]*5), trace=[dict(resources=dict(operators=[op, *scores]))])
        with patch("subprocess.check_output", return_value=json.dumps(row)):
            for depth in (32, 24):
                required = {(8, 1024, 1024, f"narrow_prompt<{depth}>")}
                def replay():
                    return check_gate_logits(Path("host"), Path("folder"), Path("cache"),
                                             list(range(72)), split=False, required=required)
                if depth == 32:
                    self.assertEqual(replay()[0]["positions"], 76)
                else:
                    with self.assertRaisesRegex(ValueError, "missing calibrated"):
                        replay()

    def test_qualified_prompt_and_tail(self):
        graph = dict(prefix=dict(prefill_rows=64), nodes=[dict(shape=[160, 512])])
        self.assertEqual(replay_length(graph, None), 64)
        for n in (8, 16, 144):
            self.assertEqual(replay_length(graph, dict(prompt_tokens=n)), n)
        for n in (True, 0, 145):
            with self.assertRaises(ValueError):
                replay_length(graph, dict(prompt_tokens=n))

    def test_narrow_symbols(self):
        for name, field, count in (("paired_prompt", "tiles", 12), ("narrow_prompt", "tiles", 16), ("narrow_projection", "tiles", 8),
                                   ("narrow_block", "groups", 4)):
            self.assertEqual(binding_symbol({"projection_kernel": name, "packed": True, field: count}),
                             f"{name}<{count}>")
