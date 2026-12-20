"""Offline checks for prompt calibration with unchanged decode dispatch."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .graph_tuning import binding_symbol, check_gate_logits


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

    def test_narrow_symbols(self):
        for name, field, count in (("narrow_prompt", "tiles", 16), ("narrow_projection", "tiles", 8),
                                   ("narrow_block", "groups", 4)):
            self.assertEqual(binding_symbol({"projection_kernel": name, "packed": True, field: count}),
                             f"{name}<{count}>")
