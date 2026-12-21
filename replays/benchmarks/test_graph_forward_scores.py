from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import graph_forward_scores as forward


class ForwardScoreTest(unittest.TestCase):
    def test_padded_prompt_uses_original_end(self):
        proc = SimpleNamespace(stdin=BytesIO())
        scores = [[0, 5.0], [1, 5.0], [2, 4.0]]
        row = dict(position=1, top_scores=scores)
        with patch.object(forward, "receive", return_value=(dict(id="0", ok=row), 0)):
            self.assertEqual(forward.capture(proc, [[1, 0]], 5, 3), [row])
        self.assertEqual(json.loads(proc.stdin.getvalue())["input"],
                         dict(token_ids=[1, 0, 0, 0, 0], trace_score_row=1))
        for bad in (dict(row, position=4), dict(row, top_scores=scores[::-1]),
                    dict(row, top_scores=[scores[0]]*3), dict(row, top_scores=scores[:-1])):
            with patch.object(forward, "receive", return_value=(dict(id="0", ok=bad), 0)):
                with self.assertRaises(ValueError):
                    forward.capture(proc, [[1, 0]], 5, 3)
