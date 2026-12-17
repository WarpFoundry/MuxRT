"""Exercise repeated pauses and reject impossible checkpoint receipts."""
import gzip
from io import StringIO
from contextlib import redirect_stdout
import json
from pathlib import Path
import unittest

from graph_checkpoints import boundaries, verify

REPORTS = (Path(__file__).resolve().parents[2] / "evidence/agent-mix/shared-placement"
           / "graph-checkpoints")


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.row = dict(tokens=[1, 2, 3, 4], commits=[[1, 64], [0, 64], [0, 64], [2, 66], [1, 67]],
                        decode_layers=[[1, 7], [2, 14], [3, 7]])

    def test_restart_after_commit(self):
        self.assertEqual(boundaries(self.row, 28, 4), {7: 2, 14: 1})

    def test_control_must_pause_at_midpoint(self):
        with self.assertRaises(ValueError):
            boundaries(self.row, 28, 2)

    def test_no_progress(self):
        self.row["decode_layers"][1][1] = 7
        with self.assertRaises(ValueError):
            boundaries(self.row, 28, 4)

    def test_pending_at_completion(self):
        self.row["decode_layers"].append([4, 14])
        with self.assertRaises(ValueError):
            boundaries(self.row, 28, 4)

    def test_archives(self):
        with gzip.open(REPORTS / "service.json.gz") as a, gzip.open(REPORTS / "trace.json.gz") as b:
            with redirect_stdout(StringIO()):
                verify(json.load(a), json.load(b))


if __name__ == "__main__":
    unittest.main()
