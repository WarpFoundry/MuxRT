"""Exercise repeated pauses and reject impossible checkpoint receipts."""
import gzip
from io import StringIO
from contextlib import redirect_stdout
import json
from pathlib import Path
import unittest

from graph_checkpoints import boundaries, verify
from pressure_decode import compare as compare_pressure, verify as verify_pressure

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

    def test_mixed_modes(self):
        with self.assertRaisesRegex(ValueError, "different graph checkpoint policies"):
            verify(dict(trace=False, graph_segments="auto"), dict(trace=True, graph_segments="4"))

    def test_pressure_mode_must_match(self):
        with self.assertRaisesRegex(ValueError, "different worker control"):
            compare_pressure(dict(graph_segments="auto"), {}, {})

    def test_adaptive_replay(self):
        def read(name):
            with gzip.open(REPORTS.with_name("graph-auto") / (name + ".json.gz")) as report:
                return json.load(report)

        service, trace, live, limited = map(read, ("service", "trace", "live", "limited"))
        self.assertEqual(service["graph_segments"], "auto")
        with redirect_stdout(StringIO()):
            verify(service, trace)
            verify_pressure(live)
            compare_pressure(live, service, limited)
            for run in trace["runs"]:
                if run["variant"] == "candidate":
                    for row in run["rows"].values():
                        row.pop("decode_layers", None)
            with self.assertRaisesRegex(ValueError, "missing background checkpoints"):
                verify(service, trace)

    def test_archives(self):
        with gzip.open(REPORTS / "service.json.gz") as a, gzip.open(REPORTS / "trace.json.gz") as b:
            with redirect_stdout(StringIO()):
                verify(json.load(a), json.load(b))


if __name__ == "__main__":
    unittest.main()
