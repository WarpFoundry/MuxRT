import unittest

from .graph_batch import coverage, matched_packages


class BatchReportTest(unittest.TestCase):
    def test_weakest_node_in_each_phase(self):
        kinds = {1: "prefill.add", 2: "decode.add", 3: "decode.add", 4: "decode.rms"}
        self.assertEqual(coverage(kinds, {1: 4, 2: 3, 3: 2, 4: 0}),
                         {"prefill.add": 4, "decode.add": 2, "decode.rms": 0})

    def test_worker_reports_cannot_mix_widths_or_graphs(self):
        def inspect(case):
            width, worker, graph = case
            return width, dict(worker_sha256=worker, graph_sha256=graph)
        a, b = (4, "old", "x"), (4, "new", "x")
        widths, report = matched_packages([a, b], inspect, "forward", True)
        self.assertEqual(widths, (4, 4))
        self.assertEqual(report["task"], "forward-worker-comparison")
        self.assertEqual(report["workers_sha256"], ["old", "new"])
        for mismatch in (a, (2, "new", "x"), (4, "new", "other")):
            with self.assertRaises(ValueError):
                matched_packages([a, mismatch], inspect, "forward", True)
        with self.assertRaises(ValueError):
            matched_packages([a, b], inspect, "forward", False)
