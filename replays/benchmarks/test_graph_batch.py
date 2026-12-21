import json
import unittest
from unittest.mock import patch

from .graph_batch import binding_widths, coverage, matched_packages, outputs, weakest_burst


class BatchReportTest(unittest.TestCase):
    def test_exact_request_keys_and_integer_tokens(self):
        for key, tokens in (("00", [1]), ("0", [True]), ("0", [-1]), ("0", "1")):
            with self.subTest(key=key, tokens=tokens), self.assertRaises(ValueError):
                outputs([dict(id=key, ok=dict(token_ids=tokens))], 1, 1)

    def test_weakest_node_in_each_phase(self):
        kinds = {1: "prefill.add", 2: "decode.add", 3: "decode.add", 4: "decode.rms"}
        self.assertEqual(coverage(kinds, {1: 4, 2: 3, 3: 2, 4: 0}),
                         {"prefill.add": 4, "decode.add": 2, "decode.rms": 0})

    def test_weakest_workload_per_width(self):
        trials = [dict(binding_widths=[{"decode.rms": 0}, {"decode.rms": n}]) for n in (4, 3)]
        self.assertEqual(weakest_burst(trials), trials[1]["binding_widths"])
        trials[0]["binding_widths"].pop()
        with self.assertRaises(ValueError):
            weakest_burst(trials)

    @patch("replays.benchmarks.graph_batch.node_widths")
    @patch("replays.benchmarks.graph_batch.subprocess.check_output")
    def test_bindings_use_timed_input_without_full_logits(self, run, extract):
        row = dict(id="0", ok=dict(token_ids=[8, 9]),
                   trace=[dict(phase="prefill"), dict(phase="decode")])
        run.return_value = json.dumps(row).encode()
        trial = dict(prompt_lengths=[5], generated=2, output_sha256=outputs([row], 1, 2))
        self.assertIs(binding_widths([], {}, trial), extract.return_value)
        options = run.call_args.kwargs
        self.assertEqual(options["env"]["MUXRT_MEASURE_WORKER_STEPS"], "bindings")
        job = json.loads(options["input"])
        self.assertTrue(job["trace"])
        self.assertFalse(job["input"]["trace_logits"])
        self.assertEqual(job["input"]["token_ids"], list(range(20, 25)))
        self.assertEqual(job["input"]["max_new_tokens"], 2)
        with self.assertRaisesRegex(ValueError, "differs"):
            binding_widths([], {}, dict(trial, output_sha256="wrong"))
        row["trace"].pop()
        run.return_value = json.dumps(row).encode()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            binding_widths([], {}, trial)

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
