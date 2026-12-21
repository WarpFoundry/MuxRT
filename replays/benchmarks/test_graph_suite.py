"""Exercise multi-checkpoint orchestration without loading a GPU worker."""
import argparse
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import graph_suite


class SuiteTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        a, b = self.root/"first", self.root/"second"
        a.mkdir()
        b.mkdir()
        self.args = argparse.Namespace(host="host", optimizer="optimizer", verifier=None, panel="panel",
                                       original=a, output=self.root/"reports", pairs=None, max_session_mib=128,
                                       workload=[("a", a), ("b", b)])

    def test_continue_after_negative_decision_and_reclaim_exports(self):
        jobs = []
        def convert(panel, original, target, output):
            output.mkdir()
            (output/"labels.json.gz").write_bytes(b"converted")

        def capture(job):
            jobs.append(job)
            self.assertTrue(job.pair.is_dir())
            job.output.mkdir()
            return 1

        def execute(command, **options):
            if command[1] == "decoder-v1":
                self.assertIn("--auto-tune", command)
                self.assertIn("--keep-exports", command)
                self.assertIn("--audit-weights", command)
                pair = command[-1]
                (pair/"onnx/competition").mkdir(parents=True)
                (pair/"onnx/competition/trials.json").write_text("{}")
                (pair/"pair.json").write_text('{"planned_from":"onnx"}')
                (pair/"weight-audit.json").write_text("{}")
                return CompletedProcess(command, 0)
            self.assertIn("--require-selection", command)
            self.assertEqual(command.count("--workload"), 2)
            self.assertEqual(command[-2].read_bytes(), b"converted")
            return CompletedProcess(command, 1, b'{"passed":false}')

        with patch.object(graph_suite.graph_panel, "convert", side_effect=convert), \
             patch.object(graph_suite.graph_qualification, "run", side_effect=capture), \
             patch.object(graph_suite.subprocess, "run", side_effect=execute):
            self.assertEqual(graph_suite.run(self.args), 1)
        self.assertEqual(len(jobs), 2)
        self.assertIsNone(jobs[0].converted_labels)
        self.assertFalse(any(job.pair.exists() for job in jobs))
        self.assertTrue((self.args.output/"suite.json").is_file())
        for job in jobs:
            self.assertTrue((job.output/"weight-audit.json").is_file())
            self.assertTrue((job.output/"trials.json.gz").is_file())

    def test_prebuilt_pairs_survive_capture_failure(self):
        self.args.pairs = self.root
        (self.root/"a").mkdir()
        with patch.object(graph_suite.graph_qualification, "run", side_effect=ValueError("capture")) as call:
            with self.assertRaisesRegex(ValueError, "capture"):
                graph_suite.run(self.args)
        self.assertEqual(call.call_args.args[0].pair, self.root/"a")
        self.assertTrue((self.root/"a").exists())
        self.assertFalse((self.args.output/"suite.json").exists())

    def test_reject_duplicate_or_unsafe_names_before_creating_output(self):
        for name in ("a", "../b", "/b"):
            self.args.workload[1] = (name, self.root)
            with self.assertRaisesRegex(ValueError, "distinct"):
                graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())
