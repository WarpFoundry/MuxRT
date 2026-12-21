"""Tests for the boundary between candidate selection and external qualification."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from . import graph_qualification as suite


class QualificationTest(unittest.TestCase):
    def test_physical_identity_is_distinct_from_logical_graph(self):
        receipt = dict(host_sha256="host", sources={"pt2": "torch", "onnx": "onnx"}, mappings={})
        build = dict(hardware="gpu", device_sha256="device", panel_sha256="panel", receipt=receipt,
                     selection=dict(artifact=dict(graph_sha256="physical", worker_sha256="worker")))
        identity = dict(plan_sha256="physical", graph_sha256="logical", worker_sha256="worker")
        report = dict(hardware="gpu", device_sha256="device", panel_sha256="panel", **receipt,
                      identities=dict(onnx=identity, pt2=identity.copy()), identity=identity)
        suite.check_capture(build, report, "answers")
        suite.check_capture(build, report, "perf")
        for field in ("device_sha256", "panel_sha256", "sources", "host_sha256"):
            changed = deepcopy(report)
            changed[field] = "different"
            with self.assertRaises(ValueError):
                suite.check_capture(build, changed, "answers")
        report["identities"]["pt2"]["plan_sha256"] = "logical"
        with self.assertRaises(ValueError):
            suite.check_capture(build, report, "answers")

    def test_missing_requested_protection_stops_before_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp)
            evidence = pair/"onnx/competition"
            evidence.mkdir(parents=True)
            (evidence/"policy.json").write_text('{"max_session_mib":128}')
            args = SimpleNamespace(pair=pair, protected_graph="c"*64, host="host", optimizer="opt")
            with patch.object(suite, "sha", return_value="digest"), \
                    patch.object(suite, "import_record", return_value={}), \
                    patch.object(suite, "check_pair", return_value={"planned_from": "onnx"}), \
                    self.assertRaisesRegex(ValueError, "did not protect"):
                suite.snapshot(args)

    def test_protected_weights_checked_before_external_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp)
            evidence = pair/"onnx/competition"
            evidence.mkdir(parents=True)
            (evidence/"policy.json").write_text('{"max_session_mib":128,"protected_graph_sha256":"plan"}')
            args = SimpleNamespace(pair=pair, protected_graph="plan", protected_weights="old",
                                   host="host", optimizer="opt")
            with patch.object(suite, "sha", return_value="digest"), \
                    patch.object(suite, "import_record", return_value={"weights_sha256": "new"}), \
                    patch.object(suite, "check_pair", return_value={"planned_from": "onnx"}), \
                    self.assertRaisesRegex(ValueError, "protected checkpoint weights"):
                suite.snapshot(args)

    def test_incomplete_comparison_publishes_no_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp)
            folder = pair/"onnx/competition"
            folder.mkdir(parents=True)
            for i in range(2):
                (folder/f"run-{i}.json").write_text("{}")
            args = SimpleNamespace(pair=pair, output=pair/"results")
            with patch.object(suite, "snapshot", return_value=dict(receipt=dict(planned_from="onnx"))), \
                    patch.object(suite, "capture", side_effect=[None, RuntimeError("interrupted")]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    suite.run(args)
            self.assertFalse(args.output.exists())
            self.assertEqual(list(pair.iterdir()), [pair/"onnx"])
