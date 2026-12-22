"""Exercise multi-checkpoint orchestration without loading a GPU worker."""
import argparse
import gzip
import json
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
                                       original=a, output=self.root/"reports", bundle_output=None, pairs=None, max_session_mib=128,
                                       propose_with=[], search_with=[], pipeline_with=[], strategy_file=None, protect_from=None, decode_first=False, calibrate_with=None, event_trials=False,
                                       workload=[("a", a), ("b", b)])

    def test_protection_requires_all_previous_plans_before_building(self):
        self.args.protect_from = self.root
        with self.assertRaises(FileNotFoundError):
            graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())
        self.args.pairs = self.root
        with self.assertRaisesRegex(ValueError, "prebuilt pairs"):
            graph_suite.run(self.args)

    def test_preview_protection_requires_physical_identity_and_consistent_weights(self):
        path = self.root/"a"/"sources.json"
        path.parent.mkdir()
        receipt = dict(schema="decoder-sources-v1", checked=dict(graph_sha256="c"*64, weights_sha256="b"*64),
                       files={"package/weights.bin": "b"*64})

        def read(**options):
            path.write_text(json.dumps(dict(receipt, **options)))
            return graph_suite.protected_graphs(self.root, ["a"])["a"]

        with self.assertRaisesRegex(ValueError, "invalid protected"):
            read()
        self.assertEqual(read(physical_plan_sha256="a"*64), ("a"*64, "b"*64))
        self.assertEqual(read(tuning=dict(graph_sha256="a"*64)), ("a"*64, "b"*64))
        with self.assertRaisesRegex(ValueError, "inconsistent protected plan"):
            read(physical_plan_sha256="a"*64, tuning=dict(graph_sha256="c"*64))
        with self.assertRaisesRegex(ValueError, "inconsistent protected weights"):
            read(physical_plan_sha256="a"*64, files={"package/weights.bin": "c"*64})

    def test_continue_after_negative_decision_and_reclaim_exports(self):
        self.args.bundle_output = self.root/"release"
        self.args.strategy_file = self.root/"offline strategies.json"
        self.args.strategy_file.write_bytes(b"{}")
        self.args.propose_with = ["first", "second"]
        self.args.search_with = ["search"]
        self.args.pipeline_with = [["joint", "layout", "schedule"]]
        self.args.protect_from = self.root
        for name, _ in self.args.workload:
            (self.root/name).mkdir()
            policy = dict(artifact=dict(graph_sha256=name*64, weights_sha256="c"*64))
            (self.root/name/"build.json").write_text(json.dumps(dict(selection=policy)))
        jobs = []
        def convert(panel, original, target, output):
            output.mkdir()
            (output/"labels.json.gz").write_bytes(b"converted")

        def capture(job):
            self.assertEqual(job.protected_graph, job.output.name*64)
            self.assertEqual(job.protected_weights, "c"*64)
            jobs.append(job)
            self.assertTrue(job.pair.is_dir())
            job.output.mkdir()
            return 1

        def execute(command, **options):
            if command[1] == "decoder-v1":
                self.assertIn("--auto-tune", command)
                self.assertEqual(command[command.index("--include-default-plans"):command.index("--protect-graph")],
                                 ["--include-default-plans", "--propose-with", "first", "--propose-with", "second",
                                  "--search-with", "search", "--pipeline-with", "joint", "layout", "schedule",
                                  "--strategy-file", self.args.strategy_file.resolve()])
                self.assertEqual(command[command.index("--protect-graph")+1], self.args.workload[len(jobs)][0]*64)
                self.assertIn("--keep-exports", command)
                self.assertIn("--audit-weights", command)
                pair = command[-1]
                (pair/"onnx/competition").mkdir(parents=True)
                (pair/"onnx/competition/trials.json").write_text("{}")
                (pair/"pair.json").write_text('{"planned_from":"onnx"}')
                (pair/"weight-audit.json").write_text("{}")
                return CompletedProcess(command, 0)
            self.assertNotIn("--strategy-file", command)
            self.assertEqual(command[1], "check-decoder-suite-v1")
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

    def test_bundles_use_only_retained_measured_deployments(self):
        self.args.bundle_output = self.root/"release"
        deployments = []
        def build(command, **options):
            if command[1] == "decoder-v1":
                self.assertIn("--text", command)
                pair = command[-1]
                (pair/"onnx/competition").mkdir(parents=True)
                (pair/"onnx/competition/trials.json").write_text("{}")
                (pair/"pair.json").write_text('{"planned_from":"onnx"}')
                (pair/"weight-audit.json").write_text("{}")
                (pair/"exports").mkdir()
                return CompletedProcess(command, 0)
            self.assertEqual(command[1], "promote-decoder-suite-v1")
            self.assertEqual(command[command.index("--output")+1], self.args.bundle_output)
            deployments.extend(command[i+4] for i, key in enumerate(command) if key == "--workload")
            self.assertEqual([d.name for d in deployments], ["a", "b"])
            for folder in deployments:
                self.assertTrue((folder/"competition/trials.json").exists())
                self.assertFalse((folder.parent/"exports").exists())
            return CompletedProcess(command, 0, b'{"passed":true}')

        def capture(job):
            job.output.mkdir()
            return 0

        self.args.workload[1] = ("b", self.args.original)
        with patch.object(graph_suite.graph_qualification, "run", side_effect=capture), \
             patch.object(graph_suite.subprocess, "run", side_effect=build):
            self.assertEqual(graph_suite.run(self.args), 0)
        self.assertTrue(deployments)
        self.assertFalse(any(folder.exists() for folder in deployments))

    def test_restore_uses_verifier_and_keeps_saved_trials(self):
        self.args.verifier = "new-checker"
        self.args.trials = self.root/"trials"
        self.args.max_session_mib = None
        self.args.workload[1] = ("b", self.args.original)
        with self.assertRaisesRegex(ValueError, "missing measured preview"):
            graph_suite.run(self.args)
        for name in ("a", "b"):
            folder = self.args.trials/name
            folder.mkdir(parents=True)
            (folder/"sources.json").write_text("{}")
        compressed = self.args.trials/"a/sources.json.gz"
        compressed.write_bytes(gzip.compress(b"{}"))
        with self.assertRaisesRegex(ValueError, "ambiguous measured preview"):
            graph_suite.run(self.args)
        (self.args.trials/"a/sources.json").unlink()
        self.args.event_trials = True
        with self.assertRaisesRegex(ValueError, "restored selections"):
            graph_suite.run(self.args)
        self.args.event_trials = False
        self.assertFalse(self.args.output.exists())
        pairs = []

        def execute(command, **options):
            self.assertEqual(command[0], "new-checker")
            if command[1] == "check-decoder-suite-v1":
                return CompletedProcess(command, 1, b'{"passed":false}')
            self.assertEqual(command[1], "restore-decoder-v1")
            self.assertEqual(command[command.index("--optimizer")+1], self.args.optimizer)
            self.assertNotIn("--auto-tune", command)
            pair = command[-1]
            pairs.append(pair)
            (pair/"onnx/competition").mkdir(parents=True)
            (pair/"onnx/competition/trials.json").write_text("{}")
            (pair/"pair.json").write_text('{"planned_from":"onnx"}')
            (pair/"weight-audit.json").write_text("{}")
            return CompletedProcess(command, 0)

        def capture(job):
            self.assertEqual(job.optimizer, self.args.optimizer)
            job.output.mkdir()
            return 1

        with patch.object(graph_suite.graph_qualification, "run", side_effect=capture), \
             patch.object(graph_suite.subprocess, "run", side_effect=execute):
            self.assertEqual(graph_suite.run(self.args), 1)
        self.assertEqual(len(pairs), 2)
        self.assertFalse(any(p.exists() for p in pairs))
        self.assertEqual(gzip.decompress(compressed.read_bytes()), b"{}")
        self.assertEqual((self.args.trials/"b/sources.json").read_bytes(), b"{}")

    def test_bundle_output_must_be_new_and_separate(self):
        for dest in (self.root, self.args.output, self.args.output/"nested"):
            self.args.bundle_output = dest
            with self.assertRaises((ValueError, FileExistsError)):
                graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_capture_mode_only_for_fresh_checkpoints(self):
        self.args.attention = "sdpa"
        self.assertEqual(graph_suite.strategy_args(self.args), ["--attention", "sdpa"])
        self.args.trials = self.root
        with self.assertRaisesRegex(ValueError, "restored"):
            graph_suite.strategy_args(self.args)

    def test_device_options_apply_only_to_fresh_pairs(self):
        self.args.decode_first = True
        self.args.event_trials = True
        self.assertEqual(graph_suite.strategy_args(self.args), ["--decode-first", "--event-trials"])
        self.args.event_trials = False
        self.args.calibrate_with = self.root/"collector.so"
        self.assertEqual(graph_suite.strategy_args(self.args),
                         ["--decode-first", "--calibrate-with", self.args.calibrate_with])
        self.args.pairs = self.root
        with self.assertRaisesRegex(ValueError, "prebuilt"):
            graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_strategy_file_is_passed_to_optimizer_without_parsing(self):
        self.args.strategy_file = self.root/"offline strategies.json"
        with self.assertRaises(FileNotFoundError):
            graph_suite.run(self.args)
        self.args.strategy_file.write_text('{"schema":"owned-by-optimizer"}')
        self.assertEqual(graph_suite.strategy_args(self.args), ["--strategy-file", self.args.strategy_file.resolve()])
        self.args.pairs = self.root
        with self.assertRaisesRegex(ValueError, "prebuilt"):
            graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_strategy_errors_leave_no_reports(self):
        self.args.pipeline_with = [["empty"]]
        with self.assertRaisesRegex(ValueError, "pipeline"):
            graph_suite.run(self.args)
        self.args.pipeline_with = [["named", "program"]]
        self.args.pairs = self.root
        with self.assertRaisesRegex(ValueError, "prebuilt"):
            graph_suite.run(self.args)
        self.assertFalse(self.args.output.exists())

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
