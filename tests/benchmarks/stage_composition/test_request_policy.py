import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.benchmarks.stage_composition.panel import start_ready, validate_output_tokens
from tests.benchmarks.stage_composition.whole_release_report import historical_highs, request_policy
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


class GenerationPolicyTest(unittest.TestCase):
    def test_receipt_identifies_the_running_service_after_launch_path_replacement(self):
        executable = ROOT / "target/release/muxrt"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            launcher = folder / "launcher"
            launcher.symlink_to(executable)
            replacement = folder / "next"
            replacement.symlink_to(sys.executable)
            start = subprocess.Popen

            def launch(*args, **kwargs):
                process = start(*args, **kwargs)
                replacement.replace(launcher)
                return process

            catalog = {"version": 1, "devices": {"cpu": 128}, "plans": [], "plugins": {}}
            with patch("tests.runtime.package_checkpoints.subprocess.Popen", side_effect=launch):
                with measured_service(folder, catalog, dict(os.environ), binary=launcher) as (sock, digest):
                    self.assertEqual(call(sock, {"models": True})["plans"], {})
                    self.assertEqual(digest, hashlib.sha256(executable.read_bytes()).hexdigest())
                    self.assertNotEqual(digest, hashlib.sha256(launcher.read_bytes()).hexdigest())

    def test_capacity_denial_precedes_the_first_workload_request(self):
        denied = {"state": "unloaded", "lifecycle": {"prewarm": {"status": "skipped_capacity"}}}
        with patch("tests.benchmarks.stage_composition.panel.call",
                   side_effect=[{}, {"instances": {"model": denied}}]) as call:
            with self.assertRaisesRegex(RuntimeError, "skipped_capacity"):
                start_ready("socket", "model")
            self.assertEqual([item.args[1] for item in call.call_args_list],
                             [{"start_model": "model"}, {"instances": True}])

    def test_frozen_output_must_still_respect_requested_stop_and_cap(self):
        validate_output_tokens([4, 9], 3, {9})
        validate_output_tokens([4, 9, 2], 3, set())
        for early in ([], [4, 2]):
            with self.assertRaisesRegex(ValueError, "without a requested stop ID"):
                validate_output_tokens(early, 3, {9})
        with self.assertRaisesRegex(ValueError, "beyond explicit stop"):
            validate_output_tokens([4, 9, 2], 3, {9})
        with self.assertRaisesRegex(ValueError, "limit"):
            validate_output_tokens([4, 9, 2], 2, set())

    def test_different_policies_on_identical_bytes_are_ineligible(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def save(name, ids, **options):
                trace = root / (name + ".jsonl")
                trace.write_bytes(b'{}\n')
                receipt = dict(trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), request_policy=dict(
                    task="rsi-generate", max_output_tokens=64, explicit_stop_ids=ids, **options))
                (root / (name + "-receipt.json")).write_text(json.dumps(receipt))
                return trace
            candidate = save("candidate", [3, 5])
            self.assertEqual(request_policy(candidate), request_policy(save("reordered", [5, 3])))
            with self.assertRaisesRegex(ValueError, "different generation request policy"):
                historical_highs({}, {}, [save("other", [])], candidate, root)
            with self.assertRaisesRegex(ValueError, "different generation request policy"):
                historical_highs({}, {}, [save("timed", [3, 5], trace_worker_steps=True)], candidate, root)
            candidate.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, "different trace"):
                request_policy(candidate)
