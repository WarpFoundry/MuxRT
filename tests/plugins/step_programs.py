"""Device runner for target step programs: chosen program, loader failure, operator fallback."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.step_graphs import ProgramGrant, choose, load
from plugins.devices.step_program import ProgramSteps

STATE = "c" * 64


class ProgramStepsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name) / "programs" / "cuda"
        folder.mkdir(parents=True)
        blob = b"program"
        (folder / "decode.bin").write_bytes(blob)
        (folder / "decode.json").write_text(json.dumps({
            "name": "decode", "file": "decode.bin",
            "digest": "sha256:" + hashlib.sha256(blob).hexdigest(),
            "state_spec_digest": STATE, "weight_layout": "dense", "yield": "layer", "mib": 64,
            "buckets": [{"width": 4, "worst_step_us": 800}]}))
        self.programs = load(self.tmp.name, "cuda")

    def tearDown(self):
        self.tmp.cleanup()

    def eager(self, inputs):
        return ("eager", inputs)

    def test_chosen_program_runs_within_its_bucket(self):
        choice = choose("cuda", self.programs, STATE, "dense", ProgramGrant(mib=128))
        steps = ProgramSteps(choice, self.eager,
                             lambda path: lambda inputs, width, b: ("program", width, b.width))
        self.assertEqual(steps.run("x", 3), ("program", 3, 4))
        self.assertEqual(steps.run("x", 9), ("eager", "x"))
        receipt = steps.receipt()
        self.assertEqual(receipt["program"], "decode")
        self.assertEqual((receipt["program_hits"], receipt["program_misses"]), (1, 1))

    def test_mismatch_and_loader_failure_use_operator_path(self):
        choice = choose("cuda", self.programs, "d" * 64, "dense", ProgramGrant())
        steps = ProgramSteps(choice, self.eager, lambda path: self.fail("not loaded"))
        self.assertEqual(steps.run("x", 1), ("eager", "x"))
        self.assertIn("state spec", steps.receipt()["fallback_reason"])

        def broken(path):
            raise OSError("bad image")
        choice = choose("cuda", self.programs, STATE, "dense", ProgramGrant())
        steps = ProgramSteps(choice, self.eager, broken)
        self.assertEqual(steps.run("x", 1), ("eager", "x"))
        receipt = steps.receipt()
        self.assertIsNone(receipt["program"])
        self.assertEqual(receipt["fallback_reason"], "load_failed: OSError")


if __name__ == "__main__":
    unittest.main()
