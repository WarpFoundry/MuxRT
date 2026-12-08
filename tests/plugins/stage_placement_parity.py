"""The Python catalog planner must keep agreeing with the shared stage placement cases.

The same JSON file drives `src/platform/crates/contracts/tests/stage_placement_parity.rs`.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.plugin_contract import IncompatibleTarget
from runtime.planning.stage_placement import check_stage_placement

CASES = ROOT / "src/platform/crates/contracts/tests/stage_placement_cases.json"


class StagePlacementParity(unittest.TestCase):
    def test_python_planner_matches_shared_cases(self):
        cases = json.loads(CASES.read_text())
        self.assertGreaterEqual(len(cases), 24)
        for case in cases:
            with self.subTest(case["name"]):
                try:
                    check_stage_placement(case["composition"], case["device"], case["warmups"],
                                          backing=case["backing"])
                    accepted = True
                except (IncompatibleTarget, ValueError):
                    accepted = False
                self.assertEqual(accepted, case["accept"])


if __name__ == "__main__":
    unittest.main()
