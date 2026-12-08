"""The Python planner's role-probe verdicts are the shared cases the Rust rule must reproduce."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.planning.plugins import configure_plugins

CASES = json.loads((ROOT / "src/platform/crates/contracts/tests/role_probe_cases.json").read_text())
RELEASE = {"d.py": {}, "r.py": {}}


class RoleProbeParity(unittest.TestCase):
    def test_python_gives_the_recorded_verdict_on_every_case(self):
        self.assertGreaterEqual(len(CASES), 8)
        for case in CASES:
            with self.subTest(case["name"]):
                try:
                    configure_plugins({"options": {}}, copy.deepcopy(case["target"]), RELEASE)
                    rejected_for_probe = False
                except ValueError as error:
                    rejected_for_probe = "requires a registered startup probe" in str(error)
                self.assertEqual(not rejected_for_probe, case["accept"])


if __name__ == "__main__":
    unittest.main()
