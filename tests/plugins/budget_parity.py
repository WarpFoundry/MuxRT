"""The Python planner must keep agreeing with the shared MiB budget cases.

The same JSON file drives the test in `src/crates/muxrt/src/deployment/binding.rs`.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from runtime.planning.resources import budget

CASES = ROOT / "src/crates/muxrt/tests/budget_cases.json"


class BudgetParity(unittest.TestCase):
    def test_python_planner_matches_shared_cases(self):
        cases = json.loads(CASES.read_text())
        self.assertGreaterEqual(len(cases), 14)
        for case in cases:
            with self.subTest(case["name"]):
                try:
                    budget(case["declared"], case["device"], case["domains"])
                    accepted = True
                except ValueError:
                    accepted = False
                self.assertEqual(accepted, case["accept"])


if __name__ == "__main__":
    unittest.main()
