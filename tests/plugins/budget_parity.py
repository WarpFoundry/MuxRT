"""The Python planner must keep agreeing with the shared budget and envelope cases.

The same JSON files drive the tests in `src/platform/crates/host/src/deployment/binding.rs`.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.planning.resources import budget, resource_envelope

CASES = ROOT / "src/platform/crates/host/tests/budget_cases.json"
ENVELOPES = ROOT / "src/platform/crates/host/tests/envelope_cases.json"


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

    def test_python_envelope_matches_shared_cases(self):
        cases = json.loads(ENVELOPES.read_text())
        self.assertGreaterEqual(len(cases), 60)
        for case in cases:
            with self.subTest(case["name"]):
                try:
                    resource_envelope(case["target"], model="m", tasks=["run"], device="cuda:0",
                                      memory_domains=["cuda:0", "host"], batch_resident=None)
                    accepted = True
                except (ValueError, KeyError, TypeError):
                    accepted = False
                self.assertEqual(accepted, case["accept"])


    def test_python_envelope_carries_the_state_spec(self):
        spec = {"groups": [{"kind": "sliding", "layers": 1, "window": 4, "bytes_per_token": 10,
                            "dtype": "bf16", "format": "swa"}]}
        target = {"resident_mib": {"host": 1}, "session_mib": {}, "work_mib": {"host": 1},
                  "state_spec": spec}
        envelope = resource_envelope(target, model="m", tasks=["run"], device="cuda:0",
                                     memory_domains=["cuda:0", "host"], batch_resident=None)
        self.assertEqual(envelope["state_spec"], spec)

if __name__ == "__main__":
    unittest.main()
