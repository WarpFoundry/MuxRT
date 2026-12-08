"""Plugin declarations must compile to the same plan data as before the mechanisms were registered.

The cases were generated from the planner before it became a registry of mechanisms.
"""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.planning.plugins import MECHANISMS, configure_plugins

CASES = json.loads((ROOT / "tests/fixtures/configure_plugins_cases.json").read_text())


class ConfigurePlugins(unittest.TestCase):
    def test_every_case_compiles_or_fails_as_recorded(self):
        self.assertGreaterEqual(len(CASES["cases"]), 36)
        for case in CASES["cases"]:
            with self.subTest(case["name"]):
                plan = copy.deepcopy(case["plan"])
                expect = case["expect"]
                if "error" in expect:
                    with self.assertRaises((ValueError, TypeError, KeyError, AttributeError)) as caught:
                        configure_plugins(plan, copy.deepcopy(case["target"]), CASES["release"])
                    self.assertEqual(f"{type(caught.exception).__name__}: {caught.exception}", expect["error"])
                else:
                    configure_plugins(plan, copy.deepcopy(case["target"]), CASES["release"])
                    self.assertEqual(plan, expect["plan"])

    def test_a_new_mechanism_joins_by_registration_alone(self):
        calls = []

        def extra(plan, target, release):
            calls.append(target)
            plan["extra"] = True

        import runtime.planning.plugins as module
        original = module.MECHANISMS
        module.MECHANISMS = (*original, extra)
        try:
            plan = {"options": {}}
            module.configure_plugins(plan, {}, {})
        finally:
            module.MECHANISMS = original
        self.assertEqual(plan["extra"], True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(MECHANISMS), 7)


if __name__ == "__main__":
    unittest.main()
