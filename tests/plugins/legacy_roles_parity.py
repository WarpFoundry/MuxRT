"""The Python and Rust planners must agree on which fields declare plugins and what they export."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.plugin_contract import LEGACY_ROLES, RUNNER_ADAPTER_ROLES


class LegacyRoles(unittest.TestCase):
    def test_python_roles_equal_the_shared_table_the_rust_crate_also_reads(self):
        shared = json.loads((ROOT / "src/platform/crates/plugin-core/tests/legacy_roles.json").read_text())
        self.assertEqual(LEGACY_ROLES, shared)

    def test_runner_adapters_are_a_subset_of_the_roles(self):
        self.assertTrue(set(RUNNER_ADAPTER_ROLES) <= set(LEGACY_ROLES))


if __name__ == "__main__":
    unittest.main()
