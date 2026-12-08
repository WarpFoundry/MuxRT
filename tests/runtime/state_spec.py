"""StateSpec: package-declared per-layer state shape, sized by the platform."""

import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import state_spec
from runtime.checkpoint_contract import checkpoint_codec

HYBRID = {"groups": [
    {"kind": "paged_kv", "layers": 8, "page_tokens": 16, "bytes_per_token": 4096,
     "dtype": "bf16", "format": "kv-hnd"},
    {"kind": "recurrent", "layers": 24, "bytes_per_seq": 1 << 20,
     "dtype": "bf16", "format": "gdn-state"},
]}


class StateSpecTest(unittest.TestCase):
    def test_hybrid_model_sizes_pages_and_snapshots(self):
        plan = {"resident_mib": {"cuda:0": 100}, "state_spec": HYBRID}
        self.assertEqual(state_spec.state_mib(plan, 17, 2), {"cuda:0": 50})
        self.assertEqual(state_spec.state_mib(plan, 0, 1), {"cuda:0": 24})

    def test_sliding_layers_stop_at_their_window(self):
        plan = {"state_spec": {"groups": [{"kind": "sliding", "layers": 1, "window": 4,
                                           "bytes_per_token": 10, "dtype": "f16",
                                           "format": "swa", "domain": "acme:1"}]}}
        group = state_spec.parse(plan["state_spec"])["groups"][0]
        self.assertEqual(state_spec.group_bytes(group, 100, 3), 120)
        self.assertEqual(state_spec.state_mib(plan, 100, 3, "cuda:0"), {"acme:1": 1})

    def test_undeclared_plans_keep_package_figures(self):
        self.assertIsNone(state_spec.state_mib({"session_mib": {"cuda:0": 5}}, 4096, 1))
        self.assertIsNone(state_spec.digest(None))

    def test_malformed_groups_are_rejected(self):
        for row in (
            {"kind": "paged_kv", "layers": 1, "bytes_per_token": 1, "dtype": "f16", "format": "x"},
            {"kind": "recurrent", "layers": 1, "bytes_per_seq": 1, "bytes_per_token": 1,
             "dtype": "f16", "format": "x"},
            {"kind": "sliding", "layers": 1, "bytes_per_token": 1, "dtype": "f16", "format": "x"},
            {"kind": "recurrent", "layers": 0, "bytes_per_seq": 1, "dtype": "f16", "format": "x"},
            {"kind": "mamba", "layers": 1},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                state_spec.parse({"groups": [row]})
        with self.assertRaises(ValueError):
            state_spec.parse({"groups": []})
        with self.assertRaises(ValueError):
            state_spec.parse({"groups": [HYBRID["groups"][0]] * 2})

    def test_canonical_text_matches_the_rust_contract(self):
        # Mirrors contracts::state_spec::tests::canonical_text_matches_the_python_reader.
        self.assertEqual(
            state_spec.canonical(HYBRID),
            '{"groups":[{"bytes_per_seq":0,"bytes_per_token":4096,"dtype":"bf16",'
            '"format":"kv-hnd","kind":"paged_kv","layers":8,"page_tokens":16},'
            '{"bytes_per_seq":1048576,"bytes_per_token":0,"dtype":"bf16",'
            '"format":"gdn-state","kind":"recurrent","layers":24}]}')

    def test_declared_state_shape_binds_checkpoint_identity(self):
        plan = {"model": "m", "options": {"revision": "r1"}}
        legacy = checkpoint_codec(plan, "raw-v1")
        self.assertEqual(legacy["snapshot_group"], '["edge-model-checkpoint-v1","m","r1","raw-v1"]')
        declared = checkpoint_codec({**plan, "state_spec": HYBRID}, "raw-v1")
        self.assertIn(state_spec.digest(HYBRID), declared["snapshot_group"])
        other = {"groups": [dict(HYBRID["groups"][0], format="kv-nhd")]}
        self.assertNotEqual(declared, checkpoint_codec({**plan, "state_spec": other}, "raw-v1"))

    def test_planner_reader_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None\n"
                "import runtime.state_spec, runtime.checkpoint_contract")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": str(_REPO / "src/platform/python")})


if __name__ == "__main__":
    unittest.main()
