"""Logits diff and receipt metrics: the regression gate for the execution-model roadmap."""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "src/products/muxrt/tools/logits_diff.py"
sys.path.insert(0, str(TOOL.parent))
import logits_diff  # noqa: E402

BASE = [[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 1.0, 0.5]]


class LogitsDiffTest(unittest.TestCase):
    def test_identical_and_shifted_logits_agree_exactly(self):
        shifted = [[x + 7.5 for x in row] for row in BASE]
        report = logits_diff.compare(BASE, shifted, k=2)
        self.assertAlmostEqual(report["max_kl"], 0.0, places=12)
        self.assertEqual((report["top1_match"], report["top_k_agreement"]), (1.0, 1.0))
        self.assertIsNone(report["first_top1_mismatch"])
        self.assertEqual(logits_diff.gate(report, max_kl=1e-9, min_top_k=1.0, min_top1=1.0), [])

    def test_kl_matches_the_closed_form(self):
        base, new = [0.0, 0.0], [math.log(3.0), 0.0]
        # p = (1/2, 1/2), q = (3/4, 1/4): KL = 1/2 ln(2/3) + 1/2 ln 2
        expected = 0.5 * math.log(2 / 3) + 0.5 * math.log(2)
        self.assertAlmostEqual(logits_diff.kl(base, new), expected, places=12)
        # p = (1, 0): the -inf entry is skipped, KL = -ln q0 = ln(1 + e^5)
        self.assertAlmostEqual(logits_diff.kl([0.0, -math.inf], [0.0, 5.0]), math.log1p(math.exp(5)), places=12)
        self.assertEqual(logits_diff.kl([0.0, 0.0], [0.0, -math.inf]), math.inf)

    def test_reordered_candidates_fail_the_gate(self):
        new = [[1.0, 2.0, 0.0, -1.0], BASE[1]]
        report = logits_diff.compare(BASE, new, k=2)
        self.assertEqual(report["first_top1_mismatch"], 0)
        self.assertEqual(report["top1_match"], 0.5)
        self.assertEqual(report["top_k_agreement"], 1.0)
        failures = logits_diff.gate(report, max_kl=1e-3, min_top1=1.0)
        self.assertEqual(len(failures), 2)
        self.assertEqual(logits_diff.top_k_agreement([3, 2, 1, 0], [0, 1, 2, 3], 2), 0.0)

    def test_mismatched_dumps_are_rejected(self):
        with self.assertRaises(ValueError):
            logits_diff.compare(BASE, BASE[:1])
        with self.assertRaises(ValueError):
            logits_diff.kl([0.0, 1.0], [0.0])
        with self.assertRaises(ValueError):
            logits_diff.compare([], [])

    def test_metrics_sum_receipts_and_derive_rates(self):
        receipts = [
            {"device": "cuda:0", "granted_mib": 512, "used_mib": 100, "revocable_mib": 412},
            {"prefix_hit_tokens": 64, "hit_pages": 4, "cow_pages": 1},
            {"graph_hits": 9, "graph_misses": 1, "proposed": 8, "accepted": 6},
            {"proposed": 2, "accepted": True},
        ]
        out = logits_diff.metrics(receipts)
        self.assertEqual(out["pool"], {"granted_mib": 512, "used_mib": 100, "revocable_mib": 412})
        self.assertEqual(out["prefix"]["cow_pages"], 1)
        self.assertEqual(out["graph"]["hit_rate"], 0.9)
        self.assertEqual(out["speculation"], {"proposed": 10, "accepted": 6, "acceptance": 0.6})
        self.assertIsNone(logits_diff.metrics([])["graph"]["hit_rate"])

    def test_cli_exit_code_follows_the_gate(self):
        with TemporaryDirectory() as tmp:
            base, new = Path(tmp, "base.json"), Path(tmp, "new.json")
            base.write_text(json.dumps({"logits": BASE}))
            new.write_text(json.dumps([[1.0, 2.0, 0.0, -1.0], BASE[1]]))
            run = lambda *a: subprocess.run([sys.executable, TOOL, *a], capture_output=True,
                                            text=True, env={"PYTHONPATH": ""})
            same = run(base, base, "--max-kl", "1e-9", "--min-top1", "1")
            self.assertEqual(same.returncode, 0, same.stderr)
            self.assertEqual(json.loads(same.stdout)["failures"], [])
            differ = run("diff", base, new, "--min-top1", "1", "--rows")
            self.assertEqual(differ.returncode, 1)
            self.assertEqual(len(json.loads(differ.stdout)["rows"]), 2)
            receipts = Path(tmp, "r.jsonl")
            receipts.write_text('{"graph_hits": 1}\n\n{"graph_misses": 1}\n')
            read = run("metrics", receipts)
            self.assertEqual(json.loads(read.stdout)["graph"]["hit_rate"], 0.5)
            entry = {"contract": "swiglu@1", "implementation": "swiglu", "provider": "llm.operators",
                     "digest": "sha256:a", "fallback_reason": None}
            locked, fresh = Path(tmp, "lock.json"), Path(tmp, "fresh.json")
            locked.write_text(json.dumps({"version": 1, "operators": {"swiglu@1": entry}}))
            fresh.write_text(json.dumps({"version": 1, "operators": {
                "swiglu@1": {**entry, "digest": "sha256:b"},
                "rope@1": {**entry, "contract": "rope@1", "implementation": "rope_reference",
                           "provider": None, "fallback_reason": "no provider offers it"}}}))
            shown = run("operators", locked)
            self.assertEqual(shown.returncode, 0, shown.stderr)
            self.assertEqual(json.loads(shown.stdout)["operators"], [entry])
            checked = run("operators", locked, "--fresh", fresh)
            self.assertEqual(checked.returncode, 1)
            self.assertEqual(json.loads(checked.stdout)["changes"],
                             [{"contract": "swiglu@1", "reason": "swiglu digest changed"},
                              {"contract": "rope@1", "reason": "not in the lock"}])

    def test_tool_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None\n"
                f"sys.path.insert(0, {str(TOOL.parent)!r}); import logits_diff")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
