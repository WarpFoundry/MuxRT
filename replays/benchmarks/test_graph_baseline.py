"""Offline validation for the graph/vLLM comparison protocol."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from .graph_baseline import check_vllm, summarize


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/vllm-multipage.json"
        cls.report = json.loads(path.read_text())

    def test_reject_unmatched_settings(self):
        settings = self.report["runs"][1]["runtime"]
        check_vllm(settings)
        for key, val in (("dtype", "torch.float16"), ("kv_dtype", "torch.float8"),
                         ("prefix", True), ("speculative", True), ("temperature", 1.0),
                         ("quantization", "fp4"), ("blocks", 1), ("max_len", 512), ("tp", 2)):
            altered = deepcopy(settings)
            altered["runtime"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_vllm(altered)

    def test_report(self):
        runs = self.report["runs"]
        self.assertEqual([row["engine"] for row in runs], ["muxrt", "vllm", "vllm", "muxrt"])
        self.assertEqual(json.loads(json.dumps(summarize(runs))), self.report["medians"])
        for row in runs:
            self.assertEqual(len(row["samples"]), 24)
            self.assertTrue(all(len(s["ids"]) == 16 for s in row["samples"]))
        for first, last in ((0, 3), (1, 2)):
            self.assertEqual([s["ids"] for s in runs[first]["samples"]],
                             [s["ids"] for s in runs[last]["samples"]])
        self.assertEqual(self.report["mismatched_cases"],
                         [a["case"] for a,b in zip(runs[0]["samples"], runs[1]["samples"], strict=True)
                          if a["ids"] != b["ids"]])
