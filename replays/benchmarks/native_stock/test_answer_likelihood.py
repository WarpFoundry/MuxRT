"""Exercise causal prefixes, token weighting and configuration guards."""
from math import log
import unittest

from check_answer_likelihood import ROOT, WORKER, parity, metrics, queries, read, schedule_digest, validate


class Likelihood(unittest.TestCase):
    def setUp(self):
        self.panel = [(False, "short", "demo", [1, 2], [3, 4, 5])]
        self.a = read(ROOT, "bf16-native")
        self.b = read(ROOT, "bf16-vllm")
        self.a["worker"] = WORKER
        self.b["runtime"]["max_tokens"] = 1
        for run in (self.a, self.b):
            run["schedule"] = schedule_digest(self.panel)
            run["rows"] = [[3, 3, log(2), log(2)], [2, 4, log(8), log(2)], [5, 5, log(4), log(4)]]

    def check(self):
        validate("bf16", self.panel, self.a, self.b)

    def test_gold(self):
        self.check()
        self.assertEqual(list(queries(self.panel)), [([1, 2], 3), ([1, 2, 3], 4), ([1, 2, 3, 4], 5)])
        m = metrics(self.b["rows"])
        self.assertEqual((m["tokens"], m["correct"], m["perplexity"]), (3, 2, 4.0))

    def test_policy(self):
        self.b["runtime"]["speculative"] = True
        with self.assertRaises(ValueError):
            self.check()

    def test_shift(self):
        self.a["rows"][1][1] = 5
        with self.assertRaises(ValueError):
            self.check()

    def test_nan(self):
        self.b["rows"][1][2] = float("nan")
        with self.assertRaises(ValueError):
            self.check()

    def test_truncated(self):
        self.a["rows"].pop()
        with self.assertRaises(ValueError):
            self.check()

    def test_cap(self):
        self.a.update(cap=2, cached=[[2], [2, 3], [2, 4]])
        self.b.update(cap=2)
        validate("bf16", self.panel, self.a, self.b, 2)
        self.a["cached"].pop()
        with self.assertRaises(ValueError):
            validate("bf16", self.panel, self.a, self.b, 2)

    def test_parity(self):
        a, b = self.a["rows"], self.b["rows"]
        self.assertEqual(parity(a, b), 0)
        b[1][0] += 1
        with self.assertRaises(ValueError):
            parity(a, b)
        b[1][0] -= 1
        b[1][2] += 2e-5
        with self.assertRaises(ValueError):
            parity(a, b)
