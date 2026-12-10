import os
import tempfile
import unittest

from replays.benchmarks.strata_q36.q36 import compare_logits, latency_summary, mt19937, percentile, synthetic_prompt


class Prompt(unittest.TestCase):
    def test_matches_std_mt19937(self):
        gen = mt19937(5489)
        for _ in range(9999):
            next(gen)
        self.assertEqual(next(gen), 4123659995)  # [rand.predef]: the 10000th draw of a default-seeded mt19937

    def test_synthetic_prompt_is_strata_bench_prompt(self):
        self.assertEqual(synthetic_prompt(5), [169775, 49171, 136806, 189365, 26316])
        self.assertEqual(len(synthetic_prompt(512)), 512)


class Latency(unittest.TestCase):
    def test_summary(self):
        s = latency_summary([10.0, 20.0, 30.0, 40.0])
        self.assertEqual((s["n"], s["mean_ms"], s["p50_ms"], s["max_ms"], s["tok_s"]), (4, 25.0, 25.0, 40.0, 40.0))
        self.assertEqual(percentile([1, 2, 3], 100), 3)
        self.assertEqual(latency_summary([]), dict(n=0))


class Logits(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy not installed")
        self.np = numpy
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def dump(self, name, rows):
        path = os.path.join(self.dir.name, name)
        self.np.asarray(rows, self.np.float32).tofile(path)
        return path

    def test_identical(self):
        a = self.dump("a", [[0, 1, 2], [3, 1, 0]])
        r = compare_logits(a, self.dump("b", [[0, 1, 2], [3, 1, 0]]), 3)
        self.assertTrue(r["identical"])
        self.assertEqual((r["rows"], r["mean_kl"], r["top1"], r["max_abs"], r["first_top1_mismatch"]), (2, 0, 1, 0, None))

    def test_shift_invariant_and_top1_mismatch(self):
        a = self.dump("a", [[0, 1, 2], [3, 1, 0]])
        r = compare_logits(a, self.dump("b", [[5, 6, 7], [3, 1, 0]]), 3)
        self.assertFalse(r["identical"])
        self.assertAlmostEqual(r["max_kl"], 0, places=9)
        r = compare_logits(a, self.dump("c", [[0, 1, 2], [0, 1, 3]]), 3)
        self.assertEqual((r["top1"], r["first_top1_mismatch"]), (0.5, 1))
        self.assertGreater(r["max_kl"], 1)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compare_logits(self.dump("a", [[0, 1, 2]]), self.dump("b", [[0, 1, 2], [0, 1, 2]]), 3)


if __name__ == "__main__":
    unittest.main()
