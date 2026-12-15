import asyncio
import unittest

from check_blind import clock_pair, gains, retained_and_faster
from prefill_slice import run as native
from staggered_vllm import run as stock


class BlindTest(unittest.TestCase):
    def setUp(self):
        self.pair = [([1], 64), ([2], 64)]
        self.rows = [
            dict(id=i+1, accepted=t, times=[t+3000*k for k in range(1, 65)], tokens=[0]*64)
            for i, t in enumerate((0, 110000))
        ]

    def test_clocks(self):
        self.assertEqual(clock_pair(self.rows, self.pair, 0, None), (3000, 189000))
        for change in (dict(id=3), dict(accepted=99999), dict(times=[120000]*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                clock_pair([self.rows[0], self.rows[1] | change], self.pair, 0, None)

    def test_dispatch(self):
        for row in self.rows:
            row["trace"] = [["decode" if i else "prefill", 1, 1, t-10, t, 0, i+1]
                            for i, t in enumerate(row["times"])]
        for row, i in zip(self.rows, (38, 1)):
            row["trace"][i][2:5] = [2, 115990, 116000]
        clock_pair(self.rows, self.pair, 0, 0)
        self.rows[1]["trace"][1][3] += 1
        with self.assertRaisesRegex(ValueError, "shared dispatch"):
            clock_pair(self.rows, self.pair, 0, 0)

    def test_paired_draw(self):
        self.assertEqual(list(gains([(12, 9), (24, 18)], [(8, 12), (16, 24)])),
                         [(50, 50), (-25, -25)])

    def test_retention_and_strict_speed(self):
        baseline = (5, 100, 10)
        faster = (4, 101, 10.001)
        self.assertTrue(retained_and_faster(baseline, faster, {"a"}, {"a", "b"}))
        self.assertFalse(retained_and_faster(baseline, faster, {"a"}, {"b"}))
        for tied in ((4, 100, 11), (4, 101, 10)):
            self.assertFalse(retained_and_faster(baseline, tied, {"a"}, {"a"}))

    def test_serial_cannot_ignore_seed(self):
        with self.assertRaisesRegex(ValueError, "quality mode"):
            native(None, None, slice_ms=0, serial=True, quality_seed=0)
        with self.assertRaisesRegex(ValueError, "quality mode"):
            asyncio.run(stock(None, 0, False, serial=True, quality_seed=0))
