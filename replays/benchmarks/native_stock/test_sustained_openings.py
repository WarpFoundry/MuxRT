import unittest
from unittest.mock import patch

import check_sustained_openings as check


def row(*times):
    return dict(ns=[int(t*1e6) for t in times], tokens=list(range(len(times))),
                turns=[[i, 2*i, 2*i+1, None, "decode" if i else "prefill", 1]
                       for i in range(len(times))])


@patch.multiple(check, FOREGROUND_GROUPS=2, BACKGROUND_TOKENS=3, FIRST_MS=30)
class FixedArrivals(unittest.TestCase):
    def setUp(self):
        self.sample = dict(period_ms=20, sent=[0, 30_200_000, 50_200_000],
                           rows=[row(*times) for times in [(5, 45, 100), (52,), (73,)]
                                 for _ in range(4)])
        for r in self.sample["rows"][:4]:
            for turn, tick in zip(r["turns"], [0, 3, 4], strict=True):
                turn[0] = tick
        for i, r in enumerate(self.sample["rows"][4:]):
            r["turns"][0][0] = 1 + i//4

    def test_delays_include_writer_lag_and_count_in_service_group(self):
        stats = check.fixed_trial(self.sample, 20)
        self.assertEqual(stats["delays"], [22, 23])
        self.assertEqual(stats["prior"], 1)
        self.assertEqual(stats["progress"], 4)
        self.assertEqual(stats["gap"], 55)

    def test_aged_hints_count_batch_once_and_distinguish_actual_pause(self):
        for r in self.sample["rows"][:4]:
            r["turns"][1][3] = 2
        stats = check.fixed_trial(self.sample, 20)
        self.assertEqual(stats["aged"], 1)
        self.assertEqual(stats["aged_hints"], 1)
        self.assertEqual(stats["aged_pauses"], 0)
        for r in self.sample["rows"][:4]:
            r["turns"][1][4:] = ["decode_layers", 0]
            r["turns"].append([5, 6, 7, None, "decode", 1])
        stats = check.fixed_trial(self.sample, 20)
        self.assertEqual(stats["aged"], 1)
        self.assertEqual(stats["aged_pauses"], 1)

    def test_missing_or_duplicate_turn_invalidates_age(self):
        for tick in (1, 5):
            for r in self.sample["rows"][8:]:
                r["turns"][0][0] = tick
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                check.fixed_trial(self.sample, 20)

    def test_batch_duration_counts_last_receipt_once(self):
        self.sample["rows"][6]["turns"][0][2] = 12000
        self.sample["rows"][8]["turns"][0][2] = 8000
        self.assertEqual(check.fixed_trial(self.sample, 20)["service"], 10)

    def test_split_dispatch_clock(self):
        self.sample["rows"][5]["turns"][0][1] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent foreground dispatch"):
            check.fixed_trial(self.sample, 20)

    def test_missed_interval(self):
        self.sample["sent"][2] = 70_000_000
        with self.assertRaisesRegex(ValueError, "missed a submission interval"):
            check.fixed_trial(self.sample, 20)

    def test_overlapping_turns(self):
        self.sample["rows"][0]["turns"][1][1] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent service clocks"):
            check.fixed_trial(self.sample, 20)

    def test_background_must_span_arrivals(self):
        self.sample["rows"][0]["ns"][-1] = 49_000_000
        with self.assertRaisesRegex(ValueError, "background did not span"):
            check.fixed_trial(self.sample, 20)
