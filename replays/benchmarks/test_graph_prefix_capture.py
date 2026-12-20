"""Paired probes must use the exact prefix preceding the first disagreement."""
import unittest

from .graph_prefix_capture import paired_cases


class PairTest(unittest.TestCase):
    def test_common_prefix_only(self):
        rows = [dict(prompt=[0], native=[2], baseline=[2]),
                dict(prompt=[4], native=[1, 2, 3], baseline=[1, 4, 5]),
                dict(prompt=[7], native=[0], baseline=[3])]
        self.assertEqual(paired_cases(dict(cases=rows)), [
            dict(prompt_index=1, tokens=[4, 1], step=1, native_id=2, baseline_id=4),
            dict(prompt_index=2, tokens=[7], step=0, native_id=0, baseline_id=3)])

    def test_invalid_cases(self):
        for prompt, native, other in (([], [0], [1]), ([0], [1], [1, 2]),
                                      ([0], [1], [1]), ([0], [1], [-1]),
                                      ([True], [1], [2]), ([0], [], [])):
            with self.assertRaises(ValueError):
                paired_cases(dict(cases=[dict(prompt=prompt, native=native, baseline=other)]))
