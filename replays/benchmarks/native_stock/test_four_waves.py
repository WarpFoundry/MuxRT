import unittest

from check_four_locked import dispatch_shape
from check_four_waves import WIDTHS, match_bursts, unpack
from four_locked import dispatches
from staggered_panel import schedule_digest


class WaveTest(unittest.TestCase):
    def setUp(self):
        self.group = [([i]*n, 64) for i, n in enumerate((52, 463, 33, 607))]

    def test_all_boundaries(self):
        for first in WIDTHS:
            steps = dispatches(self.group, first)
            batches = dispatch_shape(self.group, steps)
            self.assertEqual(len(batches[0]), first)
            self.assertEqual(len(steps), 64 if first == 4 else 65)
            self.assertEqual(sum(s.count(1) for s in steps), 252)
        self.assertEqual(dispatches(self.group, 2)[:2], [[52, 463], [1, 1, 33, 607]])
        with self.assertRaises(ValueError):
            dispatches(self.group, 0)

    def test_audit_rejects_mislabeled_or_missing_trials(self):
        panel = [self.group]
        trials = [dict(steps=dispatches(self.group, n), tokens=[[n]*64]*4) for n in WIDTHS]
        record = dict(schedule=schedule_digest(panel), trials=trials)
        self.assertEqual(unpack(panel, record)[3][0], [3]*64)
        trials[1], trials[2] = trials[2], trials[1]
        with self.assertRaisesRegex(ValueError, "boundary"):
            unpack(panel, record)
        trials[1], trials[2] = trials[2], trials[1]
        trials.pop()
        with self.assertRaises(ValueError):
            unpack(panel, record)

    def test_require_one_compatible_dispatch_per_group(self):
        outputs = {1: [[1]]*8, 2: [[2]]*4 + [[1]]*4}
        self.assertEqual(match_bursts([[1], [1], [2], [2]] + [[1]]*4, outputs), [set(), {1, 2}])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            match_bursts([[1]]*7, outputs)
