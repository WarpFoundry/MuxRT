import unittest

from check_four_locked import dispatch_shape, outputs, verify_tactics
from staggered_panel import schedule_digest


class LockedTest(unittest.TestCase):
    def test_down_only(self):
        control = [[128, 2048, 2560, 1], [256, 4864, 2560, 19]]
        down = [[128, 2048, 2560, 1], [256, 4864, 2560, 0]]
        swaps = [[256, 4864, 2560, 0, 19]]
        verify_tactics(control, down, swaps)
        down[0][-1] = 7
        with self.assertRaisesRegex(ValueError, "uncontrolled"):
            verify_tactics(control, down, swaps)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_tactics(control, down*2, swaps)

    def test_dispatch_and_outputs(self):
        panel = [[([1, 2, 3], 64)]*4]
        item = dict(steps=[[3]*4]+[[1]*4]*63, tokens=[[1]*64 for _ in range(4)])
        record = dict(schedule=schedule_digest(panel), trials=[item])
        self.assertEqual(outputs(panel, record), item["tokens"])
        item["tokens"][2].pop()
        with self.assertRaisesRegex(ValueError, "short generation"):
            outputs(panel, record)
        item["steps"][0] = [3, 3]
        with self.assertRaisesRegex(ValueError, "changed dispatch"):
            outputs(panel, record)

    def test_mixed_prefill(self):
        group = [([1]*n, 64) for n in (2, 3, 4, 5)]
        steps = [[2, 3], [1, 1, 4, 5]] + [[1]*4]*62 + [[1, 1]]
        self.assertEqual(dispatch_shape(group, steps), ((2, 3), (1, 1, 4, 5)))
        with self.assertRaisesRegex(ValueError, "missing"):
            dispatch_shape(group, steps[:-1])
        steps[1] = [4, 5, 1]
        with self.assertRaisesRegex(ValueError, "decode work"):
            dispatch_shape(group, steps)
