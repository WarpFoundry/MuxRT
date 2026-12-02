"""Protocol regressions for optional cooperative speculation slices."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from runtime.speculation import decode_slice


def report(phase='verify', count=1, **extra):
    return dict(phase=phase, work=dict(unit='tokens', count=count), **extra)


class DecodeSlice(unittest.TestCase):
    def test_prefill_and_input_boundary_return_immediately(self):
        for first in (report('prefill'), report(input_boundary={'stream': 'chunks'})):
            self.assertIs(decode_slice(lambda _: first, None, max_rounds=4), first)

    def test_work_matches_total_and_final_output_survives(self):
        events = iter([report(count=3), report(count=2), report(output=[2, 3])])
        self.assertEqual(decode_slice(lambda _: next(events), None, max_rounds=5),
                         report(count=6, output=[2, 3]))

    def test_budget_or_round_limit_can_yield(self):
        for limit, budget, expected in [(4, 0, 1), (2, None, 2), (1, None, 1)]:
            self.assertEqual(decode_slice(lambda _: report(), None, max_rounds=limit,
                                          budget_ms=budget), report(count=expected))


if __name__ == '__main__':
    unittest.main()
