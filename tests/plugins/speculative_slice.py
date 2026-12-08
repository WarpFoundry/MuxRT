"""Protocol regressions for optional cooperative speculation slices."""
import sys
from pathlib import Path
import unittest

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.cooperation import bind_turn, run_slice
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

    def test_legacy_next_phase_is_an_immediate_boundary(self):
        first = report(next_phase="verify")
        self.assertIs(decode_slice(next, iter([first]), max_rounds=2), first)

    def test_package_can_group_a_custom_phase_and_preserve_its_handoff(self):
        for boundary in (dict(next_phase="emit"), dict(input_boundary={"sequence": 2}),
                         dict(telemetry={"remaining": 3}), dict(output=[42])):
            first = report("encode_tiles", count=3, next_phase="encode_tiles")
            final = report("encode_tiles", count=2, **boundary)
            steps = iter([first, final, "unconsumed"])
            actual = run_slice(next, steps, phases=("encode_tiles",), max_steps=8,
                               follow_next_phase=True)
            self.assertEqual(actual, report("encode_tiles", count=5, **boundary))
            self.assertEqual(next(steps), "unconsumed")

    def test_bound_turn_respects_each_packages_phase_and_host_signal(self):
        from unittest.mock import patch

        for phase, cap in (("denoise", 4), ("decode", 2)):
            reports = [report(phase, next_phase=phase) for _ in range(6)]
            turn = bind_turn(next, phase=phase, max_steps=cap)
            rows = iter(reports)
            with patch("runtime.cooperation.yield_requested", return_value=True):
                self.assertIs(turn(rows), reports[0])
            self.assertEqual(turn(rows)["work"]["count"], cap)
            self.assertIs(turn(rows, 0), reports[1 + cap])
            boundary = report(phase, next_phase=phase, remaining_steps=3)
            self.assertIs(turn(iter([boundary])), boundary)

    def test_budget_or_round_limit_can_yield(self):
        for limit, budget, expected in [(4, 0, 1), (2, None, 2), (1, None, 1)]:
            self.assertEqual(decode_slice(lambda _: report(), None, max_rounds=limit,
                                          budget_ms=budget), report(count=expected))


if __name__ == '__main__':
    unittest.main()
