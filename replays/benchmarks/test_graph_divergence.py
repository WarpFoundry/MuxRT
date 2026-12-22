"""First disagreements must be replayed with the same committed prefix."""
from unittest import TestCase
from unittest.mock import Mock, call

from .graph_divergence import generation, replay


class Boundaries(TestCase):
    def setUp(self):
        self.item = dict(case=6, length=2, step=1, consumed=3, phase="decode",
                         tokens=dict(muxrt=2, vllm=3), prefix=[1])
        self.run = Mock(side_effect=[[[[1, 9], [2, 7]], [[2, 8], [3, 8]]],
                                     [[[3, 8], [2, 7]]]])

    def test_fresh_run_includes_only_common_history(self):
        result = generation(self.run, [4, 5], self.item, "vllm")
        self.assertEqual(self.run.call_args_list, [call([4, 5], 2), call([4, 5, 1], 1)])
        self.assertEqual(result["native"]["lead"], 0)
        self.assertEqual(result["fresh"]["top2"][0][0], 3)

    def test_changed_native_prefix_stops_before_recomputation(self):
        with self.assertRaisesRegex(ValueError, "trajectory"):
            generation(self.run, [4, 5], dict(self.item, prefix=[3]), "vllm")
        self.run.assert_called_once()

    def test_bad_cursor_phase_and_equal_tokens(self):
        for change in (dict(step=True), dict(phase="prefill"), dict(consumed=4),
                       dict(tokens=dict(muxrt=2, vllm=2))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                generation(self.run, [4, 5], dict(self.item, **change), "vllm")
        self.run.assert_not_called()

    def test_wrong_question_or_warmup_index(self):
        labels = dict(rows=[dict(id=1, answer="A")], letters={"A": 1})
        for report in (dict(choices=[dict(index=0, id=2, gold=1)], generations=[]),
                       dict(choices=[], generations=[dict(self.item, case=5)])):
            with self.assertRaises(ValueError):
                replay(self.run, [None]*30, [[4]], labels, {"vllm": report})
        self.run.assert_not_called()
