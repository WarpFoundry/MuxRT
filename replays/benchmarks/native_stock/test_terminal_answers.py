from hashlib import sha256
import json
import unittest
from unittest.mock import Mock

from check_terminal_answers import answers, by_input_size, check_opening


class TerminalAnswersTest(unittest.TestCase):
    def test_only_the_complete_first_answer_counts(self):
        tokenizer = Mock()
        tokenizer.decode.side_effect = [
            " 300<|im_end|>wrong",
            "30<|im_end|>300",
            "Box 15: 300<|im_end|>",
            "1, 2, 3<|endoftext|>ignored",
        ]
        tasks = [dict(id=i, answer=a) for i, a in enumerate(("300", "300", "300", "1,2,3"))]
        self.assertEqual(answers(tokenizer, tasks, [[i] for i in range(4)]), {0, 3})

    def test_truncated_panel_fails(self):
        with self.assertRaises(ValueError):
            answers(Mock(), [dict(id="one", answer="300")], [])

    def test_size_groups_keep_whole_bursts_and_early_deliveries(self):
        short = [([1], 64)]*4
        long = [([1, 2], 64)]*4
        rows = [dict(tokens=[1]*64, ns=list(range(i, i+64))) for i in (1, 2, 2, 2)]
        a, b = by_input_size([long, short, long], [rows]*3)
        self.assertEqual((a[0], a[1], a[3]), (4, 1, 1))
        self.assertEqual((b[0], b[1], b[3]), (8, 2, 2))
        self.assertEqual(a[2][1:], b[2][1:])
        self.assertEqual(2*a[2][0], b[2][0])
        with self.assertRaises(ValueError):
            list(by_input_size([long], []))

    def test_opening_control_fixes_worker_and_layout(self):
        def report(**extra):
            descriptor = dict(bf16_single_copy=True, bf16_prefill_cache=True, max_sessions=4, **extra)
            raw = json.dumps(descriptor, sort_keys=True, indent=2).encode()
            return dict(plugin=sha256(raw).hexdigest(), worker="w", layout="l", version="v", **extra)

        old = report()
        new = report(bf16_opening_limit=896)
        new["resolved_opening_limit"] = 896
        check_opening(old, new, {}, 896)
        for field in ("worker", "layout", "plugin", "resolved_opening_limit"):
            with self.assertRaises(ValueError):
                check_opening(old, dict(new, **{field: "wrong"}), {}, 896)
