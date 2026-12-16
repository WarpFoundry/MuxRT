import unittest
from unittest.mock import Mock

from check_terminal_answers import answers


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
