"""Ensure BF16 performance comparisons reject output and configuration drift."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from check_full_post import ROOT, candidate, read, serial_panel, serial_rates


class FullPost(unittest.TestCase):
    def test_different_token(self):
        run = candidate("serial")
        stock = read(ROOT, "bf16-vllm")
        panel = serial_panel(run["tokenizer"])
        with redirect_stdout(StringIO()):
            serial_rates(panel, run, stock)
        run["trials"][3][0]["tokens"][6] += 1
        with self.assertRaises(ValueError):
            serial_rates(panel, run, stock)

    def test_policy(self):
        run = candidate("serial")
        run["bf16_reduction"] = None
        with patch("check_full_post.read", side_effect=[run, read(ROOT, "bf16-wide")]):
            with self.assertRaises(ValueError):
                candidate("serial")


if __name__ == "__main__":
    unittest.main()
