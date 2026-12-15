"""The short-span benchmark must compare the same packed operands and requests."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from check_short_fp4 import RESULT, read, projections


class ShortFP4(unittest.TestCase):
    def setUp(self):
        self.live = read(RESULT, "live")
        self.runs = read(RESULT, "ab")

    def verify(self):
        with redirect_stdout(StringIO()):
            projections(self.live, self.runs)

    def test_live(self):
        self.verify()
        self.live["products"].pop()
        with self.assertRaises(ValueError):
            self.verify()

    def test_token(self):
        self.runs[2]["trials"][2][3][1][0] += 1
        with self.assertRaises(ValueError):
            self.verify()

    def test_layout(self):
        self.runs[1]["layout"] = "fp4-qkv"
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == "__main__":
    unittest.main()
