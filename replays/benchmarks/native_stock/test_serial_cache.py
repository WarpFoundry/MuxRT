"""Reject broken cache alignment, mismatched controls and kernel drift."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

from check_serial_cache import ROOT, read, check
from check_serial_attention import check as attention


class SerialCache(unittest.TestCase):
    def test_shared(self):
        with redirect_stdout(StringIO()):
            counts, totals = check(read(ROOT, "bf16-cache"))
        self.assertEqual([sum(c.values()) for c in counts], [13164, 1642])
        self.assertFalse(totals[:, 0].any())
        self.assertEqual([c[1] for c in counts], [136, 14])

    def test_truncated(self):
        result = read(ROOT, "bf16-cache")
        result["rows"][3].pop()
        with self.assertRaises(ValueError):
            check(result)

    def test_attention(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(attention(read(ROOT, "bf16-attention")), [0, 0, 0])

    def test_precision(self):
        result = read(ROOT, "bf16-attention")
        result["native"]["bf16_reduction"] = None
        with self.assertRaises(ValueError):
            attention(result)


if __name__ == "__main__":
    unittest.main()
