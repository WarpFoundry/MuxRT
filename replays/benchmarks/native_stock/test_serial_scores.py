"""Check that score diagnostics cannot silently change the measured trajectories."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

from check_serial_scores import ROOT, check, read


class Scores(unittest.TestCase):
    def setUp(self):
        self.result = read(ROOT, "bf16-scores")

    def audit(self):
        with redirect_stdout(StringIO()):
            return check(self.result)

    def test_shared_steps(self):
        counts = self.audit()
        self.assertEqual(counts["steps"], 1674)
        self.assertEqual(counts["splits"], 8)
        self.assertEqual(counts["head changes"], 0)
        self.assertEqual(counts["refined winner changes"], 0)

    def test_prefix(self):
        self.result["rows"][3].append(self.result["rows"][3][-1])
        with self.assertRaises(ValueError):
            self.audit()

    def test_policy(self):
        self.result["stock"]["runtime"]["reduction"]["bf16_reduced"] = True
        with self.assertRaises(ValueError):
            self.audit()

    def test_head(self):
        self.result["rows"][0][0]["native"][0][2] += 1
        with self.assertRaises(ValueError):
            self.audit()


if __name__ == "__main__":
    unittest.main()
