"""Check vocabulary rounding separately from cross-engine disagreements."""
import unittest
import numpy as np

from readout_margin import summarize_scores


class FirstChoiceTest(unittest.TestCase):
    def test_unique_winner_and_runner_up(self):
        scores = np.array([18.169315, -1, 18.232555], dtype=np.float32)
        rounded = np.array([18.125, -1, 18.25], dtype=np.float32)
        row = summarize_scores(rounded, scores, 2, [2, 0])
        self.assertEqual((row["best"], row["ties"]), (2, 1))
        self.assertEqual([item[3] for item in row["scores"]], [2, 1])
        with self.assertRaises(ValueError):
            summarize_scores(rounded, scores, 0, [0, 2])

    def test_rounding_tie_keeps_both_decisions(self):
        scores = np.array([1.0, 1.00390625], dtype=np.float32)
        rounded = np.ones(2, dtype=np.float32)
        row = summarize_scores(rounded, scores, 0, [0])
        self.assertEqual((row["winner"], row["best"], row["ties"]), (0, 1, 2))
        self.assertEqual([item[0] for item in row["scores"]], [0, 1])
        with self.assertRaises(ValueError):
            summarize_scores(rounded, scores, 1, [1])
        with self.assertRaises(ValueError):
            summarize_scores(scores, scores, 1, [1])

    def test_nonfinite_rejected(self):
        for value in (np.inf, -np.inf, np.nan):
            scores = np.array([value], dtype=np.float32)
            with self.assertRaises(ValueError):
                summarize_scores(scores, scores, 0, [0])
