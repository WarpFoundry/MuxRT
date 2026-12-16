"""Keep continuation windows disjoint and preserve full reference prefixes."""
from math import log
import unittest

from check_corpus_likelihood import paired_losses, target_hits

from corpus_likelihood import CONTINUATION, PREFIXES, windows
from answer_likelihood import queries


class Corpus(unittest.TestCase):
    def test_windows(self):
        ids = list(range(4099))
        seen = set()
        for i, (prefix, target) in enumerate(windows(ids)):
            self.assertEqual(len(prefix), PREFIXES[i])
            self.assertEqual(len(target), CONTINUATION)
            start = i*len(ids)//4
            self.assertEqual(prefix + target, ids[start:start+len(prefix)+len(target)])
            self.assertTrue(seen.isdisjoint(prefix + target))
            seen.update(prefix + target)
            cases = list(queries([(None, None, None, prefix, target)]))
            self.assertEqual(cases[0], (prefix, target[0]))
            self.assertEqual(cases[-1], (prefix + target[:-1], target[-1]))

    def test_paired_log_loss(self):
        base = [[0, 1, log(2)]] * (2*CONTINUATION)
        other = base[:CONTINUATION] + [[0, 1, log(8)]] * CONTINUATION
        delta, worse = paired_losses(base, other)
        self.assertEqual(worse, 1)
        self.assertAlmostEqual(delta, 100)
        other[-1] = [0, 2, log(8)]
        with self.assertRaisesRegex(ValueError, "target tokens"):
            paired_losses(base, other)

    def test_ties_are_independent_of_reported_id(self):
        rows = [(3, 3, 1., 1.), (4, 3, 1., 1.), (4, 3, 1.01, 1.)]
        self.assertEqual(target_hits(rows), {0, 1})

    def test_short_document(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            list(windows(list(range(2048))))
