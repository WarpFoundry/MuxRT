import unittest

from check_subject_sweep import changed, measure


class SubjectSweepTest(unittest.TestCase):
    def setUp(self):
        self.labels = dict(letters={"A": 32, "B": 33, "C": 34},
                           rows=[dict(id=i, subject="math", answer="A", choices=2) for i in range(4)])
        self.rows = [dict(ns=[i+1], tokens=[token]) for i, token in enumerate((32, 33, 34, 32))]

    def test_unconstrained_and_group_clock(self):
        group = measure(self.labels, [self.rows], 4, 64)
        solo = measure(self.labels, [[r] for r in self.rows], 1, 64)
        self.assertEqual(group["correct"], {0, 3})
        self.assertEqual(group["invalid"], 1)
        self.assertEqual(group["subjects"], {"math": 2})
        self.assertEqual((group["ns"], solo["ns"]), (4, 10))
        self.assertEqual(changed(group, solo), 0)

    def test_incomplete_and_wrong_width(self):
        for trials, width in (([self.rows[:3]], 4), ([self.rows], 1), ([self.rows[:2]]*2, 2)):
            with self.assertRaises(ValueError):
                measure(self.labels, trials, width, 64)

    def test_bad_response(self):
        for invalid in (dict(ns=[0]), dict(tokens=[64]), dict(tokens=[True]),
                        dict(ns=[1, 2]), dict(tokens=[32, 33])):
            row = dict(self.rows[0], **invalid)
            with self.assertRaises(ValueError):
                measure(self.labels, [[row]+self.rows[1:]], 4, 64)
